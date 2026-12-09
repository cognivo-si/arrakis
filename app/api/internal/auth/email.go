package auth

import (
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"errors"
	"fmt"
	"math/big"
	"net/http"
	"net/mail"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

const (
	codeTTL         = 10 * time.Minute
	codeCooldown    = time.Minute
	codeMaxAttempts = 5
	minPassword     = 8
	maxPassword     = 128
	maxName         = 100
	PurposeSignUp   = "sign_up"
	PurposeReset    = "reset"
)

var (
	// ErrInvalidInput covers a malformed address, name, password or code.
	ErrInvalidInput = errors.New("invalid sign-in input")
	// ErrBadCredentials is the only answer to a wrong address or password, so neither can be probed.
	ErrBadCredentials = errors.New("wrong email or password")
	// ErrWrongCode means the code did not match and more attempts remain.
	ErrWrongCode = errors.New("wrong code")
	// ErrCodeExpired means there is no usable code: never sent, expired, used or out of attempts.
	ErrCodeExpired = errors.New("code expired")
)

// Code is a pending one-time code. Hash is a keyed hash of the code; the code itself is never stored.
type Code struct {
	Email, Purpose     string
	Hash               []byte
	Name, PasswordHash string
	Attempts           int
	Created, Expires   time.Time
}

// Accounts stores password accounts and pending codes. Addresses arrive already lower-cased.
type Accounts interface {
	// FindByEmail returns the account for an address; hash is empty for an account without a password.
	FindByEmail(ctx context.Context, email string) (id, hash string, found bool, err error)
	// SaveCode replaces the pending code unless the current one was created after notBefore, and reports whether it saved.
	SaveCode(ctx context.Context, code Code, notBefore time.Time) (bool, error)
	// UseCode spends one attempt on a code still valid at now and returns it, or false when none is left.
	UseCode(ctx context.Context, email, purpose string, now time.Time, maxAttempts int) (Code, bool, error)
	DeleteCode(ctx context.Context, email, purpose string) error
	// CreateEmailUser creates the account, or sets the password on an existing one with the same address.
	CreateEmailUser(ctx context.Context, email, name, hash string) (string, error)
	SetPassword(ctx context.Context, id, hash string) error
}

// Mailer delivers one plain-text email.
type Mailer interface {
	Send(ctx context.Context, to, subject, body string) error
}

type EmailConfig struct {
	Accounts Accounts
	Mailer   Mailer
	// Deliver runs a mail delivery. It defaults to a background goroutine, so the response time never
	// shows whether an address has an account; tests run it inline.
	Deliver func(func())
	// OnDeliveryError hears about failed deliveries without the address, subject or code.
	OnDeliveryError func(error)
}

type emailSignIn struct {
	EmailConfig
	// codeKeys hash codes: the first, current key for new codes; any of them matches a code still pending.
	codeKeys [][]byte
	hasher   *hasher
	// dummy is checked when no account exists, so a wrong address costs the same as a wrong password.
	dummy string
}

func (s *Service) EmailEnabled() bool  { return s.email != nil }
func (s *Service) GoogleEnabled() bool { return s.config.ClientID != "" }

// NormalizeEmail returns the lower-cased bare address, or false when it is not one.
func NormalizeEmail(value string) (string, bool) {
	value = strings.ToLower(strings.TrimSpace(value))
	if len(value) < 3 || len(value) > 254 || strings.ContainsAny(value, "\r\n<>\"") {
		return "", false
	}
	parsed, err := mail.ParseAddress(value)
	if err != nil || parsed.Address != value || parsed.Name != "" {
		return "", false
	}
	at := strings.LastIndexByte(value, '@')
	return value, at > 0 && strings.Contains(value[at+1:], ".")
}

func validPassword(password string) bool {
	count := utf8.RuneCountInString(password)
	return utf8.ValidString(password) && count >= minPassword && count <= maxPassword
}

func cleanName(name string) (string, bool) {
	name = strings.Join(strings.Fields(name), " ")
	if name == "" || !utf8.ValidString(name) || utf8.RuneCountInString(name) > maxName {
		return "", false
	}
	for _, r := range name {
		if unicode.IsControl(r) {
			return "", false
		}
	}
	return name, true
}

func (e *emailSignIn) codeHash(key []byte, purpose, email, code string) []byte {
	mac := hmac.New(sha256.New, key)
	mac.Write([]byte(purpose + "\x00" + email + "\x00" + code))
	return mac.Sum(nil)
}

func newCode() string {
	n, err := rand.Int(rand.Reader, big.NewInt(1_000_000))
	if err != nil {
		panic("cryptographic randomness unavailable")
	}
	return fmt.Sprintf("%06d", n.Int64())
}

// sendCode stores a fresh code and mails it, unless one was sent within the last minute.
func (s *Service) sendCode(ctx context.Context, email, purpose, name, hash, locale string) error {
	now := s.config.Now()
	code := newCode()
	saved, err := s.email.Accounts.SaveCode(ctx, Code{Email: email, Purpose: purpose, Hash: s.email.codeHash(s.email.codeKeys[0], purpose, email, code),
		Name: name, PasswordHash: hash, Created: now, Expires: now.Add(codeTTL)}, now.Add(-codeCooldown))
	if err != nil || !saved {
		return err
	}
	subject, body := codeMessage(locale, purpose, code)
	s.email.Deliver(func() {
		send, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		if err := s.email.Mailer.Send(send, email, subject, body); err != nil && s.email.OnDeliveryError != nil {
			s.email.OnDeliveryError(err)
		}
	})
	return nil
}

// SignUp mails a code that creates the account once entered. An address that already has a password
// gets nothing, and the caller answers the same either way.
func (s *Service) SignUp(ctx context.Context, email, name, password, locale string) error {
	email, okEmail := NormalizeEmail(email)
	name, okName := cleanName(name)
	if !okEmail || !okName || !validPassword(password) {
		return ErrInvalidInput
	}
	// Hash before the lookup so both outcomes take the same time.
	hash, err := s.email.hasher.hash(ctx, password)
	if err != nil {
		return err
	}
	_, existing, found, err := s.email.Accounts.FindByEmail(ctx, email)
	if err != nil || (found && existing != "") {
		return err
	}
	return s.sendCode(ctx, email, PurposeSignUp, name, hash, locale)
}

func (s *Service) useCode(ctx context.Context, email, purpose, code string) (Code, error) {
	if len(code) != 6 || strings.Trim(code, "0123456789") != "" {
		return Code{}, ErrInvalidInput
	}
	pending, ok, err := s.email.Accounts.UseCode(ctx, email, purpose, s.config.Now(), codeMaxAttempts)
	if err != nil {
		return Code{}, err
	}
	if !ok {
		return Code{}, ErrCodeExpired
	}
	matched := false
	for _, key := range s.email.codeKeys {
		matched = matched || hmac.Equal(pending.Hash, s.email.codeHash(key, purpose, email, code))
	}
	if !matched {
		if pending.Attempts >= codeMaxAttempts {
			return Code{}, ErrCodeExpired
		}
		return Code{}, ErrWrongCode
	}
	return pending, s.email.Accounts.DeleteCode(ctx, email, purpose)
}

// ConfirmSignUp checks the code, creates the account and starts a session.
func (s *Service) ConfirmSignUp(ctx context.Context, w http.ResponseWriter, email, code string) (User, error) {
	email, ok := NormalizeEmail(email)
	if !ok {
		return User{}, ErrInvalidInput
	}
	pending, err := s.useCode(ctx, email, PurposeSignUp, code)
	if err != nil {
		return User{}, err
	}
	if pending.PasswordHash == "" {
		return User{}, ErrCodeExpired
	}
	id, err := s.email.Accounts.CreateEmailUser(ctx, email, pending.Name, pending.PasswordHash)
	if err != nil {
		return User{}, err
	}
	return s.signedIn(ctx, w, id)
}

// PasswordSignIn checks an address and password and starts a session.
func (s *Service) PasswordSignIn(ctx context.Context, w http.ResponseWriter, email, password string) (User, error) {
	email, okEmail := NormalizeEmail(email)
	id, hash, found := "", "", false
	if okEmail && utf8.RuneCountInString(password) <= maxPassword {
		var err error
		if id, hash, found, err = s.email.Accounts.FindByEmail(ctx, email); err != nil {
			return User{}, err
		}
	}
	if !found || hash == "" {
		hash = s.email.dummy
	}
	match, err := s.email.hasher.verify(ctx, hash, password)
	if err != nil && !errors.Is(err, errHashFormat) {
		return User{}, err
	}
	if !match || !found || hash == s.email.dummy {
		return User{}, ErrBadCredentials
	}
	return s.signedIn(ctx, w, id)
}

// RequestReset mails a reset code when the address has an account; the caller answers the same either way.
func (s *Service) RequestReset(ctx context.Context, email, locale string) error {
	email, ok := NormalizeEmail(email)
	if !ok {
		return ErrInvalidInput
	}
	_, _, found, err := s.email.Accounts.FindByEmail(ctx, email)
	if err != nil || !found {
		return err
	}
	return s.sendCode(ctx, email, PurposeReset, "", "", locale)
}

// ConfirmReset checks the code, sets the new password and starts a session.
func (s *Service) ConfirmReset(ctx context.Context, w http.ResponseWriter, email, code, password string) (User, error) {
	email, ok := NormalizeEmail(email)
	if !ok || !validPassword(password) {
		return User{}, ErrInvalidInput
	}
	if _, err := s.useCode(ctx, email, PurposeReset, code); err != nil {
		return User{}, err
	}
	id, _, found, err := s.email.Accounts.FindByEmail(ctx, email)
	if err != nil {
		return User{}, err
	}
	if !found {
		return User{}, ErrCodeExpired
	}
	hash, err := s.email.hasher.hash(ctx, password)
	if err != nil {
		return User{}, err
	}
	if err := s.email.Accounts.SetPassword(ctx, id, hash); err != nil {
		return User{}, err
	}
	return s.signedIn(ctx, w, id)
}

func (s *Service) signedIn(ctx context.Context, w http.ResponseWriter, id string) (User, error) {
	user, found, err := s.users.LoadUser(ctx, id)
	if err != nil {
		return User{}, err
	}
	if !found {
		return User{}, errors.New("account vanished during sign-in")
	}
	return user, s.startSession(w, id)
}

// codeMessage is the email for a code, in the language the person used on the page.
func codeMessage(locale, purpose, code string) (subject, body string) {
	type text struct{ subject, lead, rest string }
	messages := map[string]map[string]text{
		"uz_latn": {
			PurposeSignUp: {"Huquqim AI: tasdiqlash kodi", "Tasdiqlash kodingiz",
				"Kod 10 daqiqa amal qiladi. Uni hech kimga aytmang.\nAgar Huquqim AI’da hisob ochmagan bo‘lsangiz, bu xatni e’tiborsiz qoldiring."},
			PurposeReset: {"Huquqim AI: parolni tiklash kodi", "Parolni tiklash kodingiz",
				"Kod 10 daqiqa amal qiladi. Uni hech kimga aytmang.\nAgar parolni tiklashni so‘ramagan bo‘lsangiz, bu xatni e’tiborsiz qoldiring: parolingiz o‘zgarmaydi."},
		},
		"uz_cyrl": {
			PurposeSignUp: {"Huquqim AI: тасдиқлаш коди", "Тасдиқлаш кодингиз",
				"Код 10 дақиқа амал қилади. Уни ҳеч кимга айтманг.\nАгар Huquqim AI’да ҳисоб очмаган бўлсангиз, бу хатни эътиборсиз қолдиринг."},
			PurposeReset: {"Huquqim AI: паролни тиклаш коди", "Паролни тиклаш кодингиз",
				"Код 10 дақиқа амал қилади. Уни ҳеч кимга айтманг.\nАгар паролни тиклашни сўрамаган бўлсангиз, бу хатни эътиборсиз қолдиринг: паролингиз ўзгармайди."},
		},
		"ru": {
			PurposeSignUp: {"Huquqim AI: код подтверждения", "Ваш код подтверждения",
				"Код действует 10 минут. Никому его не сообщайте.\nЕсли вы не создавали аккаунт в Huquqim AI, проигнорируйте это письмо."},
			PurposeReset: {"Huquqim AI: сброс пароля", "Код для сброса пароля",
				"Код действует 10 минут. Никому его не сообщайте.\nЕсли вы не запрашивали сброс пароля, проигнорируйте это письмо: пароль не изменится."},
		},
	}
	byPurpose, ok := messages[locale]
	if !ok {
		byPurpose = messages["uz_latn"]
	}
	m := byPurpose[purpose]
	return m.subject, m.lead + ": " + code + "\n\n" + m.rest + "\n"
}

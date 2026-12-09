// Package auth signs people in with Google (OpenID Connect, authorization code flow with PKCE) or with an
// email address and password, and keeps the result in an encrypted, HttpOnly session cookie.
package auth

import (
	"context"
	"crypto/aes"
	"crypto/cipher"
	"crypto/hkdf"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	GoogleAuthURL  = "https://accounts.google.com/o/oauth2/v2/auth"
	GoogleTokenURL = "https://oauth2.googleapis.com/token"
	loginTTL       = 10 * time.Minute
	sessionTTL     = 7 * 24 * time.Hour
	callbackPath   = "/v1/auth/google/callback"
)

var googleIssuers = []string{"https://accounts.google.com", "accounts.google.com"}

// User is a signed-in person as the API shows them to the web app.
type User struct {
	ID    string `json:"-"`
	Email string `json:"email"`
	Name  string `json:"name"`
	// Methods lists how this account can sign in: "google", "email" or both.
	Methods []string `json:"methods"`
}

// Users stores the Google account behind each signed-in person.
type Users interface {
	UpsertGoogleUser(ctx context.Context, subject, email, name string) (string, error)
	LoadUser(ctx context.Context, id string) (User, bool, error)
}

type Config struct {
	// ClientID, ClientSecret and RedirectURL turn on Google sign-in; all three or none.
	ClientID, ClientSecret, RedirectURL string
	// AuthURL and TokenURL default to Google's endpoints; tests point them at a fake server.
	AuthURL, TokenURL string
	// Required makes the guide refuse requests without a signed-in session.
	Required     bool
	CookieSecure bool
	HTTPClient   *http.Client
	Now          func() time.Time
	// Email turns on email and password sign-in.
	Email *EmailConfig
	// PreviousSecret is the key being rotated out. Cookies and codes it sealed still open; new ones use the current key.
	PreviousSecret []byte
}

type Service struct {
	config        Config
	users         Users
	login, sealer keyring
	email         *emailSignIn
}

// New derives separate keys for the login cookie, the session cookie and email codes from the API's 32-byte secret.
func New(secret []byte, users Users, config Config) (*Service, error) {
	google := config.ClientID != "" || config.ClientSecret != "" || config.RedirectURL != ""
	if google && (config.ClientID == "" || config.ClientSecret == "" || config.RedirectURL == "") {
		return nil, errors.New("sign-in with Google needs a client ID, client secret and redirect URL")
	}
	if !google && config.Email == nil {
		return nil, errors.New("sign-in needs Google or email")
	}
	if config.AuthURL == "" {
		config.AuthURL = GoogleAuthURL
	}
	if config.TokenURL == "" {
		config.TokenURL = GoogleTokenURL
	}
	if config.Now == nil {
		config.Now = time.Now
	}
	if config.HTTPClient == nil {
		config.HTTPClient = &http.Client{Timeout: 10 * time.Second}
	}
	client := *config.HTTPClient
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	config.HTTPClient = &client
	login, err := newKeyring(secret, config.PreviousSecret, "huquqim auth login v1")
	if err != nil {
		return nil, err
	}
	session, err := newKeyring(secret, config.PreviousSecret, "huquqim auth session v1")
	if err != nil {
		return nil, err
	}
	service := &Service{config: config, users: users, login: login, sealer: session}
	if config.Email != nil {
		if service.email, err = newEmailSignIn(secret, config.PreviousSecret, *config.Email); err != nil {
			return nil, err
		}
	}
	return service, nil
}

// keyring seals with the current key and opens with the current key, then the previous one.
type keyring struct{ current, previous cipher.AEAD }

func newKeyring(secret, previous []byte, info string) (keyring, error) {
	var k keyring
	var err error
	if k.current, err = aead(secret, info); err != nil || previous == nil {
		return k, err
	}
	k.previous, err = aead(previous, info)
	return k, err
}

func (k keyring) open(token string, value any) bool {
	return open(k.current, token, value) || (k.previous != nil && open(k.previous, token, value))
}

func newEmailSignIn(secret, previous []byte, config EmailConfig) (*emailSignIn, error) {
	if config.Accounts == nil || config.Mailer == nil {
		return nil, errors.New("email sign-in needs account storage and a mailer")
	}
	if config.Deliver == nil {
		config.Deliver = func(send func()) { go send() }
	}
	e := &emailSignIn{EmailConfig: config, hasher: newHasher(4)}
	for _, key := range [][]byte{secret, previous} {
		if key == nil {
			continue
		}
		derived, err := hkdf.Key(sha256.New, key, nil, "huquqim auth email code v1", 32)
		if err != nil {
			return nil, err
		}
		e.codeKeys = append(e.codeKeys, derived)
	}
	var err error
	if e.dummy, err = e.hasher.hash(context.Background(), random()); err != nil {
		return nil, err
	}
	return e, nil
}

func aead(secret []byte, info string) (cipher.AEAD, error) {
	key, err := hkdf.Key(sha256.New, secret, nil, info, 32)
	if err != nil {
		return nil, err
	}
	block, err := aes.NewCipher(key)
	if err != nil {
		return nil, err
	}
	return cipher.NewGCM(block)
}

func (s *Service) Required() bool { return s.config.Required }

func (s *Service) cookieName(base string) string {
	if s.config.CookieSecure {
		return "__Host-" + base
	}
	return base
}

func (s *Service) loginCookieName() string {
	// __Host- cookies must use Path=/, so the login cookie keeps its own name and a narrow path.
	if s.config.CookieSecure {
		return "__Secure-huquqim_login"
	}
	return "huquqim_login"
}

type loginState struct {
	State    string `json:"s"`
	Verifier string `json:"v"`
	Nonce    string `json:"n"`
	Expires  int64  `json:"e"`
}

type sessionState struct {
	UserID  string `json:"u"`
	Expires int64  `json:"e"`
}

func random() string {
	var raw [32]byte
	if _, err := rand.Read(raw[:]); err != nil {
		panic("cryptographic randomness unavailable")
	}
	return base64.RawURLEncoding.EncodeToString(raw[:])
}

func seal(a cipher.AEAD, value any) (string, error) {
	plain, err := json.Marshal(value)
	if err != nil {
		return "", err
	}
	nonce := make([]byte, a.NonceSize())
	if _, err := rand.Read(nonce); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(a.Seal(nonce, nonce, plain, nil)), nil
}

func open(a cipher.AEAD, token string, value any) bool {
	raw, err := base64.RawURLEncoding.Strict().DecodeString(token)
	if err != nil || len(raw) < a.NonceSize() || len(token) > 1024 {
		return false
	}
	plain, err := a.Open(nil, raw[:a.NonceSize()], raw[a.NonceSize():], nil)
	return err == nil && json.Unmarshal(plain, value) == nil
}

// Start redirects to Google with a fresh state, nonce and PKCE challenge bound to a short-lived cookie.
func (s *Service) Start(w http.ResponseWriter, r *http.Request) {
	login := loginState{State: random(), Verifier: random(), Nonce: random(),
		Expires: s.config.Now().Add(loginTTL).Unix()}
	value, err := seal(s.login.current, login)
	if err != nil {
		http.Error(w, "", http.StatusServiceUnavailable)
		return
	}
	// Lax so the cookie returns with Google's top-level redirect back to the callback.
	http.SetCookie(w, &http.Cookie{Name: s.loginCookieName(), Value: value, Path: callbackPath, MaxAge: int(loginTTL.Seconds()),
		HttpOnly: true, Secure: s.config.CookieSecure, SameSite: http.SameSiteLaxMode})
	challenge := sha256.Sum256([]byte(login.Verifier))
	query := url.Values{
		"client_id": {s.config.ClientID}, "redirect_uri": {s.config.RedirectURL}, "response_type": {"code"},
		"scope": {"openid email profile"}, "state": {login.State}, "nonce": {login.Nonce},
		"code_challenge": {base64.RawURLEncoding.EncodeToString(challenge[:])}, "code_challenge_method": {"S256"},
		"prompt": {"select_account"},
	}
	http.Redirect(w, r, s.config.AuthURL+"?"+query.Encode(), http.StatusFound)
}

// ErrSignIn covers every callback failure; the reason is never shown to the person.
var ErrSignIn = errors.New("sign-in failed")

// Callback finishes the flow, stores the account and sets the session cookie.
func (s *Service) Callback(w http.ResponseWriter, r *http.Request) error {
	http.SetCookie(w, &http.Cookie{Name: s.loginCookieName(), Value: "", Path: callbackPath, MaxAge: -1,
		HttpOnly: true, Secure: s.config.CookieSecure, SameSite: http.SameSiteLaxMode})
	cookie, err := r.Cookie(s.loginCookieName())
	var login loginState
	if err != nil || !s.login.open(cookie.Value, &login) || s.config.Now().Unix() > login.Expires {
		return ErrSignIn
	}
	query := r.URL.Query()
	if query.Get("error") != "" || subtle.ConstantTimeCompare([]byte(query.Get("state")), []byte(login.State)) != 1 ||
		query.Get("code") == "" {
		return ErrSignIn
	}
	claims, err := s.exchange(r.Context(), query.Get("code"), login.Verifier)
	if err != nil || !s.validClaims(claims, login.Nonce) {
		return ErrSignIn
	}
	id, err := s.users.UpsertGoogleUser(r.Context(), claims.Subject, claims.Email, strings.TrimSpace(claims.Name))
	if err != nil || s.startSession(w, id) != nil {
		return ErrSignIn
	}
	return nil
}

// startSession sets the session cookie for a signed-in user.
func (s *Service) startSession(w http.ResponseWriter, id string) error {
	value, err := seal(s.sealer.current, sessionState{UserID: id, Expires: s.config.Now().Add(sessionTTL).Unix()})
	if err != nil {
		return err
	}
	http.SetCookie(w, &http.Cookie{Name: s.cookieName("huquqim_auth"), Value: value, Path: "/", MaxAge: int(sessionTTL.Seconds()),
		HttpOnly: true, Secure: s.config.CookieSecure, SameSite: http.SameSiteStrictMode})
	return nil
}

type idClaims struct {
	Issuer        string          `json:"iss"`
	Audience      json.RawMessage `json:"aud"`
	Subject       string          `json:"sub"`
	Email         string          `json:"email"`
	EmailVerified bool            `json:"email_verified"`
	Name          string          `json:"name"`
	Nonce         string          `json:"nonce"`
	Expires       int64           `json:"exp"`
	IssuedAt      int64           `json:"iat"`
}

// exchange trades the code for an ID token. The token comes straight from Google's token endpoint over
// TLS, so OpenID Connect Core 3.1.3.7 allows TLS server validation in place of the signature check.
func (s *Service) exchange(ctx context.Context, code, verifier string) (idClaims, error) {
	form := url.Values{"code": {code}, "client_id": {s.config.ClientID}, "client_secret": {s.config.ClientSecret},
		"redirect_uri": {s.config.RedirectURL}, "grant_type": {"authorization_code"}, "code_verifier": {verifier}}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.config.TokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return idClaims{}, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")
	resp, err := s.config.HTTPClient.Do(req)
	if err != nil {
		return idClaims{}, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return idClaims{}, ErrSignIn
	}
	var body struct {
		IDToken string `json:"id_token"`
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	if err != nil || json.Unmarshal(raw, &body) != nil {
		return idClaims{}, ErrSignIn
	}
	parts := strings.Split(body.IDToken, ".")
	if len(parts) != 3 {
		return idClaims{}, ErrSignIn
	}
	payload, err := base64.RawURLEncoding.DecodeString(parts[1])
	var claims idClaims
	if err != nil || json.Unmarshal(payload, &claims) != nil {
		return idClaims{}, ErrSignIn
	}
	return claims, nil
}

func (s *Service) validClaims(c idClaims, nonce string) bool {
	now := s.config.Now().Unix()
	var audience string
	if json.Unmarshal(c.Audience, &audience) != nil {
		var list []string
		if json.Unmarshal(c.Audience, &list) != nil || len(list) != 1 {
			return false
		}
		audience = list[0]
	}
	issuer := false
	for _, want := range googleIssuers {
		issuer = issuer || c.Issuer == want
	}
	return issuer && audience == s.config.ClientID && c.Subject != "" && len(c.Subject) <= 255 &&
		c.EmailVerified && c.Email != "" && len(c.Email) <= 320 && len(c.Name) <= 200 &&
		c.Expires > now && c.IssuedAt <= now+300 &&
		subtle.ConstantTimeCompare([]byte(c.Nonce), []byte(nonce)) == 1
}

// User returns the signed-in person, or false when the session cookie is missing, expired or unknown.
func (s *Service) User(r *http.Request) (User, bool, error) {
	cookie, err := r.Cookie(s.cookieName("huquqim_auth"))
	var session sessionState
	if err != nil || !s.sealer.open(cookie.Value, &session) || s.config.Now().Unix() > session.Expires {
		return User{}, false, nil
	}
	return s.users.LoadUser(r.Context(), session.UserID)
}

// SignOut clears the session cookie.
func (s *Service) SignOut(w http.ResponseWriter) {
	http.SetCookie(w, &http.Cookie{Name: s.cookieName("huquqim_auth"), Value: "", Path: "/", MaxAge: -1,
		HttpOnly: true, Secure: s.config.CookieSecure, SameSite: http.SameSiteStrictMode})
}

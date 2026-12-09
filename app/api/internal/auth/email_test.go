package auth_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/auth"
	"github.com/sunnakh/huquqim-app/api/internal/auth/authtest"
)

const (
	address  = "person@example.invalid"
	password = "correct horse battery"
)

type emailFixture struct {
	service *auth.Service
	store   *authtest.Memory
	mail    *authtest.Mailer
	clock   time.Time
}

func newEmail(t *testing.T) *emailFixture {
	t.Helper()
	f := &emailFixture{store: authtest.NewMemory(), mail: &authtest.Mailer{}, clock: time.Date(2026, 12, 3, 9, 0, 0, 0, time.UTC)}
	service, err := auth.New(make([]byte, 32), f.store, auth.Config{Required: true, Now: func() time.Time { return f.clock },
		Email: &auth.EmailConfig{Accounts: f.store, Mailer: f.mail, Deliver: authtest.Inline}})
	if err != nil {
		t.Fatal(err)
	}
	if service.GoogleEnabled() || !service.EmailEnabled() {
		t.Fatal("email alone must be enough to turn sign-in on")
	}
	f.service = service
	return f
}

// session reports whether the response set a session cookie that the service accepts.
func (f *emailFixture) session(t *testing.T, w *httptest.ResponseRecorder) (auth.User, bool) {
	t.Helper()
	r := httptest.NewRequest(http.MethodGet, "/v1/me", nil)
	for _, cookie := range w.Result().Cookies() {
		r.AddCookie(cookie)
	}
	user, ok, err := f.service.User(r)
	if err != nil {
		t.Fatal(err)
	}
	return user, ok
}

func (f *emailFixture) signUp(t *testing.T) auth.User {
	t.Helper()
	ctx := context.Background()
	if err := f.service.SignUp(ctx, " Person@Example.invalid ", "  Test   Person ", password, "ru"); err != nil {
		t.Fatal(err)
	}
	if f.mail.Count() != 1 || f.mail.Sent[0].To != address || !strings.Contains(f.mail.Sent[0].Subject, "код подтверждения") {
		t.Fatal("sign-up must mail one code, in the page's language, to the lower-cased address")
	}
	w := httptest.NewRecorder()
	user, err := f.service.ConfirmSignUp(ctx, w, address, f.mail.LastCode())
	if err != nil || user.Email != address {
		t.Fatalf("ConfirmSignUp = %v", err)
	}
	if _, ok := f.session(t, w); !ok {
		t.Fatal("a confirmed sign-up must start a session")
	}
	return user
}

func TestEmailSignUpAndSignIn(t *testing.T) {
	f := newEmail(t)
	ctx := context.Background()
	if user := f.signUp(t); user.Name != "Test Person" {
		t.Fatal("the name must be kept with its spaces tidied")
	}
	if _, err := f.service.ConfirmSignUp(ctx, httptest.NewRecorder(), address, f.mail.LastCode()); !errors.Is(err, auth.ErrCodeExpired) {
		t.Fatal("a code must work only once")
	}

	w := httptest.NewRecorder()
	if user, err := f.service.PasswordSignIn(ctx, w, "PERSON@example.invalid", password); err != nil || user.Email != address {
		t.Fatalf("PasswordSignIn = %v", err)
	}
	if _, ok := f.session(t, w); !ok {
		t.Fatal("a password sign-in must start a session")
	}
	for _, attempt := range [][2]string{{address, "wrong password"}, {"nobody@example.invalid", password}, {"not an address", password}} {
		w := httptest.NewRecorder()
		if _, err := f.service.PasswordSignIn(ctx, w, attempt[0], attempt[1]); !errors.Is(err, auth.ErrBadCredentials) {
			t.Fatalf("PasswordSignIn(%q) = %v, want the one bad-credentials answer", attempt[0], err)
		}
		if len(w.Result().Cookies()) != 0 {
			t.Fatal("a failed sign-in must not set a cookie")
		}
	}

	// A second sign-up for the same address mails nothing and changes nothing, but answers the same.
	if err := f.service.SignUp(ctx, address, "Someone Else", "another password", "uz_latn"); err != nil || f.mail.Count() != 1 {
		t.Fatal("sign-up for an existing account must answer the same and send nothing")
	}
	if _, err := f.service.PasswordSignIn(ctx, httptest.NewRecorder(), address, password); err != nil {
		t.Fatal("an ignored sign-up must leave the password as it was")
	}
}

func TestEmailCodeLimits(t *testing.T) {
	f := newEmail(t)
	ctx := context.Background()
	if err := f.service.SignUp(ctx, address, "Test Person", password, "uz_latn"); err != nil {
		t.Fatal(err)
	}
	if err := f.service.SignUp(ctx, address, "Test Person", password, "uz_latn"); err != nil || f.mail.Count() != 1 {
		t.Fatal("a second code within a minute must not be sent")
	}
	f.clock = f.clock.Add(61 * time.Second)
	if err := f.service.SignUp(ctx, address, "Test Person", password, "uz_latn"); err != nil || f.mail.Count() != 2 {
		t.Fatal("a new code may be sent after a minute")
	}
	code := f.mail.LastCode()
	wrong := "000000"
	if wrong == code {
		wrong = "111111"
	}
	for attempt := 1; attempt <= 4; attempt++ {
		if _, err := f.service.ConfirmSignUp(ctx, httptest.NewRecorder(), address, wrong); !errors.Is(err, auth.ErrWrongCode) {
			t.Fatalf("attempt %d = %v, want a wrong-code answer", attempt, err)
		}
	}
	if _, err := f.service.ConfirmSignUp(ctx, httptest.NewRecorder(), address, wrong); !errors.Is(err, auth.ErrCodeExpired) {
		t.Fatal("the fifth wrong code must use up the code")
	}
	if _, err := f.service.ConfirmSignUp(ctx, httptest.NewRecorder(), address, code); !errors.Is(err, auth.ErrCodeExpired) {
		t.Fatal("a used-up code must not work even when right")
	}
	for _, malformed := range []string{"12345", "1234567", "12a456", ""} {
		if _, err := f.service.ConfirmSignUp(ctx, httptest.NewRecorder(), address, malformed); !errors.Is(err, auth.ErrInvalidInput) {
			t.Fatalf("code %q must be rejected before any lookup", malformed)
		}
	}

	f.clock = f.clock.Add(2 * time.Minute)
	if err := f.service.SignUp(ctx, address, "Test Person", password, "uz_latn"); err != nil {
		t.Fatal(err)
	}
	f.clock = f.clock.Add(10*time.Minute + time.Second)
	if _, err := f.service.ConfirmSignUp(ctx, httptest.NewRecorder(), address, f.mail.LastCode()); !errors.Is(err, auth.ErrCodeExpired) {
		t.Fatal("a code must expire after ten minutes")
	}
}

func TestEmailPasswordReset(t *testing.T) {
	f := newEmail(t)
	ctx := context.Background()
	if err := f.service.RequestReset(ctx, address, "uz_latn"); err != nil || f.mail.Count() != 0 {
		t.Fatal("a reset for an unknown address must answer the same and send nothing")
	}
	f.signUp(t)
	f.clock = f.clock.Add(time.Hour)
	if err := f.service.RequestReset(ctx, address, "uz_cyrl"); err != nil || f.mail.Count() != 2 ||
		!strings.Contains(f.mail.Sent[1].Subject, "паролни тиклаш") {
		t.Fatal("a reset must mail a code in the page's language")
	}
	if _, err := f.service.ConfirmReset(ctx, httptest.NewRecorder(), address, f.mail.LastCode(), "short"); !errors.Is(err, auth.ErrInvalidInput) {
		t.Fatal("a too-short new password must be rejected before the code is spent")
	}
	w := httptest.NewRecorder()
	if _, err := f.service.ConfirmReset(ctx, w, address, f.mail.LastCode(), "a brand new password"); err != nil {
		t.Fatalf("ConfirmReset = %v", err)
	}
	if _, ok := f.session(t, w); !ok {
		t.Fatal("a reset must start a session")
	}
	if _, err := f.service.PasswordSignIn(ctx, httptest.NewRecorder(), address, password); !errors.Is(err, auth.ErrBadCredentials) {
		t.Fatal("the old password must stop working")
	}
	if _, err := f.service.PasswordSignIn(ctx, httptest.NewRecorder(), address, "a brand new password"); err != nil {
		t.Fatal("the new password must work")
	}
}

func TestEmailJoinsGoogleAccount(t *testing.T) {
	f := newEmail(t)
	ctx := context.Background()
	id, _ := f.store.UpsertGoogleUser(ctx, "google-1", address, "Google Name")
	user := f.signUp(t)
	if user.ID != id || user.Name != "Google Name" {
		t.Fatal("an email sign-up for a Google account's address must add a password to that account")
	}
	again, _ := f.store.UpsertGoogleUser(ctx, "google-1", address, "Google Name")
	if again != id {
		t.Fatal("Google sign-in must keep reaching the same account")
	}
}

func TestEmailInputRules(t *testing.T) {
	f := newEmail(t)
	ctx := context.Background()
	for _, input := range [][3]string{
		{"not-an-address", "Name", password},
		{"Name <person@example.invalid>", "Name", password},
		{"person@localhost", "Name", password},
		{address, "", password},
		{address, "Name\u0007", password},
		{address, strings.Repeat("n", 101), password},
		{address, "Name", "seven77"},
		{address, "Name", strings.Repeat("p", 129)},
	} {
		if err := f.service.SignUp(ctx, input[0], input[1], input[2], "uz_latn"); !errors.Is(err, auth.ErrInvalidInput) {
			t.Fatalf("SignUp(%q, %q) = %v, want invalid input", input[0], input[1], err)
		}
	}
	if f.mail.Count() != 0 {
		t.Fatal("rejected input must not send mail")
	}
	if got, ok := auth.NormalizeEmail("  Person@Example.INVALID "); !ok || got != address {
		t.Fatal("addresses must be trimmed and lower-cased")
	}
	if _, err := auth.New(make([]byte, 32), f.store, auth.Config{}); err == nil {
		t.Fatal("a service with neither Google nor email must be rejected")
	}
	if _, err := auth.New(make([]byte, 32), f.store, auth.Config{Email: &auth.EmailConfig{Accounts: f.store}}); err == nil {
		t.Fatal("email sign-in without a mailer must be rejected")
	}
}

func TestKeyRotationKeepsSessionsAndCodes(t *testing.T) {
	store, mail := authtest.NewMemory(), &authtest.Mailer{}
	clock := time.Date(2026, 12, 3, 9, 0, 0, 0, time.UTC)
	oldKey, newKey := make([]byte, 32), []byte("fedcba9876543210fedcba9876543210")
	service := func(current, previous []byte) *auth.Service {
		t.Helper()
		s, err := auth.New(current, store, auth.Config{PreviousSecret: previous, Now: func() time.Time { return clock },
			Email: &auth.EmailConfig{Accounts: store, Mailer: mail, Deliver: authtest.Inline}})
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	ctx := context.Background()
	before := service(oldKey, nil)
	if err := before.SignUp(ctx, address, "Test Person", password, "uz_latn"); err != nil {
		t.Fatal(err)
	}
	// A code mailed before the rotation still works after it.
	w := httptest.NewRecorder()
	if _, err := service(newKey, oldKey).ConfirmSignUp(ctx, w, address, mail.LastCode()); err != nil {
		t.Fatalf("a code sent under the old key must still work: %v", err)
	}
	request := func(cookies []*http.Cookie) *http.Request {
		r := httptest.NewRequest(http.MethodGet, "/v1/me", nil)
		for _, cookie := range cookies {
			r.AddCookie(cookie)
		}
		return r
	}
	signedIn := httptest.NewRecorder()
	if _, err := before.PasswordSignIn(ctx, signedIn, address, password); err != nil {
		t.Fatal(err)
	}
	oldSession := signedIn.Result().Cookies()
	if _, ok, _ := service(newKey, oldKey).User(request(oldSession)); !ok {
		t.Fatal("a session from before the rotation must stay signed in while the old key is kept")
	}
	if _, ok, _ := service(newKey, nil).User(request(oldSession)); ok {
		t.Fatal("once the old key is dropped, its sessions must end")
	}
	if _, ok, _ := before.User(request(w.Result().Cookies())); ok {
		t.Fatal("sessions started after the rotation must use the new key")
	}
}

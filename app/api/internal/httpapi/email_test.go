package httpapi

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/auth"
	"github.com/sunnakh/huquqim-app/api/internal/auth/authtest"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
)

const (
	emailAddress  = "person@example.invalid"
	emailPassword = "correct horse battery"
)

type emailClient struct {
	*clientTest
	mail *authtest.Mailer
}

func newEmailClient(t *testing.T) *emailClient {
	t.Helper()
	store, mail := authtest.NewMemory(), &authtest.Mailer{}
	c := &emailClient{mail: mail}
	service, err := auth.New(testKey, store, auth.Config{Required: true, Now: func() time.Time { return c.now },
		Email: &auth.EmailConfig{Accounts: store, Mailer: mail, Deliver: authtest.Inline}})
	if err != nil {
		t.Fatal(err)
	}
	c.clientTest = newTestClient(t, &fakeRepository{snap: guidetest.Snapshot(t)}, nil, Options{AllowDraft: true, Auth: service})
	return c
}

func (c *emailClient) post(path string, body any, cookies ...*http.Cookie) *httptest.ResponseRecorder {
	raw, _ := json.Marshal(body)
	r := httptest.NewRequest(http.MethodPost, "/v1/auth/email/"+path, strings.NewReader(string(raw)))
	r.Header.Set("Origin", origin)
	r.Header.Set("Content-Type", "application/json")
	for _, cookie := range cookies {
		r.AddCookie(cookie)
	}
	w := httptest.NewRecorder()
	c.handler.ServeHTTP(w, r)
	return w
}

func sessionCookie(t *testing.T, w *httptest.ResponseRecorder) *http.Cookie {
	t.Helper()
	for _, cookie := range w.Result().Cookies() {
		if cookie.Name == "huquqim_auth" && cookie.Value != "" && cookie.HttpOnly && cookie.SameSite == http.SameSiteStrictMode {
			return cookie
		}
	}
	t.Fatal("no session cookie was set")
	return nil
}

func TestEmailSignInOverHTTP(t *testing.T) {
	c := newEmailClient(t)
	get := func(path string, cookies ...*http.Cookie) *httptest.ResponseRecorder {
		r := httptest.NewRequest(http.MethodGet, path, nil)
		r.Header.Set("Origin", origin)
		for _, cookie := range cookies {
			r.AddCookie(cookie)
		}
		w := httptest.NewRecorder()
		c.handler.ServeHTTP(w, r)
		return w
	}
	if body := me(t, get("/v1/me")); body.SignIn != "required" || len(body.Methods) != 1 || body.Methods[0] != "email" {
		t.Fatalf("GET /v1/me methods = %v, want only email", body.Methods)
	}
	if get("/v1/auth/google/start").Code != http.StatusNotFound {
		t.Fatal("Google routes must be absent when Google is not set up")
	}

	signUp := map[string]string{"email": emailAddress, "name": "Test Person", "password": emailPassword, "locale": "uz_latn"}
	first := c.post("sign-up", signUp)
	if first.Code != http.StatusAccepted || first.Body.Len() != 0 || c.mail.Count() != 1 {
		t.Fatalf("sign-up = %d, mails = %d", first.Code, c.mail.Count())
	}
	if w := c.post("verify", map[string]string{"email": emailAddress, "code": "999999x"}); w.Code != http.StatusUnprocessableEntity {
		t.Fatalf("malformed code = %d", w.Code)
	}
	verified := c.post("verify", map[string]string{"email": emailAddress, "code": c.mail.LastCode()})
	var body signedInResponse
	if verified.Code != http.StatusOK || json.Unmarshal(verified.Body.Bytes(), &body) != nil || body.User.Email != emailAddress ||
		strings.Contains(verified.Body.String(), "user-1") {
		t.Fatalf("verify = %d %s", verified.Code, verified.Body.String())
	}
	if who := me(t, get("/v1/me", sessionCookie(t, verified))); who.User == nil || who.User.Name != "Test Person" ||
		len(who.User.Methods) != 1 || who.User.Methods[0] != "email" {
		t.Fatal("the new session must reach GET /v1/me")
	}

	// The same address again: same answer, no mail.
	c.now = c.now.Add(2 * time.Minute)
	again := c.post("sign-up", signUp)
	if again.Code != first.Code || again.Body.String() != first.Body.String() || c.mail.Count() != 1 {
		t.Fatal("sign-up for an existing account must look exactly like a new one")
	}
	requireError(t, c.post("sign-in", map[string]string{"email": emailAddress, "password": "wrong password"}),
		http.StatusUnauthorized, "invalid_credentials")
	requireError(t, c.post("sign-in", map[string]string{"email": "nobody@example.invalid", "password": emailPassword}),
		http.StatusUnauthorized, "invalid_credentials")
	signedIn := c.post("sign-in", map[string]string{"email": emailAddress, "password": emailPassword})
	if signedIn.Code != http.StatusOK {
		t.Fatalf("sign-in = %d", signedIn.Code)
	}
	sessionCookie(t, signedIn)

	// Each address has five tries a minute; the reset below starts a fresh minute.
	c.now = c.now.Add(time.Minute)
	if c.post("reset", map[string]string{"email": "nobody@example.invalid", "locale": "ru"}).Code != http.StatusAccepted ||
		c.mail.Count() != 1 {
		t.Fatal("a reset for an unknown address must be accepted without mail")
	}
	if c.post("reset", map[string]string{"email": emailAddress, "locale": "ru"}).Code != http.StatusAccepted || c.mail.Count() != 2 {
		t.Fatal("a reset must mail a code")
	}
	reset := c.post("reset/confirm", map[string]string{"email": emailAddress, "code": c.mail.LastCode(), "password": "a new long password"})
	if reset.Code != http.StatusOK {
		t.Fatalf("reset/confirm = %d", reset.Code)
	}
	requireError(t, c.post("verify", map[string]string{"email": emailAddress, "code": "123456"}), http.StatusGone, "code_expired")

	// Nothing typed into the forms reaches the logs.
	for _, secret := range []string{emailAddress, emailPassword, "a new long password", c.mail.LastCode(), "Test Person"} {
		if strings.Contains(c.log.String(), secret) {
			t.Fatal("the log must not contain addresses, names, passwords or codes")
		}
	}
}

func TestEmailRequestChecks(t *testing.T) {
	c := newEmailClient(t)
	preflight := httptest.NewRequest(http.MethodOptions, "/v1/auth/email/sign-in", nil)
	preflight.Header.Set("Origin", origin)
	w := httptest.NewRecorder()
	c.handler.ServeHTTP(w, preflight)
	if w.Code != http.StatusNoContent || w.Header().Get("Access-Control-Allow-Methods") != "POST" {
		t.Fatalf("preflight = %d", w.Code)
	}

	r := httptest.NewRequest(http.MethodPost, "/v1/auth/email/sign-in", strings.NewReader(`{"email":"a@b.c","password":"x"}`))
	r.Header.Set("Origin", "https://evil.example.invalid")
	r.Header.Set("Content-Type", "application/json")
	w = httptest.NewRecorder()
	c.handler.ServeHTTP(w, r)
	requireError(t, w, http.StatusForbidden, "origin_rejected")

	r = httptest.NewRequest(http.MethodPost, "/v1/auth/email/sign-in", strings.NewReader(`email=a`))
	r.Header.Set("Origin", origin)
	r.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	w = httptest.NewRecorder()
	c.handler.ServeHTTP(w, r)
	requireError(t, w, http.StatusUnsupportedMediaType, "unsupported_media_type")

	requireError(t, c.post("sign-in", map[string]string{"email": emailAddress, "password": emailPassword, "admin": "true"}),
		http.StatusUnprocessableEntity, "invalid_request")
	requireError(t, c.post("sign-up", map[string]string{"email": emailAddress, "name": "N", "password": "short"}),
		http.StatusUnprocessableEntity, "invalid_request")

	// Five tries a minute per address; the sixth waits.
	for range 4 {
		requireError(t, c.post("sign-in", map[string]string{"email": emailAddress, "password": "wrong password"}),
			http.StatusUnauthorized, "invalid_credentials")
	}
	limited := c.post("sign-in", map[string]string{"email": "PERSON@example.invalid", "password": "wrong password"})
	requireError(t, limited, http.StatusTooManyRequests, "rate_limited")
	if limited.Header().Get("Retry-After") != "12" {
		t.Fatal("a limited sign-in must say when to retry")
	}
	c.now = c.now.Add(12 * time.Second)
	requireError(t, c.post("sign-in", map[string]string{"email": emailAddress, "password": "wrong password"}),
		http.StatusUnauthorized, "invalid_credentials")
}

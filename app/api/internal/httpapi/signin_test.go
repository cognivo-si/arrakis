package httpapi

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/auth"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
)

type memoryUsers map[string]auth.User

func (m memoryUsers) UpsertGoogleUser(_ context.Context, subject, email, name string) (string, error) {
	id := "user-" + subject
	m[id] = auth.User{ID: id, Email: email, Name: name, Methods: []string{"google"}}
	return id, nil
}

func (m memoryUsers) LoadUser(_ context.Context, id string) (auth.User, bool, error) {
	user, ok := m[id]
	return user, ok, nil
}

// fakeGoogle answers the token exchange with an unsigned ID token carrying the login's nonce.
func fakeGoogle(t *testing.T, nonce *string) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		claims, _ := json.Marshal(map[string]any{"iss": "https://accounts.google.com", "aud": "client-id", "sub": "42",
			"email": "person@example.invalid", "email_verified": true, "name": "Test Person", "nonce": *nonce,
			"exp": sampleTime.Add(time.Hour).Unix(), "iat": sampleTime.Unix()})
		_ = json.NewEncoder(w).Encode(map[string]string{"id_token": "e30." + base64.RawURLEncoding.EncodeToString(claims) + ".sig"})
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

type signInClient struct {
	*clientTest
	nonce string
}

func newSignInClient(t *testing.T, required bool) *signInClient {
	t.Helper()
	c := &signInClient{}
	service, err := auth.New(testKey, memoryUsers{}, auth.Config{ClientID: "client-id", ClientSecret: "client-secret",
		RedirectURL: "http://localhost:8080/v1/auth/google/callback", AuthURL: "https://accounts.example.invalid/auth",
		TokenURL: fakeGoogle(t, &c.nonce), Required: required, Now: func() time.Time { return sampleTime }})
	if err != nil {
		t.Fatal(err)
	}
	c.clientTest = newTestClient(t, &fakeRepository{snap: guidetest.Snapshot(t)}, nil, Options{AllowDraft: true, Auth: service})
	return c
}

func (c *signInClient) do(method, path, requestOrigin string, cookies ...*http.Cookie) *httptest.ResponseRecorder {
	r := httptest.NewRequest(method, path, nil)
	if requestOrigin != "" {
		r.Header.Set("Origin", requestOrigin)
	}
	for _, cookie := range cookies {
		r.AddCookie(cookie)
	}
	w := httptest.NewRecorder()
	c.handler.ServeHTTP(w, r)
	return w
}

// signIn runs start and callback and returns the session cookie.
func (c *signInClient) signIn(t *testing.T) *http.Cookie {
	t.Helper()
	start := c.do(http.MethodGet, "/v1/auth/google/start", "")
	location, err := url.Parse(start.Header().Get("Location"))
	if err != nil || start.Code != http.StatusFound || location.Host != "accounts.example.invalid" {
		t.Fatalf("start = %d", start.Code)
	}
	c.nonce = location.Query().Get("nonce")
	query := url.Values{"state": {location.Query().Get("state")}, "code": {"auth-code"}}.Encode()
	done := c.do(http.MethodGet, "/v1/auth/google/callback?"+query, "", start.Result().Cookies()...)
	if done.Code != http.StatusSeeOther || done.Header().Get("Location") != origin+"/guide?sign_in=ok" {
		t.Fatalf("callback = %d %q", done.Code, done.Header().Get("Location"))
	}
	for _, cookie := range done.Result().Cookies() {
		if cookie.Name == "huquqim_auth" && cookie.Value != "" {
			return cookie
		}
	}
	t.Fatal("callback did not set a session")
	return nil
}

func me(t *testing.T, w *httptest.ResponseRecorder) meResponse {
	t.Helper()
	var body meResponse
	if w.Code != http.StatusOK || json.Unmarshal(w.Body.Bytes(), &body) != nil ||
		w.Header().Get("Access-Control-Allow-Origin") != origin || w.Header().Get("Access-Control-Allow-Credentials") != "true" {
		t.Fatalf("GET /v1/me = %d", w.Code)
	}
	return body
}

func TestSignInRequiredForTheGuide(t *testing.T) {
	c := newSignInClient(t, true)
	message := guidetest.Demos[0].Wages
	requireError(t, c.guide(t, &message), http.StatusUnauthorized, "sign_in_required")
	if body := me(t, c.do(http.MethodGet, "/v1/me", origin)); body.SignIn != "required" || body.User != nil {
		t.Fatal("a signed-out visitor must learn that sign-in is required")
	}

	session := c.signIn(t)
	body := me(t, c.do(http.MethodGet, "/v1/me", origin, session))
	if body.User == nil || body.User.Email != "person@example.invalid" || body.User.Name != "Test Person" {
		t.Fatal("GET /v1/me must return the signed-in person")
	}
	raw, _ := json.Marshal(body)
	if strings.Contains(string(raw), "user-42") {
		t.Fatal("the internal user ID must not reach the browser")
	}
	data, _ := json.Marshal(map[string]any{"message": message, "answer_locale": "uz_latn", "actions": []any{}, "state_token": nil})
	r := httptest.NewRequest(http.MethodPost, "/v1/guide", strings.NewReader(string(data)))
	r.Header.Set("Origin", origin)
	r.Header.Set("Content-Type", "application/json")
	r.AddCookie(session)
	w := httptest.NewRecorder()
	c.handler.ServeHTTP(w, r)
	if w.Code != http.StatusOK {
		t.Fatalf("signed-in guide request = %d", w.Code)
	}

	if c.do(http.MethodPost, "/v1/auth/logout", "https://evil.example.invalid", session).Code != http.StatusForbidden {
		t.Fatal("sign-out must check the web origin")
	}
	out := c.do(http.MethodPost, "/v1/auth/logout", origin, session)
	if out.Code != http.StatusNoContent || len(out.Result().Cookies()) != 1 || out.Result().Cookies()[0].MaxAge >= 0 {
		t.Fatal("sign-out must expire the session cookie")
	}
	if c.do(http.MethodGet, "/v1/me", "https://evil.example.invalid", session).Code != http.StatusForbidden {
		t.Fatal("GET /v1/me must not reveal the person to another origin")
	}
	if c.log.Len() != 0 {
		t.Fatal("a successful sign-in must not log")
	}
}

func TestFailedSignInRedirectsWithoutDetail(t *testing.T) {
	c := newSignInClient(t, true)
	start := c.do(http.MethodGet, "/v1/auth/google/start", "")
	query := url.Values{"state": {"forged"}, "code": {"auth-code"}, "error_description": {"secret detail"}}.Encode()
	w := c.do(http.MethodGet, "/v1/auth/google/callback?"+query, "", start.Result().Cookies()...)
	if w.Code != http.StatusSeeOther || w.Header().Get("Location") != origin+"/guide?sign_in=failed" {
		t.Fatalf("failed callback = %d %q", w.Code, w.Header().Get("Location"))
	}
	for _, cookie := range w.Result().Cookies() {
		if cookie.Name == "huquqim_auth" && cookie.Value != "" {
			t.Fatal("a failed callback must not set a session")
		}
	}
	if logged := c.log.String(); !strings.Contains(logged, "sign_in_failed") ||
		strings.Contains(logged, "secret detail") || strings.Contains(logged, "auth-code") {
		t.Fatal("the failure must be logged by code only")
	}
}

func TestOptionalAndOffSignIn(t *testing.T) {
	optional := newSignInClient(t, false)
	message := guidetest.Demos[0].Wages
	if optional.guide(t, &message).Code != http.StatusOK {
		t.Fatal("optional sign-in must leave the guide open")
	}
	if body := me(t, optional.do(http.MethodGet, "/v1/me", origin)); body.SignIn != "optional" {
		t.Fatal("GET /v1/me must report optional sign-in")
	}
	off := &signInClient{clientTest: newTestClient(t, &fakeRepository{snap: guidetest.Snapshot(t)}, nil, Options{})}
	if body := me(t, off.do(http.MethodGet, "/v1/me", origin)); body.SignIn != "off" || body.User != nil {
		t.Fatal("without Google settings sign-in is off")
	}
	if off.do(http.MethodGet, "/v1/auth/google/start", "").Code != http.StatusNotFound {
		t.Fatal("sign-in routes must not exist without Google settings")
	}
}

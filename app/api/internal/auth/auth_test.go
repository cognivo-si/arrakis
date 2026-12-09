package auth

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
)

var now = time.Date(2026, 12, 3, 9, 0, 0, 0, time.UTC)

type fakeUsers struct {
	subjects map[string]User
	err      error
}

func (f *fakeUsers) UpsertGoogleUser(_ context.Context, subject, email, name string) (string, error) {
	if f.err != nil {
		return "", f.err
	}
	id := "user-" + subject
	f.subjects[id] = User{ID: id, Email: email, Name: name}
	return id, nil
}

func (f *fakeUsers) LoadUser(_ context.Context, id string) (User, bool, error) {
	user, ok := f.subjects[id]
	return user, ok, nil
}

// google fakes the token endpoint; claims edits the ID token it returns for each exchange.
type google struct {
	form   url.Values
	claims func(map[string]any)
	status int
}

func (g *google) handler(nonce *string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		_ = r.ParseForm()
		g.form = r.PostForm
		if g.status != 0 {
			w.WriteHeader(g.status)
			return
		}
		claims := map[string]any{"iss": "https://accounts.google.com", "aud": "client-id", "sub": "1001",
			"email": "person@example.invalid", "email_verified": true, "name": "Test Person", "nonce": *nonce,
			"exp": now.Add(time.Hour).Unix(), "iat": now.Unix()}
		if g.claims != nil {
			g.claims(claims)
		}
		payload, _ := json.Marshal(claims)
		token := "e30." + base64.RawURLEncoding.EncodeToString(payload) + ".sig"
		_ = json.NewEncoder(w).Encode(map[string]string{"id_token": token, "access_token": "unused"})
	}
}

type flow struct {
	service *Service
	users   *fakeUsers
	google  *google
	nonce   string
}

func newFlow(t *testing.T) *flow {
	t.Helper()
	f := &flow{users: &fakeUsers{subjects: map[string]User{}}, google: &google{}}
	srv := httptest.NewServer(f.google.handler(&f.nonce))
	t.Cleanup(srv.Close)
	service, err := New(make([]byte, 32), f.users, Config{ClientID: "client-id", ClientSecret: "client-secret",
		RedirectURL: "http://localhost:8080/v1/auth/google/callback", AuthURL: "https://accounts.example.invalid/auth",
		TokenURL: srv.URL, Required: true, Now: func() time.Time { return now }})
	if err != nil {
		t.Fatal(err)
	}
	f.service = service
	return f
}

// start runs Start and returns Google's redirect parameters and the login cookie.
func (f *flow) start(t *testing.T) (url.Values, *http.Cookie) {
	t.Helper()
	w := httptest.NewRecorder()
	f.service.Start(w, httptest.NewRequest(http.MethodGet, "/v1/auth/google/start", nil))
	location, err := url.Parse(w.Header().Get("Location"))
	if err != nil || w.Code != http.StatusFound || len(w.Result().Cookies()) != 1 {
		t.Fatalf("start = %d %q", w.Code, w.Header().Get("Location"))
	}
	f.nonce = location.Query().Get("nonce")
	return location.Query(), w.Result().Cookies()[0]
}

func (f *flow) callback(t *testing.T, query string, cookie *http.Cookie) (*httptest.ResponseRecorder, error) {
	t.Helper()
	r := httptest.NewRequest(http.MethodGet, "/v1/auth/google/callback?"+query, nil)
	if cookie != nil {
		r.AddCookie(cookie)
	}
	w := httptest.NewRecorder()
	return w, f.service.Callback(w, r)
}

func session(w *httptest.ResponseRecorder) *http.Cookie {
	for _, c := range w.Result().Cookies() {
		if c.Name == "huquqim_auth" && c.Value != "" {
			return c
		}
	}
	return nil
}

func TestStartUsesPKCEAndABoundState(t *testing.T) {
	f := newFlow(t)
	query, cookie := f.start(t)
	for key, want := range map[string]string{"client_id": "client-id", "response_type": "code",
		"scope": "openid email profile", "code_challenge_method": "S256",
		"redirect_uri": "http://localhost:8080/v1/auth/google/callback"} {
		if query.Get(key) != want {
			t.Fatalf("%s = %q, want %q", key, query.Get(key), want)
		}
	}
	if query.Get("state") == "" || query.Get("nonce") == "" || len(query.Get("code_challenge")) != 43 {
		t.Fatal("state, nonce and an S256 challenge are required")
	}
	if !cookie.HttpOnly || cookie.SameSite != http.SameSiteLaxMode || cookie.Path != callbackPath ||
		strings.Contains(cookie.Value, query.Get("state")) {
		t.Fatal("the login cookie must be HttpOnly, Lax, scoped to the callback and encrypted")
	}
}

func TestCallbackSignsInAVerifiedGoogleAccount(t *testing.T) {
	f := newFlow(t)
	query, cookie := f.start(t)
	w, err := f.callback(t, url.Values{"state": {query.Get("state")}, "code": {"auth-code"}}.Encode(), cookie)
	if err != nil {
		t.Fatal(err)
	}
	verifier := f.google.form.Get("code_verifier")
	challenge := sha256.Sum256([]byte(verifier))
	if base64.RawURLEncoding.EncodeToString(challenge[:]) != query.Get("code_challenge") ||
		f.google.form.Get("code") != "auth-code" || f.google.form.Get("client_secret") != "client-secret" ||
		f.google.form.Get("redirect_uri") != query.Get("redirect_uri") {
		t.Fatal("the token exchange must send the code, secret, redirect URI and PKCE verifier")
	}
	auth := session(w)
	if auth == nil || !auth.HttpOnly || auth.SameSite != http.SameSiteStrictMode || strings.Contains(auth.Value, "user-1001") {
		t.Fatal("a signed-in session must be an encrypted, HttpOnly, Strict cookie")
	}
	r := httptest.NewRequest(http.MethodGet, "/v1/me", nil)
	r.AddCookie(auth)
	user, ok, err := f.service.User(r)
	if err != nil || !ok || user.Email != "person@example.invalid" || user.Name != "Test Person" {
		t.Fatalf("user = %+v %t %v", user, ok, err)
	}
	now = now.Add(sessionTTL + time.Second)
	defer func() { now = now.Add(-sessionTTL - time.Second) }()
	if _, ok, _ := f.service.User(r); ok {
		t.Fatal("an expired session must not sign anyone in")
	}
}

func TestCallbackRejects(t *testing.T) {
	cases := map[string]struct {
		query  func(state string) url.Values
		cookie bool
		claims func(map[string]any)
		status int
	}{
		"missing_cookie": {cookie: false},
		"wrong_state":    {query: func(string) url.Values { return url.Values{"state": {"other"}, "code": {"c"}} }, cookie: true},
		"google_error": {query: func(state string) url.Values {
			return url.Values{"state": {state}, "error": {"access_denied"}}
		}, cookie: true},
		"token_endpoint_error": {cookie: true, status: http.StatusBadRequest},
		"wrong_audience":       {cookie: true, claims: func(c map[string]any) { c["aud"] = "someone-else" }},
		"wrong_issuer":         {cookie: true, claims: func(c map[string]any) { c["iss"] = "https://evil.example.invalid" }},
		"expired":              {cookie: true, claims: func(c map[string]any) { c["exp"] = now.Add(-time.Minute).Unix() }},
		"replayed_nonce":       {cookie: true, claims: func(c map[string]any) { c["nonce"] = "stale" }},
		"unverified_email":     {cookie: true, claims: func(c map[string]any) { c["email_verified"] = false }},
		"no_subject":           {cookie: true, claims: func(c map[string]any) { c["sub"] = "" }},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			f := newFlow(t)
			f.google.claims, f.google.status = tc.claims, tc.status
			query, cookie := f.start(t)
			values := url.Values{"state": {query.Get("state")}, "code": {"c"}}
			if tc.query != nil {
				values = tc.query(query.Get("state"))
			}
			if !tc.cookie {
				cookie = nil
			}
			w, err := f.callback(t, values.Encode(), cookie)
			if err == nil || session(w) != nil || len(f.users.subjects) != 0 {
				t.Fatal("a failed callback must not sign anyone in")
			}
		})
	}
}

func TestSignOutAndTamperedCookies(t *testing.T) {
	f := newFlow(t)
	w := httptest.NewRecorder()
	f.service.SignOut(w)
	if cleared := w.Result().Cookies(); len(cleared) != 1 || cleared[0].MaxAge >= 0 {
		t.Fatal("sign-out must expire the session cookie")
	}
	r := httptest.NewRequest(http.MethodGet, "/v1/me", nil)
	r.AddCookie(&http.Cookie{Name: "huquqim_auth", Value: base64.RawURLEncoding.EncodeToString(make([]byte, 64))})
	if _, ok, err := f.service.User(r); ok || err != nil {
		t.Fatal("a forged session cookie must be ignored")
	}
	if _, err := New(make([]byte, 32), f.users, Config{ClientID: "id"}); err == nil {
		t.Fatal("incomplete Google settings must be rejected")
	}
}

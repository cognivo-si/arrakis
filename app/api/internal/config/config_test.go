package config

import (
	"encoding/base64"
	"strings"
	"testing"
	"time"
)

func TestConfig(t *testing.T) {
	baseline := map[string]string{
		"DATABASE_URL": "postgres://localhost/guide?sslmode=disable", "ALLOWED_ORIGIN": "http://localhost:3000",
		"STATE_TOKEN_KEY":  base64.StdEncoding.EncodeToString(make([]byte, 32)),
		"GOOGLE_CLIENT_ID": "client.apps.googleusercontent.com", "GOOGLE_CLIENT_SECRET": "test-secret",
		"GOOGLE_REDIRECT_URL": "https://api.example.invalid/v1/auth/google/callback",
	}
	for _, tc := range []struct{ key, value string }{
		{"DATABASE_URL", ""}, {"STATE_TOKEN_KEY", "c2hvcnQ="}, {"STATE_TOKEN_TTL", "-1m"},
		{"ALLOW_DRAFT_RULES", "yes"}, {"COOKIE_SECURE", "FALSE"}, {"ANALYZE_URL", "file:///tmp/test"},
		{"ANALYZE_URL", "http://127.0.0.1:8081"}, {"LISTEN_ADDR", "127.0.0.1:99999"},
		{"ALLOWED_ORIGIN", "http://localhost:3000/extra"}, {"SESSION_RATE_PER_MINUTE", "0"}, {"IP_RATE_PER_MINUTE", "-1"},
		{"REQUIRE_SIGN_IN", "yes"}, {"GUIDED_ANSWERS", "no"}, {"GUIDED_ANSWERS", "false"}, {"GOOGLE_CLIENT_ID", ""}, {"GOOGLE_CLIENT_SECRET", ""},
		{"GOOGLE_REDIRECT_URL", "https://api.example.invalid/elsewhere"},
		{"GOOGLE_REDIRECT_URL", "http://api.example.invalid/v1/auth/google/callback"},
	} {
		t.Run(tc.key+":"+tc.value, func(t *testing.T) {
			_, err := parse(func(key string) (string, bool) {
				if key == tc.key {
					return tc.value, true
				}
				value, ok := baseline[key]
				return value, ok
			})
			if err == nil || !strings.Contains(err.Error(), tc.key) && tc.key != "ANALYZE_URL" {
				t.Fatalf("invalid %s was accepted or mislabeled", tc.key)
			}
		})
	}
	t.Run("defaults_and_local_stub", func(t *testing.T) {
		c, err := parse(func(key string) (string, bool) {
			value, ok := baseline[key]
			return value, ok
		})
		if err != nil || !c.CookieSecure || c.AllowDraftRules || c.StateTokenTTL != 30*time.Minute ||
			c.ListenAddr != "127.0.0.1:8080" || c.AnalyzeURL != "" || c.SessionPerMinute != 30 || c.IPPerMinute != 120 ||
			!c.RequireSignIn || c.GoogleRedirectURL != baseline["GOOGLE_REDIRECT_URL"] {
			t.Fatal("unexpected default API configuration")
		}
		baseline["ANALYZE_URL"], baseline["ANALYZE_TOKEN"], baseline["COOKIE_SECURE"] = "http://127.0.0.1:8081", "test-token", "false"
		c, err = parse(func(key string) (string, bool) {
			value, ok := baseline[key]
			return value, ok
		})
		if err != nil || c.CookieSecure || c.AnalyzeURL != "http://127.0.0.1:8081/internal/v1/analyze" {
			t.Fatal("local demo configuration was rejected")
		}
		baseline["ALLOWED_ORIGIN"] = "http://example.com"
		if _, err := parse(func(key string) (string, bool) {
			value, ok := baseline[key]
			return value, ok
		}); err == nil {
			t.Fatal("non-loopback insecure cookie configuration was accepted")
		}
	})
}

func TestPreviousStateKey(t *testing.T) {
	current, other := base64.StdEncoding.EncodeToString(make([]byte, 32)), base64.StdEncoding.EncodeToString([]byte("fedcba9876543210fedcba9876543210"))
	load := func(previous string) (Config, error) {
		env := map[string]string{"DATABASE_URL": "postgres://localhost/guide?sslmode=disable", "ALLOWED_ORIGIN": "http://localhost:3000",
			"STATE_TOKEN_KEY": current, "COOKIE_SECURE": "false", "REQUIRE_SIGN_IN": "false", "STATE_TOKEN_KEY_PREVIOUS": previous}
		return parse(func(key string) (string, bool) { value, ok := env[key]; return value, ok })
	}
	if c, err := load(""); err != nil || c.StateTokenKeyPrevious != nil {
		t.Fatal("an empty previous key means no rotation")
	}
	if c, err := load(other); err != nil || len(c.StateTokenKeyPrevious) != 32 {
		t.Fatal("a different 32-byte previous key must load")
	}
	for _, bad := range []string{current, "c2hvcnQ=", "not base64"} {
		if _, err := load(bad); err == nil || strings.Contains(err.Error(), bad) {
			t.Fatalf("previous key %q must be rejected without echoing it", bad)
		}
	}
}

func TestSignInConfig(t *testing.T) {
	base := map[string]string{
		"DATABASE_URL": "postgres://localhost/guide?sslmode=disable", "ALLOWED_ORIGIN": "http://localhost:3000",
		"STATE_TOKEN_KEY": base64.StdEncoding.EncodeToString(make([]byte, 32)), "COOKIE_SECURE": "false",
	}
	load := func(extra map[string]string) (Config, error) {
		return parse(func(key string) (string, bool) {
			if value, ok := extra[key]; ok {
				return value, true
			}
			value, ok := base[key]
			return value, ok
		})
	}
	if _, err := load(nil); err == nil {
		t.Fatal("sign-in is required by default, so missing Google settings must be rejected")
	}
	if c, err := load(map[string]string{"REQUIRE_SIGN_IN": "false"}); err != nil || c.RequireSignIn || c.GoogleClientID != "" {
		t.Fatal("REQUIRE_SIGN_IN=false must allow a local run without Google")
	}
	local := map[string]string{"GOOGLE_CLIENT_ID": "id", "GOOGLE_CLIENT_SECRET": "secret",
		"GOOGLE_REDIRECT_URL": "http://localhost:8080/v1/auth/google/callback"}
	if c, err := load(local); err != nil || !c.RequireSignIn {
		t.Fatal("a loopback HTTP callback is allowed with COOKIE_SECURE=false")
	}
	local["REQUIRE_SIGN_IN"], local["GOOGLE_CLIENT_SECRET"] = "false", ""
	if _, err := load(local); err == nil {
		t.Fatal("partial Google settings must be rejected even when sign-in is optional")
	}
	local["GOOGLE_CLIENT_SECRET"] = "secret"
	if _, err := load(local); err != nil {
		t.Fatal("optional sign-in with full Google settings must load")
	}
	if _, err := load(map[string]string{"REQUIRE_SIGN_IN": "false", "GOOGLE_CLIENT_ID": "id", "GOOGLE_CLIENT_SECRET": "a secret",
		"GOOGLE_REDIRECT_URL": "http://localhost:8080/v1/auth/google/callback"}); err == nil || strings.Contains(err.Error(), "a secret") {
		t.Fatal("a malformed secret must be rejected without echoing it")
	}

	email := map[string]string{"EMAIL_SIGN_IN": "true", "SMTP_ADDR": "localhost:1025", "MAIL_FROM": "Huquqim AI <no-reply@example.invalid>"}
	c, err := load(email)
	if err != nil || !c.RequireSignIn || !c.EmailSignIn || c.GoogleClientID != "" || c.MailFrom.Address != "no-reply@example.invalid" {
		t.Fatal("email sign-in alone must satisfy REQUIRE_SIGN_IN=true")
	}
	for key, value := range map[string]string{"SMTP_ADDR": "localhost", "MAIL_FROM": "not an address", "SMTP_USERNAME": "user",
		"EMAIL_SIGN_IN": "yes"} {
		broken := map[string]string{key: value}
		for k, v := range email {
			if _, set := broken[k]; !set {
				broken[k] = v
			}
		}
		if _, err := load(broken); err == nil {
			t.Fatalf("%s=%q must be rejected", key, value)
		}
	}
	if _, err := load(map[string]string{"SMTP_ADDR": "nonsense"}); err == nil {
		t.Fatal("mail settings without EMAIL_SIGN_IN must not satisfy REQUIRE_SIGN_IN=true")
	}
}

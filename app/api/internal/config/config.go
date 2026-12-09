package config

import (
	"bytes"
	"encoding/base64"
	"errors"
	"net"
	"net/mail"
	"net/url"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"
)

type Config struct {
	DatabaseURL, AnalyzeURL, AnalyzeToken, ListenAddr, AllowedOrigin string
	GenerateURL                                                      string
	GoogleClientID, GoogleClientSecret, GoogleRedirectURL            string
	// EmailSignIn turns on email and password accounts; it needs SMTP_ADDR and MAIL_FROM.
	SMTPAddr, SMTPUsername, SMTPPassword string
	MailFrom                             *mail.Address
	EmailSignIn                          bool
	StateTokenKey                        []byte
	// StateTokenKeyPrevious, when set, is the key being rotated out: tokens and cookies it sealed still open.
	StateTokenKeyPrevious                          []byte
	StateTokenTTL, GenerateTimeout, AnalyzeTimeout time.Duration
	// GuidedAnswers=false answers every case at the general level; it needs GENERAL_ANSWERS=true.
	AllowDraftRules, CookieSecure, GeneralAnswers, GuidedAnswers, RequireSignIn bool
	SessionPerMinute, IPPerMinute                                               int
}

func Load() (Config, error) { return parse(os.LookupEnv) }

func parse(env func(string) (string, bool)) (Config, error) {
	var c Config
	get := func(key, fallback string) string {
		if value, ok := env(key); ok {
			return value
		}
		return fallback
	}
	c.DatabaseURL = get("DATABASE_URL", "")
	if _, err := pgxpool.ParseConfig(c.DatabaseURL); c.DatabaseURL == "" || err != nil {
		return c, errors.New("invalid DATABASE_URL")
	}
	key, err := base64.StdEncoding.Strict().DecodeString(get("STATE_TOKEN_KEY", ""))
	if err != nil || len(key) != 32 {
		return c, errors.New("STATE_TOKEN_KEY must be 32 base64-encoded bytes")
	}
	c.StateTokenKey = key
	if previous := get("STATE_TOKEN_KEY_PREVIOUS", ""); previous != "" {
		old, err := base64.StdEncoding.Strict().DecodeString(previous)
		if err != nil || len(old) != 32 || bytes.Equal(old, key) {
			return c, errors.New("STATE_TOKEN_KEY_PREVIOUS must be 32 base64-encoded bytes, different from STATE_TOKEN_KEY")
		}
		c.StateTokenKeyPrevious = old
	}
	c.StateTokenTTL, err = time.ParseDuration(get("STATE_TOKEN_TTL", "30m"))
	if err != nil || c.StateTokenTTL < time.Second {
		return c, errors.New("invalid STATE_TOKEN_TTL")
	}
	c.AllowDraftRules, err = strictBool(get("ALLOW_DRAFT_RULES", "false"))
	if err != nil {
		return c, errors.New("invalid ALLOW_DRAFT_RULES")
	}
	c.CookieSecure, err = strictBool(get("COOKIE_SECURE", "true"))
	if err != nil {
		return c, errors.New("invalid COOKIE_SECURE")
	}
	c.ListenAddr = get("LISTEN_ADDR", "127.0.0.1:8080")
	_, port, err := net.SplitHostPort(c.ListenAddr)
	portNumber, portErr := strconv.Atoi(port)
	if err != nil || portErr != nil || portNumber < 1 || portNumber > 65535 {
		return c, errors.New("invalid LISTEN_ADDR")
	}
	c.AllowedOrigin = get("ALLOWED_ORIGIN", "")
	origin, err := httpURL(c.AllowedOrigin)
	if err != nil || origin.Path != "" || origin.String() != c.AllowedOrigin {
		return c, errors.New("ALLOWED_ORIGIN must be an exact web origin")
	}
	if !c.CookieSecure && (origin.Scheme != "http" ||
		(origin.Hostname() != "localhost" && !net.ParseIP(origin.Hostname()).IsLoopback())) {
		return c, errors.New("COOKIE_SECURE=false requires a plain-HTTP loopback origin")
	}
	c.AnalyzeURL, c.AnalyzeToken = get("ANALYZE_URL", ""), get("ANALYZE_TOKEN", "")
	if c.AnalyzeURL != "" {
		parsed, err := httpURL(c.AnalyzeURL)
		if err != nil || (parsed.Path != "" && parsed.Path != "/" && parsed.Path != "/internal/v1/analyze") {
			return c, errors.New("invalid ANALYZE_URL")
		}
		if c.AnalyzeToken == "" || strings.ContainsAny(c.AnalyzeToken, " \t\r\n") {
			return c, errors.New("ANALYZE_TOKEN must be a bearer token")
		}
		parsed.Path = "/internal/v1/analyze"
		c.AnalyzeURL = parsed.String()
		parsed.Path = "/internal/v1/generate"
		c.GenerateURL = parsed.String()
	}
	c.GeneralAnswers, err = strictBool(get("GENERAL_ANSWERS", "false"))
	if err != nil || (c.GeneralAnswers && c.AnalyzeURL == "") {
		return c, errors.New("GENERAL_ANSWERS=true requires ANALYZE_URL")
	}
	c.GuidedAnswers, err = strictBool(get("GUIDED_ANSWERS", "true"))
	if err != nil || (!c.GuidedAnswers && !c.GeneralAnswers) {
		return c, errors.New("GUIDED_ANSWERS=false requires GENERAL_ANSWERS=true")
	}
	c.GenerateTimeout, err = time.ParseDuration(get("GENERATE_TIMEOUT", "12s"))
	if err != nil || c.GenerateTimeout < time.Second || c.GenerateTimeout > time.Minute {
		return c, errors.New("invalid GENERATE_TIMEOUT")
	}
	c.AnalyzeTimeout, err = time.ParseDuration(get("ANALYZE_TIMEOUT", "800ms"))
	if err != nil || c.AnalyzeTimeout < 100*time.Millisecond || c.AnalyzeTimeout > 5*time.Second {
		return c, errors.New("invalid ANALYZE_TIMEOUT")
	}
	if err := c.parseSignIn(get); err != nil {
		return c, err
	}
	c.SessionPerMinute, err = strconv.Atoi(get("SESSION_RATE_PER_MINUTE", "30"))
	if err != nil || c.SessionPerMinute < 1 {
		return c, errors.New("invalid SESSION_RATE_PER_MINUTE")
	}
	c.IPPerMinute, err = strconv.Atoi(get("IP_RATE_PER_MINUTE", "120"))
	if err != nil || c.IPPerMinute < 1 {
		return c, errors.New("invalid IP_RATE_PER_MINUTE")
	}
	return c, nil
}

// parseSignIn fails closed: sign-in is required unless REQUIRE_SIGN_IN=false, and then Google, email or
// both must be set up. Partial Google or mail settings are always rejected.
func (c *Config) parseSignIn(get func(string, string) string) error {
	var err error
	c.RequireSignIn, err = strictBool(get("REQUIRE_SIGN_IN", "true"))
	if err != nil {
		return errors.New("invalid REQUIRE_SIGN_IN")
	}
	if err := c.parseEmail(get); err != nil {
		return err
	}
	c.GoogleClientID, c.GoogleClientSecret = get("GOOGLE_CLIENT_ID", ""), get("GOOGLE_CLIENT_SECRET", "")
	c.GoogleRedirectURL = get("GOOGLE_REDIRECT_URL", "")
	set := 0
	for _, value := range []string{c.GoogleClientID, c.GoogleClientSecret, c.GoogleRedirectURL} {
		if value != "" {
			set++
		}
	}
	if set != 0 && set != 3 {
		return errors.New("GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET and GOOGLE_REDIRECT_URL must be set together")
	}
	if c.RequireSignIn && set == 0 && !c.EmailSignIn {
		return errors.New("REQUIRE_SIGN_IN=true requires EMAIL_SIGN_IN=true or GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET and GOOGLE_REDIRECT_URL")
	}
	if set == 0 {
		return nil
	}
	if strings.ContainsAny(c.GoogleClientID+c.GoogleClientSecret, " \t\r\n") {
		return errors.New("invalid GOOGLE_CLIENT_ID or GOOGLE_CLIENT_SECRET")
	}
	redirect, err := httpURL(c.GoogleRedirectURL)
	if err != nil || redirect.Path != "/v1/auth/google/callback" || (c.CookieSecure && redirect.Scheme != "https") {
		return errors.New("GOOGLE_REDIRECT_URL must be the API's /v1/auth/google/callback URL (https unless COOKIE_SECURE=false)")
	}
	return nil
}

func (c *Config) parseEmail(get func(string, string) string) error {
	var err error
	c.EmailSignIn, err = strictBool(get("EMAIL_SIGN_IN", "false"))
	if err != nil {
		return errors.New("invalid EMAIL_SIGN_IN")
	}
	if !c.EmailSignIn {
		return nil
	}
	c.SMTPAddr = get("SMTP_ADDR", "")
	host, port, err := net.SplitHostPort(c.SMTPAddr)
	number, portErr := strconv.Atoi(port)
	if err != nil || host == "" || portErr != nil || number < 1 || number > 65535 {
		return errors.New("EMAIL_SIGN_IN=true requires SMTP_ADDR as host:port")
	}
	c.SMTPUsername, c.SMTPPassword = get("SMTP_USERNAME", ""), get("SMTP_PASSWORD", "")
	if (c.SMTPUsername == "") != (c.SMTPPassword == "") {
		return errors.New("SMTP_USERNAME and SMTP_PASSWORD must be set together")
	}
	from := get("MAIL_FROM", "")
	c.MailFrom, err = mail.ParseAddress(from)
	if err != nil || strings.ContainsAny(from, "\r\n") {
		return errors.New("EMAIL_SIGN_IN=true requires MAIL_FROM as an address, such as Huquqim AI <no-reply@example.uz>")
	}
	return nil
}

func strictBool(value string) (bool, error) {
	switch value {
	case "true":
		return true, nil
	case "false":
		return false, nil
	default:
		return false, errors.New("expected true or false")
	}
}

func httpURL(value string) (*url.URL, error) {
	parsed, err := url.Parse(value)
	if err != nil || parsed.Hostname() == "" || parsed.User != nil || parsed.Fragment != "" ||
		parsed.RawQuery != "" || parsed.ForceQuery || (parsed.Scheme != "https" && parsed.Scheme != "http") {
		return nil, errors.New("invalid HTTP URL")
	}
	if port := parsed.Port(); port != "" {
		number, err := strconv.Atoi(port)
		if err != nil || number < 1 || number > 65535 {
			return nil, errors.New("invalid HTTP port")
		}
	}
	return parsed, nil
}

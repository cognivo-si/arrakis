package httpapi

import (
	"bytes"
	"context"
	"crypto/aes"
	"crypto/cipher"
	"encoding/base64"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
	"github.com/sunnakh/huquqim-app/api/internal/release"
	"github.com/sunnakh/huquqim-app/api/internal/state"
	"github.com/sunnakh/huquqim-app/api/internal/store"
	"github.com/sunnakh/huquqim-app/api/internal/wire"
)

const origin = "http://localhost:3000"
const dismissalSpan = "lexuz:-6257288:uz_latn:0:153#cp:0:259"

var sampleTime = time.Date(2026, time.December, 2, 5, 0, 0, 0, time.UTC)
var testKey = []byte("0123456789abcdef0123456789abcdef")

type fakeRepository struct {
	snap                             engine.Snapshot
	calls                            []string
	events                           []store.Event
	loadError, readError, eventError error
	hit                              bool
	withdrawalRule, withdrawalSpan   string
	passages                         []engine.Passage
	passageIDs                       []string
}

func (f *fakeRepository) LoadPassages(_ context.Context, _ string, ids []string) ([]engine.Passage, error) {
	f.calls = append(f.calls, "passages")
	f.passageIDs = ids
	out := []engine.Passage{}
	for _, id := range ids {
		for _, p := range f.passages {
			if p.ID == id {
				out = append(out, p)
			}
		}
	}
	return out, f.readError
}

func (f *fakeRepository) LoadSnapshot(_ context.Context, _ string) (engine.Snapshot, error) {
	f.calls = append(f.calls, "snapshot")
	return f.snap, f.loadError
}

func (f *fakeRepository) Withdrawn(_ context.Context, rule string, _ int, spans, _ []string, _ []string) (bool, error) {
	f.calls = append(f.calls, "withdrawal_read")
	f.withdrawalRule = rule
	if len(spans) > 0 {
		f.withdrawalSpan = spans[0]
	}
	return f.hit, f.readError
}

func (f *fakeRepository) InsertDecisionEvent(_ context.Context, event store.Event) error {
	f.calls = append(f.calls, "event_write")
	f.events = append(f.events, event)
	return f.eventError
}

func (f *fakeRepository) Ready(context.Context) error { return f.loadError }

type resolverFunc func(context.Context, analyze.In) (engine.Proposals, string)

func (f resolverFunc) Resolve(ctx context.Context, in analyze.In) (engine.Proposals, string) {
	return f(ctx, in)
}

type clientTest struct {
	handler http.Handler
	schemas Schemas
	log     *bytes.Buffer
	cookie  *http.Cookie
	token   *string
	now     time.Time
	locale  string
}

func newTestClient(t testing.TB, repo Repository, resolve Resolver, options Options) *clientTest {
	t.Helper()
	schemas, err := LoadSchemas()
	if err != nil {
		t.Fatal(err)
	}
	codec, err := state.New(testKey, 30*time.Minute, schemas.State)
	if err != nil {
		t.Fatal(err)
	}
	c := &clientTest{schemas: schemas, log: &bytes.Buffer{}, now: sampleTime, locale: "uz_latn"}
	options.Origin, options.Now, options.Logger = origin, func() time.Time { return c.now }, slog.New(slog.NewJSONHandler(c.log, nil))
	if resolve == nil {
		resolve = analyze.Chain{}
	}
	c.handler = New(repo, resolve, codec, schemas, options)
	return c
}

func (c *clientTest) raw(t testing.TB, method, path, raw, requestOrigin, contentType string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(raw))
	req.Header.Set("Origin", requestOrigin)
	req.Header.Set("Content-Type", contentType)
	if c.cookie != nil {
		req.AddCookie(c.cookie)
	}
	w := httptest.NewRecorder()
	c.handler.ServeHTTP(w, req)
	if w.Code != http.StatusNoContent {
		doc, err := release.DecodeJSON(w.Body.Bytes())
		if err != nil || wire.Match(c.schemas.Response, doc) != nil {
			var envelope map[string]json.RawMessage
			_ = json.Unmarshal(w.Body.Bytes(), &envelope)
			// Do not print an invalid response because it may contain session data.
			t.Fatalf("HTTP %d response violates the public schema (state: %s)", w.Code, envelope["state"])
		}
	}
	result := w.Result()
	defer func() { _ = result.Body.Close() }()
	if cookies := result.Cookies(); len(cookies) > 0 {
		c.cookie = cookies[0]
	}
	return w
}

func (c *clientTest) guide(t testing.TB, message *string, actions ...engine.Action) *httptest.ResponseRecorder {
	t.Helper()
	// Action values are tagged unions on the wire, with absent fields omitted.
	items := make([]map[string]any, 0, len(actions))
	for _, action := range actions {
		row := map[string]any{"type": action.Type}
		for key, val := range map[string]string{"journey": action.Journey, "fact_ref": action.FactRef, "question_id": action.QuestionID} {
			if val != "" {
				row[key] = val
			}
		}
		if action.Value != nil {
			row["value"] = action.Value
		}
		items = append(items, row)
	}
	data, err := json.Marshal(map[string]any{"message": message, "answer_locale": c.locale, "actions": items, "state_token": c.token})
	if err != nil {
		t.Fatal(err)
	}
	return c.raw(t, http.MethodPost, "/v1/guide", string(data), origin, "application/json")
}

func (c *clientTest) step(t testing.TB, message *string, actions ...engine.Action) engine.Decision {
	t.Helper()
	r := c.guide(t, message, actions...)
	if r.Code != http.StatusOK {
		var body errorBody
		_ = json.Unmarshal(r.Body.Bytes(), &body)
		t.Fatalf("guide returned HTTP %d (%s)", r.Code, body.Error.Code)
	}
	var decision engine.Decision
	if err := json.Unmarshal(r.Body.Bytes(), &decision); err != nil {
		t.Fatal("decision failed to decode")
	}
	c.token = &decision.StateToken
	return decision
}

func requireError(t testing.TB, w *httptest.ResponseRecorder, status int, code string) {
	t.Helper()
	var body errorBody
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil || w.Code != status || body.Error.Code != code ||
		w.Header().Get("X-Request-Id") != body.RequestID {
		t.Fatalf("HTTP error = %d/%q, want %d/%q", w.Code, body.Error.Code, status, code)
	}
	if (status == 429 || status == 503) && w.Header().Get("Retry-After") == "" {
		t.Fatal("transient response missing Retry-After")
	}
}

func prepareWages(t testing.TB, c *clientTest) {
	t.Helper()
	prepareWagesIn(t, c, guidetest.Demos[0].Wages)
}

func prepareWagesIn(t testing.TB, c *clientTest, message string) engine.Decision {
	t.Helper()
	first := c.step(t, &message)
	if first.State != engine.Clarify || first.Question == nil || first.Question.Field != "payment_month" {
		t.Fatal("the first wages turn should ask for the unconfirmed month")
	}
	next := c.step(t, nil, guidetest.Confirm(first.Facts)...)
	if next.State != engine.Clarify || next.Question == nil || next.Question.Field != "payment_year" {
		t.Fatal("confirming known proposals should leave the year pending")
	}
	return next
}

func proposeWageYear(t testing.TB, c *clientTest) engine.Action {
	t.Helper()
	d := c.step(t, &guidetest.Demos[0].Year)
	if d.State != engine.Clarify || d.Question == nil || d.Question.Field != "payment_year" ||
		string(d.Question.ProposedValue) != "2026" || len(d.Claims) != 0 {
		t.Fatal("a typed year must remain a proposal")
	}
	return engine.Action{Type: "confirm_fact", FactRef: guidetest.Fact(t, d, "payment_year").Ref}
}

func requireWageGuide(t testing.TB, decision engine.Decision) {
	t.Helper()
	if decision.State != engine.Guide || !decision.Draft || decision.Question != nil || len(decision.Claims) != 1 ||
		len(decision.Claims[0].Citations) != 1 || decision.Claims[0].Citations[0].SpanID != guidetest.WageSpan {
		t.Fatalf("expected a draft guide citing the Art. 253 demo span, got %s/%s",
			decision.State, engine.Text(decision.Reason))
	}
}

func TestHTTPGuideOrderingAndPrivacy(t *testing.T) {
	repo := &fakeRepository{snap: guidetest.Snapshot(t), eventError: errors.New("private driver input")}
	c := newTestClient(t, repo, recordingAnalyze(repo), Options{AllowDraft: true, CookieSecure: true})
	prepareWages(t, c)
	if c.cookie == nil || c.cookie.Name != "__Host-huquqim_sid" || !c.cookie.HttpOnly || !c.cookie.Secure ||
		c.cookie.SameSite != http.SameSiteStrictMode || c.cookie.Path != "/" || c.cookie.Domain != "" {
		t.Fatal("secure cookie attributes differ from the contract")
	}
	confirmation := proposeWageYear(t, c)
	prior := *c.token
	repo.calls = nil
	decision := c.step(t, &guidetest.Demos[0].Year, confirmation)
	requireWageGuide(t, decision)
	if !slices.Equal(repo.calls, []string{"snapshot", "analyze", "withdrawal_read", "event_write"}) ||
		repo.withdrawalRule != "W1" || repo.withdrawalSpan != guidetest.WageSpan {
		t.Fatalf("guide database call order = %v", repo.calls)
	}
	if len(repo.events) != 4 || repo.events[3].Fallback != "analyze_off" {
		t.Fatal("expected four bounded events and a recorded off fallback")
	}
	logs := c.log.String()
	if strings.Count(logs, `"code":"event_write_failed"`) != 4 {
		t.Fatal("each event write failure should produce a bounded diagnostic")
	}
	for _, value := range []string{guidetest.Demos[0].Wages, guidetest.Demos[0].Year, prior, decision.StateToken, "2026", "partial", "private driver input"} {
		// 2026 is also the system logging timestamp. Match fact values as JSON values.
		if value == "2026" {
			value = `:2026`
		}
		if strings.Contains(logs, value) {
			t.Fatal("private input appeared in application logs")
		}
	}

	t.Run("professional_help_with_claims", func(t *testing.T) {
		snap := guidetest.Snapshot(t)
		snap.Channels = []engine.ChannelRecord{
			{ID: "counsel", Kind: "website", Destination: "https://example.test", Labels: map[string]string{"uz_latn": "Referral"}},
		}
		repo := &fakeRepository{snap: snap}
		client := newTestClient(t, repo, recordingAnalyze(repo), Options{AllowDraft: true})
		cue := "Meni ishdan bo‘shatishdi."
		pending := client.step(t, &cue)
		requireDismissalQuestion(t, pending)
		if slices.Contains(repo.calls, "withdrawal_read") {
			t.Fatal("clarification with no claims should skip the withdrawal read")
		}
		repo.calls = nil
		cited := client.step(t, &cue, answer(pending, `"yes"`))
		requireProfessionalHelp(t, cited)
		if !cited.Draft || len(cited.Claims) != 1 || cited.NextAction == nil || len(cited.Channels) != 1 {
			t.Fatal("expected a dismissal claim, next action, and referral channel")
		}
		if !slices.Equal(repo.calls, []string{"snapshot", "analyze", "withdrawal_read", "event_write"}) ||
			repo.withdrawalRule != "RISK-DISMISSAL" || repo.withdrawalSpan != dismissalSpan {
			t.Fatalf("professional_help database call order = %v", repo.calls)
		}
		repo.hit = true
		repo.calls = nil
		withheld := client.step(t, nil)
		requireProfessionalHelp(t, withheld)
		if withheld.Draft || len(withheld.Claims) != 0 || withheld.NextAction != nil || !slices.Equal(withheld.Channels, cited.Channels) {
			t.Fatal("the withdrawal should clear draft guidance and preserve referrals")
		}
		if !slices.Equal(repo.calls, []string{"snapshot", "withdrawal_read", "event_write"}) ||
			repo.events[len(repo.events)-1].State != engine.ProfessionalHelp || repo.events[len(repo.events)-1].ReasonCode != "risk_dismissal" {
			t.Fatal("withheld guidance should retain the recorded escalation")
		}
	})
}

func recordingAnalyze(repo *fakeRepository) resolverFunc {
	chain := analyze.Chain{}
	return func(ctx context.Context, in analyze.In) (engine.Proposals, string) {
		repo.calls = append(repo.calls, "analyze")
		return chain.Resolve(ctx, in)
	}
}

func TestHTTPCorrectionSupersedesAcrossStateTokens(t *testing.T) {
	c := newTestClient(t, &fakeRepository{snap: guidetest.Snapshot(t)}, nil, Options{AllowDraft: true})
	prepareWages(t, c)
	guide := c.step(t, nil, proposeWageYear(t, c))
	requireWageGuide(t, guide)
	pending := c.step(t, &guidetest.Demos[0].Paid)
	if pending.State != engine.Clarify || pending.Question == nil || pending.Question.Field != "payment_status" ||
		string(pending.Question.ProposedValue) != `"full"` || pending.SupersededID != nil || len(pending.Claims) != 0 {
		t.Fatal("unconfirmed correction should withhold the guide")
	}
	result := c.step(t, nil, engine.Action{Type: "confirm_fact", FactRef: guidetest.Fact(t, pending, "payment_status").Ref})
	if result.State != engine.Limited || engine.Text(result.Reason) != "predicates_false" || engine.Text(result.SupersededID) != guide.ID {
		t.Fatal("correction did not supersede the original guide across state tokens")
	}
}

func TestHTTPGuideErrors(t *testing.T) {
	snap := guidetest.Snapshot(t)
	valid := `{"message":null,"answer_locale":"uz_latn","actions":[],"state_token":null}`
	for _, tc := range []struct {
		name, body, origin, content, code string
		status                            int
	}{
		{"unknown_field", strings.TrimSuffix(valid, "}") + `,"extra":1}`, origin, "application/json", "invalid_request", 422},
		{"bad_locale", strings.Replace(valid, "uz_latn", "en", 1), origin, "application/json", "invalid_request", 422},
		{"4001_code_points", strings.Replace(valid, `"message":null`, `"message":"`+strings.Repeat("🙂", 4001)+`"`, 1), origin, "application/json", "invalid_request", 422},
		{"whitespace", strings.Replace(valid, `"message":null`, `"message":" \t\n\u00a0"`, 1), origin, "application/json", "invalid_request", 422},
		{"bad_action_shape", strings.Replace(valid, "[]", `[{"type":"confirm_fact","fact_ref":123}]`, 1), origin, "application/json", "invalid_request", 422},
		{"unsupported_media_type", valid, origin, "text/plain", "unsupported_media_type", 415},
		{"body_too_large", valid + strings.Repeat(" ", maxBody), origin, "application/json", "body_too_large", 413},
		{"origin", valid, "https://other.example", "application/json", "origin_rejected", 403},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := newTestClient(t, &fakeRepository{snap: snap}, nil, Options{})
			w := c.raw(t, http.MethodPost, "/v1/guide", tc.body, tc.origin, tc.content)
			requireError(t, w, tc.status, tc.code)
			if c.log.Len() != 0 {
				t.Fatal("invalid private input was logged")
			}
		})
	}
	t.Run("rate_limit_session", func(t *testing.T) {
		c := newTestClient(t, &fakeRepository{snap: snap}, nil, Options{SessionPerMinute: 1})
		c.step(t, nil)
		w := c.guide(t, nil)
		requireError(t, w, 429, "rate_limited")
		if w.Header().Get("Access-Control-Expose-Headers") != "Retry-After" {
			t.Fatal("the cross-origin web client cannot read Retry-After")
		}
	})
	t.Run("rate_limit_ip_across_sessions", func(t *testing.T) {
		c := newTestClient(t, &fakeRepository{snap: snap}, nil, Options{IPPerMinute: 1})
		c.step(t, nil)
		c.cookie, c.token = nil, nil
		requireError(t, c.guide(t, nil), 429, "rate_limited")
	})
	t.Run("snapshot_unavailable", func(t *testing.T) {
		c := newTestClient(t, &fakeRepository{snap: snap, loadError: errors.New("private DB error")}, nil, Options{})
		requireError(t, c.guide(t, nil), 503, "unavailable")
		requireError(t, c.raw(t, http.MethodGet, "/readyz", "", "", ""), 503, "unavailable")
		if c.raw(t, http.MethodGet, "/healthz", "", "", "").Code != 204 || c.log.Len() != 0 {
			t.Fatal("liveness depends on the database or leaked a driver error")
		}
	})
	t.Run("withdrawal_read_unavailable", func(t *testing.T) {
		repo := &fakeRepository{snap: snap, readError: errors.New("private DB error")}
		c := newTestClient(t, repo, nil, Options{AllowDraft: true})
		prepareWages(t, c)
		confirmation := proposeWageYear(t, c)
		requireError(t, c.guide(t, nil, confirmation), 503, "unavailable")
		if len(repo.events) != 3 || c.log.Len() != 0 {
			t.Fatal("failed withdrawal read persisted a guide or logged driver input")
		}
	})
}

func TestHTTPTokenReset(t *testing.T) {
	c := newTestClient(t, &fakeRepository{snap: guidetest.Snapshot(t)}, nil, Options{})
	c.step(t, nil)
	token, cookie := *c.token, c.cookie
	original, err := base64.RawURLEncoding.DecodeString(token)
	if err != nil {
		t.Fatal(err)
	}
	block, err := aes.NewCipher(testKey)
	if err != nil {
		t.Fatal(err)
	}
	aead, err := cipher.NewGCM(block)
	if err != nil {
		t.Fatal(err)
	}
	nonceSize := aead.NonceSize()
	plain, err := aead.Open(nil, original[:nonceSize], original[nonceSize:], []byte("huquqim-state-v1"))
	if err != nil {
		t.Fatal(err)
	}
	mutate := func(index int) string {
		raw := slices.Clone(original)
		raw[index] ^= 1
		return base64.RawURLEncoding.EncodeToString(raw)
	}
	seal := func(modified []byte) string {
		nonce := make([]byte, nonceSize)
		return base64.RawURLEncoding.EncodeToString(aead.Seal(nonce, nonce, modified, []byte("huquqim-state-v1")))
	}
	invalidVersion := bytes.Replace(plain, []byte(`"v":1`), []byte(`"v":2`), 1)
	invalidShape := append([]byte(`{"extra":1,`), plain[1:]...)
	for _, tc := range []struct {
		name, token string
		delta       time.Duration
		useCookie   bool
	}{
		{"expired", token, 30 * time.Minute, true},
		{"nonce_tampered", mutate(0), 0, true},
		{"ciphertext_tampered", mutate(nonceSize), 0, true},
		{"tag_tampered", mutate(len(original) - 1), 0, true},
		{"other_session", token, 0, false},
		{"authenticated_schema_invalid", seal(invalidShape), 0, true},
		{"authenticated_invalid_json", seal([]byte("{")), 0, true},
		{"wrong_version", seal(invalidVersion), 0, true},
		{"oversize", strings.Repeat("A", state.MaxTokenBytes+1), 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c.now, c.token, c.cookie = sampleTime.Add(tc.delta), &tc.token, nil
			if tc.useCookie {
				c.cookie = cookie
			}
			w := c.guide(t, nil)
			requireError(t, w, 409, "state_reset_required")
			var body map[string]any
			if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
				t.Fatal(err)
			}
			delete(body, "request_id")
			if !reflect.DeepEqual(body, map[string]any{"error": map[string]any{"code": "state_reset_required"}}) || c.log.Len() != 0 {
				t.Fatal("request-specific detail escaped through a token error or log")
			}
		})
	}
}

func TestHTTPAPINeverReadsQueryText(t *testing.T) {
	for _, file := range []string{"server.go", "rate.go", "contracts.go"} {
		source, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		for _, forbidden := range []string{".URL.Query", ".RawQuery", ".FormValue", ".ParseForm", ".RequestURI"} {
			if bytes.Contains(source, []byte(forbidden)) {
				t.Fatalf("%s may read private input from the URL via %s", file, forbidden)
			}
		}
	}
}

func preparePurchase(t testing.TB, client *clientTest, message string) engine.Decision {
	t.Helper()
	first := client.step(t, &message)
	pending := client.step(t, nil, guidetest.Confirm(first.Facts)...)
	if pending.Question == nil || pending.Question.Field != "seller_type" {
		t.Fatal("expected a pending purchase question")
	}
	return pending
}

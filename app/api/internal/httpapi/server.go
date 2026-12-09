package httpapi

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"mime"
	"net"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/auth"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/generate"
	"github.com/sunnakh/huquqim-app/api/internal/release"
	"github.com/sunnakh/huquqim-app/api/internal/state"
	"github.com/sunnakh/huquqim-app/api/internal/store"
	"github.com/sunnakh/huquqim-app/api/internal/wire"
)

const maxBody = 64 * 1024

type Repository interface {
	LoadSnapshot(context.Context, string) (engine.Snapshot, error)
	LoadPassages(context.Context, string, []string) ([]engine.Passage, error)
	Withdrawn(context.Context, string, int, []string, []string, []string) (bool, error)
	InsertDecisionEvent(context.Context, store.Event) error
	Ready(context.Context) error
}

type Resolver interface {
	Resolve(context.Context, analyze.In) (engine.Proposals, string)
}

type Options struct {
	// Generator enables general answers; nil keeps the guided-only behaviour.
	Generator generate.Generator
	// GeneralOnly turns the guided journeys off: with a Generator, every case is answered from the wider corpus.
	GeneralOnly bool
	// Auth enables sign-in with Google, email or both; nil leaves the guide open, as in local runs.
	Auth                          *auth.Service
	Origin                        string
	CookieSecure, AllowDraft      bool
	SessionPerMinute, IPPerMinute int
	Now                           func() time.Time
	Logger                        *slog.Logger
}

type Server struct {
	repo     Repository
	resolver Resolver
	codec    *state.Codec
	schemas  Schemas
	options  Options
	limit    *limiter
	// authLimit budgets email sign-in by address and by IP; each try can cost an Argon2id run.
	authLimit *limiter
}

func New(repo Repository, resolver Resolver, codec *state.Codec, schemas Schemas, options Options) http.Handler {
	if options.Now == nil {
		options.Now = time.Now
	}
	if options.Logger == nil {
		options.Logger = slog.Default()
	}
	if options.SessionPerMinute < 1 {
		options.SessionPerMinute = 30
	}
	if options.IPPerMinute < 1 {
		options.IPPerMinute = 120
	}
	s := &Server{repo: repo, resolver: resolver, codec: codec, schemas: schemas, options: options,
		limit: newLimiter(options.SessionPerMinute, options.IPPerMinute), authLimit: newLimiter(5, 20)}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusNoContent) })
	mux.HandleFunc("GET /readyz", s.withRequest(s.ready))
	mux.HandleFunc("OPTIONS /v1/guide", s.withRequest(s.preflight))
	mux.HandleFunc("POST /v1/guide", s.withRequest(s.guide))
	mux.HandleFunc("GET /v1/me", s.withRequest(s.me))
	if options.Auth != nil {
		mux.HandleFunc("POST /v1/auth/logout", s.withRequest(s.signOut))
	}
	if options.Auth != nil && options.Auth.GoogleEnabled() {
		mux.HandleFunc("GET /v1/auth/google/start", s.withRequest(s.signInStart))
		mux.HandleFunc("GET /v1/auth/google/callback", s.withRequest(s.signInCallback))
	}
	if options.Auth != nil && options.Auth.EmailEnabled() {
		for path, handler := range map[string]route{"sign-up": s.emailSignUp, "verify": s.emailVerify, "sign-in": s.emailSignIn,
			"reset": s.emailReset, "reset/confirm": s.emailResetConfirm} {
			mux.HandleFunc("OPTIONS /v1/auth/email/"+path, s.withRequest(s.preflight))
			mux.HandleFunc("POST /v1/auth/email/"+path, s.withRequest(handler))
		}
	}
	return mux
}

type route func(http.ResponseWriter, *http.Request, string)

func (s *Server) withRequest(next route) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id := engine.ID(randomID(), "request")
		w.Header().Set("X-Request-Id", id)
		w.Header().Set("Cache-Control", "no-store")
		defer func() {
			if recover() != nil {
				s.options.Logger.Error("guide request interrupted", "code", "internal_error")
				fail(w, id, http.StatusServiceUnavailable, "unavailable")
			}
		}()
		next(w, r, id)
	}
}

func randomID() string {
	var raw [32]byte
	if _, err := rand.Read(raw[:]); err != nil {
		panic("cryptographic randomness unavailable")
	}
	return base64.RawURLEncoding.EncodeToString(raw[:])
}

func (s *Server) origin(w http.ResponseWriter, r *http.Request, id string) bool {
	w.Header().Add("Vary", "Origin")
	values := r.Header.Values("Origin")
	if len(values) != 1 || values[0] != s.options.Origin || s.options.Origin == "" {
		fail(w, id, http.StatusForbidden, "origin_rejected")
		return false
	}
	w.Header().Set("Access-Control-Allow-Origin", s.options.Origin)
	w.Header().Set("Access-Control-Allow-Credentials", "true")
	w.Header().Set("Access-Control-Expose-Headers", "Retry-After")
	return true
}

func (s *Server) preflight(w http.ResponseWriter, r *http.Request, id string) {
	if !s.origin(w, r, id) {
		return
	}
	w.Header().Set("Access-Control-Allow-Methods", "POST")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) ready(w http.ResponseWriter, r *http.Request, id string) {
	if s.repo.Ready(r.Context()) != nil {
		fail(w, id, http.StatusServiceUnavailable, "unavailable")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) guide(w http.ResponseWriter, r *http.Request, id string) {
	if !s.origin(w, r, id) {
		return
	}
	if s.options.Auth != nil && s.options.Auth.Required() {
		_, signedIn, err := s.options.Auth.User(r)
		if err != nil {
			fail(w, id, http.StatusServiceUnavailable, "unavailable")
			return
		}
		if !signedIn {
			fail(w, id, http.StatusUnauthorized, "sign_in_required")
			return
		}
	}
	mimeType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mimeType != "application/json" {
		fail(w, id, http.StatusUnsupportedMediaType, "unsupported_media_type")
		return
	}
	start := s.options.Now()
	session := s.session(w, r)
	ip, _, _ := net.SplitHostPort(r.RemoteAddr)
	if ip == "" {
		ip = r.RemoteAddr
	}
	if !s.limit.allow(session, ip, start) {
		fail(w, id, http.StatusTooManyRequests, "rate_limited")
		return
	}
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBody))
	if _, tooLarge := errors.AsType[*http.MaxBytesError](err); tooLarge {
		fail(w, id, http.StatusRequestEntityTooLarge, "body_too_large")
		return
	}
	var input engine.Request
	doc, decodeErr := release.DecodeJSON(raw)
	if err != nil || decodeErr != nil || wire.Match(s.schemas.Request, doc) != nil || json.Unmarshal(raw, &input) != nil ||
		(input.Message != nil && strings.TrimSpace(*input.Message) == "") {
		fail(w, id, http.StatusUnprocessableEntity, "invalid_request")
		return
	}
	var prior engine.Case
	if input.StateToken != nil {
		prior, err = s.codec.Open(*input.StateToken, session, start)
		if err != nil {
			fail(w, id, http.StatusConflict, "state_reset_required")
			return
		}
	}
	snapshot, err := s.repo.LoadSnapshot(r.Context(), "")
	if err != nil || snapshot.BundleID == "" {
		fail(w, id, http.StatusServiceUnavailable, "unavailable")
		return
	}
	general := s.options.Generator != nil
	generalOnly := general && s.options.GeneralOnly
	actions := input.Actions
	if generalOnly {
		// Without guided journeys there is no topic to choose and no fact to confirm.
		if slices.ContainsFunc(actions, func(a engine.Action) bool {
			return a.Type == "choose_journey" || a.Type == "confirm_fact" || a.Type == "correct_fact"
		}) {
			fail(w, id, http.StatusUnprocessableEntity, "invalid_request")
			return
		}
		// Every case is a general one from its first turn.
		if prior.General == nil || slices.ContainsFunc(actions, func(a engine.Action) bool { return a.Type == "start_new_case" }) {
			actions = append(slices.Clone(actions), engine.Action{Type: "choose_journey", Journey: "other"})
		}
	}
	prepared, err := engine.Prepare(snapshot, prior, actions, id)
	if err != nil || (!general && slices.ContainsFunc(actions, func(a engine.Action) bool { return a.Journey == "other" })) {
		fail(w, id, http.StatusUnprocessableEntity, "invalid_request")
		return
	}
	turn := engine.TurnInput{RequestID: id, Locale: input.AnswerLocale, GeneralEnabled: general}
	fallback := "none"
	if retrieval := retrievalText(prepared, input.Message); retrieval != "" {
		turn.Analysis, fallback = s.resolver.Resolve(r.Context(), analyze.In{RequestID: id, ReleaseID: snapshot.ReleaseID,
			Question: retrieval, Locale: input.AnswerLocale, Case: prepared.Case})
	}
	if engine.GeneralRoute(prepared, turn.Analysis, input.Message != nil, general) || (generalOnly && input.Message != nil) {
		s.answerGeneral(w, r, id, session, start, snapshot, prepared, turn, input.Message, fallback)
		return
	}
	decision, next := engine.DecidePrepared(snapshot, prepared, turn, start, s.options.AllowDraft)
	if len(decision.Claims) > 0 {
		// Check cited dependencies in the final database read before responding.
		spans, provisions, claims := dependencies(decision.Claims)
		hit, err := s.repo.Withdrawn(r.Context(), *decision.RuleID, *decision.RuleRevision, spans, provisions, claims)
		if err != nil {
			fail(w, id, http.StatusServiceUnavailable, "unavailable")
			return
		}
		if hit {
			if decision.State == engine.Guide {
				decision.Limit("withdrawn")
				next.Pending, next.Last = decision.Question, decision.Record()
			} else {
				decision.Draft = false
				decision.Claims, decision.NextAction = []engine.Claim{}, nil
			}
		}
	}
	reason := engine.Text(decision.Reason)
	if reason == "" {
		reason = decision.State
	}
	if err := s.repo.InsertDecisionEvent(r.Context(), store.Event{RequestID: id, BundleID: snapshot.BundleID,
		Journey: next.Journey, State: decision.State, RuleID: decision.RuleID, RuleRevision: decision.RuleRevision,
		ReasonCode: reason, LatencyMS: max(0, s.options.Now().Sub(start).Milliseconds()), Fallback: fallback,
		AnswerLevel: decision.AnswerLevel}); err != nil {
		s.options.Logger.Warn("decision event write failed", "code", "event_write_failed")
	}
	token, expiry, err := s.codec.Seal(next, session, s.options.Now())
	if err != nil {
		fail(w, id, http.StatusUnprocessableEntity, "invalid_request")
		return
	}
	decision.StateToken, decision.ExpiresAt = token, expiry.Format(time.RFC3339)
	writeJSON(w, http.StatusOK, decision)
}

func (s *Server) session(w http.ResponseWriter, r *http.Request) string {
	name := "huquqim_sid"
	if s.options.CookieSecure {
		name = "__Host-huquqim_sid"
	}
	if cookie, err := r.Cookie(name); err == nil {
		if raw, err := base64.RawURLEncoding.Strict().DecodeString(cookie.Value); err == nil && len(raw) == 32 {
			return cookie.Value
		}
	}
	session := randomID()
	http.SetCookie(w, &http.Cookie{Name: name, Value: session, HttpOnly: true, Secure: s.options.CookieSecure,
		SameSite: http.SameSiteStrictMode, Path: "/"})
	return session
}

func dependencies(claims []engine.Claim) ([]string, []string, []string) {
	var spans, provisions, ids []string
	for _, claim := range claims {
		ids = append(ids, claim.ID)
		for _, c := range claim.Citations {
			spans = append(spans, c.SpanID)
			provisions = append(provisions, c.ProvisionID)
		}
	}
	return spans, provisions, ids
}

type errorBody struct {
	RequestID string    `json:"request_id"`
	Error     errorCode `json:"error"`
}
type errorCode struct {
	Code string `json:"code"`
}

func fail(w http.ResponseWriter, id string, status int, code string) {
	if (status == http.StatusTooManyRequests || status == http.StatusServiceUnavailable) && w.Header().Get("Retry-After") == "" {
		w.Header().Set("Retry-After", "1")
	}
	writeJSON(w, status, errorBody{id, errorCode{code}})
}

func writeJSON(w http.ResponseWriter, status int, body any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(body)
}

var unknownAnswer = map[string]string{"uz_latn": "Bilmayman.", "uz_cyrl": "Билмайман.", "ru": "Не знаю."}

// retrievalText is what Analyze searches: the message, joined to the stored question while a general
// follow-up is open, or the stored question alone when the person answers "I don't know".
func retrievalText(p engine.Prepared, message *string) string {
	history := engine.GeneralHistory(p.Case)
	switch {
	case message != nil && len(history) > 0:
		return capText(history[0].Text+"\n"+*message, 4000)
	case message != nil:
		return *message
	case p.GeneralUnknown() && len(history) > 0:
		return history[0].Text
	}
	return ""
}

func capText(text string, limit int) string {
	if runes := []rune(text); len(runes) > limit {
		return string(runes[:limit])
	}
	return text
}

func (s *Server) answerGeneral(w http.ResponseWriter, r *http.Request, id, session string, start time.Time,
	snapshot engine.Snapshot, prepared engine.Prepared, turn engine.TurnInput, message *string, fallback string) {
	// General answers need retrieval; without Analyze there is nothing honest to say.
	if fallback != "none" {
		fail(w, id, http.StatusServiceUnavailable, "unavailable")
		return
	}
	question := unknownAnswer[turn.Locale]
	if message != nil {
		question = *message
	}
	var passages []engine.Passage
	if len(turn.Analysis.Candidates) > 0 {
		loaded, err := s.repo.LoadPassages(r.Context(), snapshot.BundleID, turn.Analysis.Candidates)
		if err != nil {
			fail(w, id, http.StatusServiceUnavailable, "unavailable")
			return
		}
		passages = generate.FitPassages(loaded)
	}
	out := engine.Generated{Abstain: true}
	if len(passages) > 0 {
		generated, err := s.options.Generator.Generate(r.Context(), generate.In{RequestID: id, ReleaseID: snapshot.ReleaseID,
			Question: question, Locale: turn.Locale, Domain: turn.Analysis.Domain,
			History: engine.GeneralHistory(prepared.Case), Passages: passages})
		if err != nil {
			fail(w, id, http.StatusServiceUnavailable, "unavailable")
			return
		}
		out = generated
	}
	decision, next := engine.DecideGeneral(snapshot, prepared, turn, question, passages, out)
	if len(decision.Claims) > 0 {
		// Check the cited provisions again after the model call, immediately before answering.
		spans, provisions, claims := dependencies(decision.Claims)
		hit, err := s.repo.Withdrawn(r.Context(), "", 0, spans, provisions, claims)
		if err != nil {
			fail(w, id, http.StatusServiceUnavailable, "unavailable")
			return
		}
		if hit {
			decision.Limit("withdrawn")
			next.Pending, next.Last, next.General = nil, decision.Record(), &engine.GeneralState{}
		}
	}
	reason := engine.Text(decision.Reason)
	if reason == "" {
		reason = decision.State
	}
	if err := s.repo.InsertDecisionEvent(r.Context(), store.Event{RequestID: id, BundleID: snapshot.BundleID,
		State: decision.State, ReasonCode: reason, LatencyMS: max(0, s.options.Now().Sub(start).Milliseconds()),
		Fallback: fallback, AnswerLevel: decision.AnswerLevel}); err != nil {
		s.options.Logger.Warn("decision event write failed", "code", "event_write_failed")
	}
	token, expiry, err := s.codec.Seal(next, session, s.options.Now())
	if err != nil {
		fail(w, id, http.StatusUnprocessableEntity, "invalid_request")
		return
	}
	decision.StateToken, decision.ExpiresAt = token, expiry.Format(time.RFC3339)
	writeJSON(w, http.StatusOK, decision)
}

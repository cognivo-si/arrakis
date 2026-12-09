package engine_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"slices"
	"syscall"
	"testing"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/analyzestub"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
)

func TestMain(m *testing.M) {
	var logs bytes.Buffer
	slog.SetDefault(slog.New(slog.NewJSONHandler(&logs, nil)))
	status := m.Run()
	if logs.Len() != 0 {
		_, _ = fmt.Fprintln(os.Stderr, "engine or Analyze path emitted logs for a private turn")
		status = 1
	}
	os.Exit(status)
}

func TestJourneyUnknownAnswers(t *testing.T) {
	snapshot := guidetest.Snapshot(t)
	step := func(t *testing.T, current engine.Case, actions ...engine.Action) (engine.Decision, engine.Case) {
		t.Helper()
		turn := engine.TurnInput{RequestID: engine.ID(t.Name(), fmt.Sprint(current.Revision)), Locale: "uz_latn", Actions: actions}
		d, next, err := engine.Decide(snapshot, current, turn, time.Time{}, true)
		if err != nil {
			t.Fatal(err)
		}
		return d, next
	}
	unknown := func(d engine.Decision) engine.Action {
		return engine.Action{Type: "answer_pending", QuestionID: d.Question.ID, Value: json.RawMessage(`"unknown"`)}
	}
	first, initial := step(t, engine.Case{})
	expect(t, first, "clarify", "journey", "", false)
	second, oneUnknown := step(t, initial, unknown(first))
	expect(t, second, "clarify", "journey", "", false)
	if second.Question.ID != first.Question.ID {
		t.Fatal("the first unknown should preserve the pending question")
	}
	limited, exhausted := step(t, oneUnknown, unknown(second))
	expect(t, limited, "limited", "", "repeated_unknown", false)
	if len(limited.Claims) != 0 || len(limited.Facts) != 0 {
		t.Fatal("journey uncertainty should not produce facts or claims")
	}
	t.Run("choose_journey_resets_limit", func(t *testing.T) {
		d, selected := step(t, oneUnknown, engine.Action{Type: "choose_journey", Journey: "purchase"})
		expect(t, d, "clarify", "defect_reported", "", false)
		if selected.JourneyUnknownCount != 0 {
			t.Fatal("selecting a journey should clear its unknown count")
		}
	})
	t.Run("new_case_resets_limit", func(t *testing.T) {
		d, fresh := step(t, exhausted, engine.Action{Type: "start_new_case"})
		expect(t, d, "clarify", "journey", "", false)
		if fresh.JourneyUnknownCount != 0 {
			t.Fatal("starting a case should clear the journey unknown count")
		}
		d, _ = step(t, fresh, unknown(d))
		expect(t, d, "clarify", "journey", "", false)
	})
}

func TestDemoDecisions(t *testing.T) {
	snapshot := guidetest.Snapshot(t)
	stub := guidetest.InMemory(guidetest.Stub(t, analyzestub.Options{}))
	slow := guidetest.InMemory(guidetest.Stub(t, analyzestub.Options{Delay: time.Second}))
	refused := guidetest.Transport(func(*http.Request) (*http.Response, error) { return nil, syscall.ECONNREFUSED })
	for _, demo := range guidetest.Demos {
		for _, mode := range []struct {
			name, fallback string
			transport      http.RoundTripper
		}{
			{"stub", "none", stub}, {"off", "analyze_off", nil},
			{"timeout", "analyze_timeout", slow}, {"refused", "analyze_error", refused},
		} {
			t.Run(demo.Locale+"/"+mode.name, func(t *testing.T) {
				t.Parallel()
				chain := analyze.Chain{}
				if mode.transport != nil {
					chain.Remote = guidetest.Remote(t, mode.transport)
				}
				t.Run("wages", func(t *testing.T) {
					testFlow(t, snapshot, chain, demo.Locale, mode.fallback,
						flow{demo.Wages, demo.Year, demo.Paid, "payment_month", "payment_status", "payment_year", `"full"`, "predicates_false"})
				})
				t.Run("purchase", func(t *testing.T) {
					testFlow(t, snapshot, chain, demo.Locale, mode.fallback,
						flow{demo.Purchase, demo.Seller, demo.Private, "defect_reported", "days_after_purchase", "seller_type", `"private"`, "predicates_false"})
				})
			})
		}
	}
}

type flow struct {
	initial, reply, correction string
	first, second, pending     string
	replacement, reason        string
}

func testFlow(t *testing.T, snap engine.Snapshot, chain analyze.Chain, locale, fallback string, f flow) {
	t.Helper()
	var c engine.Case
	counter := 0
	turn := func(message string, actions ...engine.Action) engine.Decision {
		t.Helper()
		counter++
		id := engine.ID(locale, fmt.Sprint(counter))
		input := engine.TurnInput{RequestID: id, Locale: locale, Actions: actions}
		if message != "" {
			prepared, err := engine.Prepare(snap, c, actions, id)
			if err != nil {
				t.Fatal(err)
			}
			analysis, got := chain.Resolve(t.Context(), analyze.In{RequestID: id, ReleaseID: snap.ReleaseID, Question: message,
				Locale: locale, Case: prepared.Case})
			if got != fallback {
				t.Fatalf("mode recorded %q, want %q", got, fallback)
			}
			input.Analysis = analysis
		}
		d, next, err := engine.Decide(snap, c, input, time.Time{}, true)
		if err != nil {
			t.Fatal(err)
		}
		c = next
		return d
	}
	first := turn(f.initial)
	expect(t, first, "clarify", f.first, "", false)
	expectFacts(t, first, "proposed", f.first, f.second)
	pending := turn("", guidetest.Confirm(first.Facts)...)
	expect(t, pending, "clarify", f.pending, "", false)
	expectFacts(t, pending, "confirmed", f.first, f.second)
	reply := turn(f.reply)
	expect(t, reply, "clarify", f.pending, "", false)
	expectFacts(t, reply, "proposed", f.pending)
	replyValue := `"business"`
	if f.pending == "payment_year" {
		replyValue = `2026`
	}
	if reply.Question.ID != pending.Question.ID || string(reply.Question.ProposedValue) != replyValue || len(reply.Claims) != 0 {
		t.Fatal("typed reply must keep the question open with its proposed value and no claims")
	}
	guide := turn("", engine.Action{Type: "confirm_fact", FactRef: guidetest.Fact(t, reply, f.pending).Ref})
	expect(t, guide, "guide", "", "", false)
	expectFacts(t, guide, "confirmed", f.first, f.second, f.pending)
	if !guide.Draft || len(guide.Claims) != 1 || len(guide.Claims[0].Citations) == 0 {
		t.Fatal("missing draft claim and evidence")
	}
	if f.pending == "payment_year" && guide.Claims[0].Citations[0].SpanID != guidetest.WageSpan {
		t.Fatal("wages guide did not cite the Art. 253 fixture span")
	}

	proposed := turn(f.correction)
	field := f.second
	if f.pending == "seller_type" {
		field = f.pending
	}
	expect(t, proposed, "clarify", field, "", false)
	expectFacts(t, proposed, "proposed", field)
	if string(proposed.Question.ProposedValue) != f.replacement || len(proposed.Claims) != 0 || proposed.NextAction != nil {
		t.Fatal("pending correction must present the proposed value and withhold the guide")
	}
	corrected := turn("", engine.Action{Type: "confirm_fact", FactRef: guidetest.Fact(t, proposed, field).Ref})
	expect(t, corrected, "limited", "", f.reason, true)
	expectFacts(t, corrected, "corrected", field)
	if engine.Text(corrected.SupersededID) != guide.ID {
		t.Fatal("correction did not supersede the preceding guide")
	}
}

func expect(t *testing.T, d engine.Decision, wantState, field, reason string, superseded bool) {
	t.Helper()
	gotField := ""
	if d.Question != nil {
		gotField = d.Question.Field
	}
	if d.State != wantState || gotField != field || engine.Text(d.Reason) != reason || (d.SupersededID != nil) != superseded {
		t.Fatalf("decision state/question/reason/superseded = %s/%s/%s/%t, want %s/%s/%s/%t",
			d.State, gotField, engine.Text(d.Reason), d.SupersededID != nil, wantState, field, reason, superseded)
	}
}

func expectFacts(t *testing.T, d engine.Decision, status string, fields ...string) {
	t.Helper()
	for _, field := range fields {
		if actual := guidetest.Fact(t, d, field).Status; actual != status {
			t.Fatalf("fact %s has status %s, want %s", field, actual, status)
		}
	}
}

func TestDecisionGates(t *testing.T) {
	demo := guidetest.Demos[0]
	newWage := func(t *testing.T, snap engine.Snapshot) (engine.Case, func(engine.Case, string, bool, ...engine.Action) (engine.Decision, engine.Case)) {
		t.Helper()
		count := 0
		step := func(c engine.Case, text string, allowDraft bool, actions ...engine.Action) (engine.Decision, engine.Case) {
			t.Helper()
			count++
			id := engine.ID(t.Name(), fmt.Sprint(count))
			p, err := engine.Prepare(snap, c, actions, id)
			if err != nil {
				t.Fatal(err)
			}
			props, _ := (analyze.KeywordAnalyzer{}).Analyze(t.Context(), analyze.In{Question: text, Case: p.Case})
			return engine.DecidePrepared(snap, p, engine.TurnInput{RequestID: id, Locale: demo.Locale, Analysis: props}, time.Time{}, allowDraft)
		}
		d, c := step(engine.Case{}, demo.Wages, true)
		_, c = step(c, "", true, guidetest.Confirm(d.Facts)...)
		return c, step
	}
	t.Run("risk_preempts_guide_and_can_be_corrected", func(t *testing.T) {
		snap := guidetest.Snapshot(t)
		snap.Channels = nil
		c, step := newWage(t, snap)
		d, c := step(c, "Meni ishdan bo‘shatishdi.", true,
			engine.Action{Type: "answer_pending", QuestionID: c.Pending.ID, Value: json.RawMessage(`2026`)})
		expect(t, d, "clarify", "dismissal_reported", "", false)
		expectFacts(t, d, "proposed", "dismissal_reported")
		d, c = step(c, "", true, engine.Action{Type: "confirm_fact", FactRef: guidetest.Fact(t, d, "dismissal_reported").Ref})
		expect(t, d, "professional_help", "", "risk_dismissal", false)
		expectFacts(t, d, "confirmed", "dismissal_reported")
		if len(d.Claims) != 1 || len(d.Channels) != 0 {
			t.Fatal("risk result should include the verified rendering and accept zero channels")
		}
		d, c = step(c, "Meni ishdan bo‘shatishdi.", true,
			engine.Action{Type: "correct_fact", FactRef: guidetest.Fact(t, d, "dismissal_reported").Ref, Value: json.RawMessage(`"no"`)})
		expect(t, d, "guide", "", "", false)
		expectFacts(t, d, "corrected", "dismissal_reported")
		d, _ = step(c, "Bugun meni ishdan bo‘shatib yuborishdi.", true)
		expect(t, d, "clarify", "dismissal_reported", "", false)
		expectFacts(t, d, "proposed", "dismissal_reported")
	})
	t.Run("withdrawn_risk_status_resumes_normal_rule", func(t *testing.T) {
		snap := guidetest.Snapshot(t)
		for i := range snap.Rules {
			if snap.Rules[i].ID == "RISK-DISMISSAL" {
				snap.Rules[i].Status = "withdrawn"
			}
		}
		c, step := newWage(t, snap)
		d, _ := step(c, "Meni ishdan bo‘shatishdi.", true,
			engine.Action{Type: "answer_pending", QuestionID: c.Pending.ID, Value: json.RawMessage(`2026`)})
		expect(t, d, "guide", "", "", false)
	})
	t.Run("draft_disabled", func(t *testing.T) {
		snap := guidetest.Snapshot(t)
		c, step := newWage(t, snap)
		d, _ := step(c, demo.Year, false)
		expect(t, d, "limited", "", "draft_disabled", false)
	})
	t.Run("repeated_unknown", func(t *testing.T) {
		snap := guidetest.Snapshot(t)
		c, step := newWage(t, snap)
		d, c := step(c, "Bilmayman.", true)
		expect(t, d, "clarify", "payment_year", "", false)
		expectFacts(t, d, "unknown", "payment_year")
		d, _ = step(c, "", true, engine.Action{Type: "answer_pending", QuestionID: d.Question.ID, Value: json.RawMessage(`"unknown"`)})
		expect(t, d, "limited", "", "repeated_unknown", false)
	})
	for _, tc := range []struct {
		name, reason string
		edit         func(*engine.Rule)
	}{
		{"empty_evidence", "evidence_missing", func(r *engine.Rule) { r.Evidence = nil }},
		{"unverified_time", "temporal_unverified", func(r *engine.Rule) { r.Evidence[0].ValidityProvenance = "unknown" }},
		{"quote_does_not_match", "citation_failed", func(r *engine.Rule) { r.Evidence[0].Quote = "A citation not in this provision" }},
		{"missing_locale", "locale_unsupported", func(r *engine.Rule) { r.Renderings = nil }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			snap := guidetest.Snapshot(t)
			index := slices.IndexFunc(snap.Rules, func(r engine.Rule) bool { return r.ID == "W1" })
			tc.edit(&snap.Rules[index])
			c, step := newWage(t, snap)
			d, _ := step(c, "", true, engine.Action{Type: "answer_pending", QuestionID: c.Pending.ID, Value: json.RawMessage(`2026`)})
			expect(t, d, "limited", "", tc.reason, false)
			if len(d.Claims) != 0 {
				t.Fatal("limited state carried claims")
			}
		})
	}
	t.Run("new_active_bundle_reconfirms_facts", func(t *testing.T) {
		snap := guidetest.Snapshot(t)
		c, step := newWage(t, snap)
		_, c = step(c, demo.Year, true)
		snap.BundleID = "replacement"
		d, _, err := engine.Decide(snap, c, engine.TurnInput{RequestID: engine.ID("new", "request"), Locale: demo.Locale}, time.Time{}, true)
		if err != nil {
			t.Fatal(err)
		}
		expect(t, d, "clarify", "payment_month", "", false)
		expectFacts(t, d, "proposed", "payment_month", "payment_year", "payment_status")
	})
}

func TestAnalyzeCandidatesAreDiscarded(t *testing.T) {
	raw := `{"request_id":"%s","release_id":"demo-draft-r1","retrieval_revision":"r1","journey":"other","domain":"other","mentions":[],"candidates":[{"provision_version_id":"fabricated","score":999}]}`
	id := engine.ID("candidate", "request")
	transport := guidetest.InMemory(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { _, _ = fmt.Fprintf(w, raw, id) }))
	chain := analyze.Chain{Remote: guidetest.Remote(t, transport)}
	p, fallback := chain.Resolve(context.Background(), analyze.In{RequestID: id, ReleaseID: "demo-draft-r1", Question: "Hello.", Locale: "ru"})
	if fallback != "none" || len(p.Facts) > 0 || p.Journey != "" {
		t.Fatal("valid candidate-only payload created decision input")
	}
	d, _, err := engine.Decide(guidetest.Snapshot(t), engine.Case{}, engine.TurnInput{RequestID: id, Locale: "ru", Analysis: p}, time.Time{}, true)
	if err != nil {
		t.Fatal(err)
	}
	expect(t, d, "clarify", "journey", "", false)
}

// The web console never shows the topic chooser: after a new case the person describes the problem
// in their own words, and the text alone must move the case past the journey question.
func TestTypedMessageAfterNewCase(t *testing.T) {
	snapshot := guidetest.Snapshot(t)
	demo := guidetest.Demos[0]
	cleared, c, err := engine.Decide(snapshot, engine.Case{}, engine.TurnInput{RequestID: engine.ID(t.Name(), "1"), Locale: demo.Locale,
		Actions: []engine.Action{{Type: "start_new_case"}}}, time.Time{}, true)
	if err != nil {
		t.Fatal(err)
	}
	expect(t, cleared, "clarify", "journey", "", false)
	id := engine.ID(t.Name(), "2")
	prepared, err := engine.Prepare(snapshot, c, nil, id)
	if err != nil {
		t.Fatal(err)
	}
	analysis, _ := analyze.Chain{}.Resolve(t.Context(), analyze.In{RequestID: id, ReleaseID: snapshot.ReleaseID, Question: demo.Wages,
		Locale: demo.Locale, Case: prepared.Case})
	typed, _, err := engine.Decide(snapshot, c, engine.TurnInput{RequestID: id, Locale: demo.Locale, Analysis: analysis}, time.Time{}, true)
	if err != nil {
		t.Fatal(err)
	}
	if typed.State == "clarify" && typed.Question.Field == "journey" {
		t.Fatal("a typed wages message after a new case must not fall back to the topic chooser")
	}
}

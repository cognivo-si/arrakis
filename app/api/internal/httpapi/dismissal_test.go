package httpapi

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
)

func TestDismissalConfirmation(t *testing.T) {
	snap := guidetest.Snapshot(t)
	for i, cue := range []struct{ message, unknown string }{
		{"Meni ishdan bo‘shatishdi.", "Bilmayman."},
		{"Мени ишдан бўшатишди.", "Билмайман."},
		{"Меня уволили.", "Не знаю."},
	} {
		demo := guidetest.Demos[i]
		t.Run(demo.Locale, func(t *testing.T) {
			newClient := func(t *testing.T, allowDraft bool) *clientTest {
				t.Helper()
				client := newTestClient(t, &fakeRepository{snap: snap}, nil, Options{AllowDraft: allowDraft})
				client.locale = demo.Locale
				return client
			}
			t.Run("confirm_fact_includes_draft_guidance", func(t *testing.T) {
				client := newClient(t, true)
				pending := client.step(t, &cue.message)
				fact := requireDismissalQuestion(t, pending)
				d := client.step(t, nil, engine.Action{Type: "confirm_fact", FactRef: fact.Ref})
				requireProfessionalHelp(t, d)
				if !d.Draft || len(d.Claims) != 1 || d.Claims[0].ID != "RISK-DISMISSAL-notice" ||
					!strings.HasPrefix(d.Claims[0].Text, "DRAFT") || len(d.Claims[0].Citations) != 1 || d.NextAction == nil {
					t.Fatal("confirmed risk with drafts on should include the fixture notice and citation")
				}
			})
			t.Run("answer_yes_with_drafts_off", func(t *testing.T) {
				withChannel := snap
				withChannel.Channels = []engine.ChannelRecord{
					{ID: "counsel", Kind: "website", Destination: "https://example.test", Labels: map[string]string{demo.Locale: "Referral"}},
				}
				client := newTestClient(t, &fakeRepository{snap: withChannel}, nil, Options{})
				client.locale = demo.Locale
				pending := client.step(t, &cue.message)
				requireDismissalQuestion(t, pending)
				d := client.step(t, nil, answer(pending, `"yes"`))
				requireProfessionalHelp(t, d)
				if d.Draft || len(d.Claims) != 0 || d.NextAction != nil || len(d.Channels) != 1 || d.Channels[0].ID != "counsel" {
					t.Fatal("drafts off should retain referrals without draft claims or next action")
				}
			})
			t.Run("wages_denial_resumes_guide_and_new_cue_reopens", func(t *testing.T) {
				client := newClient(t, true)
				year := prepareWagesIn(t, client, demo.Wages)
				risk := client.step(t, &cue.message, answer(year, `2026`))
				requireDismissalQuestion(t, risk)
				// The explicit answer takes precedence over a duplicate cue in the same message.
				requireWageGuide(t, client.step(t, &cue.message, answer(risk, `"no"`)))
				reopened := client.step(t, &cue.message)
				requireDismissalQuestion(t, reopened)
				if reopened.Question.ID == risk.Question.ID {
					t.Fatal("the new cue should reopen the question with a fresh ID")
				}
			})
			t.Run("two_unknowns_escalate", func(t *testing.T) {
				client := newClient(t, true)
				pending := client.step(t, &cue.message)
				requireDismissalQuestion(t, pending)
				first := client.step(t, &cue.unknown)
				if first.State != engine.Clarify || first.Question == nil || first.Question.ID != pending.Question.ID ||
					first.Question.Field != "dismissal_reported" || len(first.Claims) != 0 ||
					guidetest.Fact(t, first, "dismissal_reported").Status != "unknown" {
					t.Fatal("the first unknown should keep the dismissal question open")
				}
				d := client.step(t, nil, answer(first, `"unknown"`))
				requireProfessionalHelp(t, d)
				if guidetest.Fact(t, d, "dismissal_reported").Status != "unknown" {
					t.Fatal("escalation should preserve the unknown fact")
				}
			})
			t.Run("purchase_cue_uses_separate_scope", func(t *testing.T) {
				client := newClient(t, true)
				pending := preparePurchase(t, client, demo.Purchase)
				risk := client.step(t, &cue.message, answer(pending, `"business"`))
				fact := requireDismissalQuestion(t, risk)
				if seller := guidetest.Fact(t, risk, "seller_type"); seller.ScopeID == fact.ScopeID {
					t.Fatal("the dismissal question should use the employment scope")
				}
				requirePurchaseGuide(t, client.step(t, nil, answer(risk, `"no"`)))
			})
			t.Run("changing_journey_keeps_dismissal_open", func(t *testing.T) {
				client := newClient(t, true)
				risk := client.step(t, &cue.message)
				requireDismissalQuestion(t, risk)
				changed := client.step(t, &demo.Purchase, engine.Action{Type: "choose_journey", Journey: "purchase"})
				requireDismissalQuestion(t, changed)
				if changed.Question.ID != risk.Question.ID {
					t.Fatal("changing the journey should keep the open dismissal question")
				}
				d := client.step(t, nil, answer(changed, `"no"`))
				if d.State != engine.Clarify || d.Question == nil || d.Question.Field != "defect_reported" {
					t.Fatal("denying the cue should resume the new purchase journey")
				}
			})
		})
	}
}

func answer(d engine.Decision, value string) engine.Action {
	return engine.Action{Type: "answer_pending", QuestionID: d.Question.ID, Value: json.RawMessage(value)}
}

func requireDismissalQuestion(t testing.TB, d engine.Decision) engine.Fact {
	t.Helper()
	q := d.Question
	if d.State != engine.Clarify || q == nil || q.Field != "dismissal_reported" ||
		string(q.ProposedValue) != `"yes"` || !q.AllowUnknown || len(d.Claims) != 0 || d.NextAction != nil {
		t.Fatalf("expected a single dismissal question without guidance, got %s", d.State)
	}
	fact := guidetest.Fact(t, d, "dismissal_reported")
	if fact.Status != "proposed" || q.ScopeID == nil || *q.ScopeID != fact.ScopeID {
		t.Fatal("dismissal question did not reference its proposed fact scope")
	}
	return fact
}

func requireProfessionalHelp(t testing.TB, d engine.Decision) {
	t.Helper()
	if d.State != engine.ProfessionalHelp || d.Question != nil || engine.Text(d.Reason) != "risk_dismissal" {
		t.Fatalf("expected professional_help/risk_dismissal, got %s/%s", d.State, engine.Text(d.Reason))
	}
}

func requirePurchaseGuide(t testing.TB, d engine.Decision) {
	t.Helper()
	if d.State != engine.Guide || d.Question != nil || len(d.Claims) != 1 || d.Claims[0].ID != "P1-notice" {
		t.Fatalf("expected the purchase guide, got %s/%s", d.State, engine.Text(d.Reason))
	}
}

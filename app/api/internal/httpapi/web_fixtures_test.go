package httpapi

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
)

var updateWebFixtures = flag.Bool("update", false, "regenerate Go guide responses used by the web tests")

func TestWebGuideFixtures(t *testing.T) {
	snapshot := guidetest.Snapshot(t)
	for _, demo := range guidetest.Demos {
		for _, flow := range []struct {
			name, first, reply, correction, firstField, secondField, field, correctedField, claimID string
		}{
			{"wages", demo.Wages, demo.Year, demo.Paid, "payment_month", "payment_status", "payment_year", "payment_status", "W1-notice"},
			{"purchase", demo.Purchase, demo.Seller, demo.Private, "defect_reported", "days_after_purchase", "seller_type", "seller_type", "P1-notice"},
		} {
			name := flow.name + "_" + demo.Locale
			t.Run(name, func(t *testing.T) {
				c := newTestClient(t, &fakeRepository{snap: snapshot}, nil, Options{AllowDraft: true})
				c.locale = demo.Locale
				first := c.step(t, &flow.first)
				oneFact := c.step(t, nil, confirmWebFact(t, first, flow.firstField))
				confirmed := c.step(t, nil, confirmWebFact(t, oneFact, flow.secondField))
				reply := c.step(t, &flow.reply)
				guide := c.step(t, nil, confirmWebFact(t, reply, flow.field))
				correction := c.step(t, &flow.correction)
				limited := c.step(t, nil, confirmWebFact(t, correction, flow.correctedField))
				if first.State != engine.Clarify || confirmed.State != engine.Clarify || reply.State != engine.Clarify ||
					guide.State != engine.Guide || len(guide.Claims) != 1 || guide.Claims[0].ID != flow.claimID ||
					correction.State != engine.Clarify || limited.State != engine.Limited || engine.Text(limited.SupersededID) != guide.ID {
					t.Fatal("fixture journey no longer exercises its expected decisions")
				}
				writeGuideTurns(t, name, first, oneFact, confirmed, reply, guide, correction, limited)
			})
		}
	}
	for _, tc := range []struct {
		name  string
		draft bool
	}{{"professional_help_draft", true}, {"professional_help_referral", false}} {
		t.Run(tc.name, func(t *testing.T) {
			snap := snapshot
			snap.Channels = []engine.ChannelRecord{
				{ID: "demo-referral", Kind: "website", Destination: "https://example.invalid/referral",
					Labels: map[string]string{"uz_latn": "Namuna maslahat markazi"}},
			}
			c := newTestClient(t, &fakeRepository{snap: snap}, nil, Options{AllowDraft: tc.draft})
			cue := "Meni ishdan bo‘shatishdi."
			pending := c.step(t, &cue)
			requireDismissalQuestion(t, pending)
			help := c.step(t, nil, answer(pending, `"yes"`))
			requireProfessionalHelp(t, help)
			if help.Draft != tc.draft || (len(help.Claims) > 0) != tc.draft || len(help.Channels) != 1 {
				t.Fatal("fixture escalation no longer exercises the expected draft setting")
			}
			writeGuideTurns(t, tc.name, pending, help)
		})
	}
	t.Run("limited", func(t *testing.T) {
		c := newTestClient(t, &fakeRepository{snap: snapshot}, nil, Options{})
		d := c.step(t, nil, engine.Action{Type: "choose_journey", Journey: "wages"})
		if d.State != engine.Limited || engine.Text(d.Reason) != "draft_disabled" {
			t.Fatal("fixture must exercise the draft-disabled limitation")
		}
		writeGuideTurns(t, "limited", d)
	})
	t.Run("unknown", func(t *testing.T) {
		c := newTestClient(t, &fakeRepository{snap: snapshot}, nil, Options{AllowDraft: true})
		question := prepareWagesIn(t, c, guidetest.Demos[0].Wages)
		first := c.step(t, nil, answer(question, `"unknown"`))
		d := c.step(t, nil, answer(first, `"unknown"`))
		if d.State != engine.Limited || engine.Text(d.Reason) != "repeated_unknown" {
			t.Fatal("fixture must exercise repeated unknown answers")
		}
		writeGuideTurns(t, "unknown", question, first, d)
	})
	t.Run("purchase_days", func(t *testing.T) {
		c := newTestClient(t, &fakeRepository{snap: snapshot}, nil, Options{AllowDraft: true})
		message := "Telefon oldim. Ishlamay qoldi."
		first := c.step(t, &message)
		days := c.step(t, nil, confirmWebFact(t, first, "defect_reported"))
		if days.Question == nil || days.Question.Field != "days_after_purchase" || string(days.Question.ProposedValue) != "null" {
			t.Fatal("fixture must ask how many days passed without an existing proposal")
		}
		seller := c.step(t, nil, answer(days, "2"))
		if seller.Question == nil || seller.Question.Field != "seller_type" {
			t.Fatal("fixture must continue to the seller question")
		}
		writeGuideTurns(t, "purchase_days", days, seller)
	})
	for _, tc := range []struct {
		name      string
		exhausted bool
	}{{"chooser", false}, {"journey_unknown", true}} {
		t.Run(tc.name, func(t *testing.T) {
			c := newTestClient(t, &fakeRepository{snap: snapshot}, nil, Options{AllowDraft: true})
			question := c.step(t, nil)
			if question.Question == nil || question.Question.Field != "journey" {
				t.Fatal("expected a journey question")
			}
			unknown := c.step(t, nil, answer(question, `"unknown"`))
			if unknown.Question == nil || unknown.Question.ID != question.Question.ID {
				t.Fatal("the first unknown should keep the same chooser available")
			}
			turns := []engine.Decision{question, unknown}
			if tc.exhausted {
				limited := c.step(t, nil, answer(unknown, `"unknown"`))
				if limited.State != engine.Limited || engine.Text(limited.Reason) != "repeated_unknown" {
					t.Fatal("the second journey unknown should limit guidance")
				}
				turns = append(turns, limited)
			}
			writeGuideTurns(t, tc.name, turns...)
		})
	}
	t.Run("general", func(t *testing.T) {
		question := "Uy egasi meni oldindan aytmasdan chiqarib yubormoqchi."
		follow := "Ijara shartnomasi yozma tuzilganmi?"
		claim := cited("Uy egasi shartnomani bekor qilishdan oldin yozma ogohlantirishi kerak.", housingQuote)
		gen := &fakeGenerator{replies: []engine.Generated{{Claims: []engine.GeneratedClaim{claim}}}}
		c, _ := generalClient(t, gen, otherTopic("none"))
		answered := c.step(t, &question)
		if answered.State != engine.Guide || answered.AnswerLevel != engine.LevelGeneral {
			t.Fatal("fixture must exercise a verified general answer")
		}
		writeGuideTurns(t, "general_guide", answered)

		gen = &fakeGenerator{replies: []engine.Generated{{FollowUp: &follow, Claims: []engine.GeneratedClaim{claim}}, {Claims: []engine.GeneratedClaim{claim}}}}
		c, _ = generalClient(t, gen, otherTopic("none"))
		asked := c.step(t, &question)
		reply := "Ha, yozma."
		after := c.step(t, &reply)
		if asked.State != engine.Clarify || asked.Question.Field != engine.GeneralFollowUpField || after.State != engine.Guide {
			t.Fatal("fixture must exercise one follow-up")
		}
		writeGuideTurns(t, "general_follow_up", asked, after)

		for name, reply := range map[string]engine.Generated{
			"general_abstain": {Abstain: true},
			"general_risk":    {RiskFlags: []string{"court"}, Claims: []engine.GeneratedClaim{claim}},
		} {
			c, _ = generalClient(t, &fakeGenerator{replies: []engine.Generated{reply}}, otherTopic("none"))
			help := c.step(t, &question)
			// A risk keeps the verified claim beside the referral; an abstention has none.
			wantClaims := 0
			if name == "general_risk" {
				wantClaims = 1
			}
			if help.State != engine.ProfessionalHelp || len(help.Claims) != wantClaims {
				t.Fatal("fixture must exercise general escalation")
			}
			writeGuideTurns(t, name, help)
		}

		c, _ = generalClient(t, &fakeGenerator{replies: []engine.Generated{{}}}, analyze.Chain{})
		chooser := c.step(t, &question)
		other := c.step(t, nil, engine.Action{Type: "choose_journey", Journey: "other"})
		if other.Question == nil || other.Question.Field != engine.GeneralQuestionField {
			t.Fatal("fixture must exercise choosing another topic")
		}
		writeGuideTurns(t, "general_chooser", chooser, other)
	})
	t.Run("state_reset", func(t *testing.T) {
		c := newTestClient(t, &fakeRepository{snap: snapshot}, nil, Options{})
		invalidToken := "expired-fixture-token"
		c.token = &invalidToken
		w := c.guide(t, nil)
		requireError(t, w, 409, "state_reset_required")
		var body errorBody
		if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
			t.Fatal(err)
		}
		body.RequestID = engine.ID("state_reset", "request")
		assertWebFixture(t, "state_reset", []errorBody{body})
	})
}

func confirmWebFact(t *testing.T, d engine.Decision, field string) engine.Action {
	t.Helper()
	fact := guidetest.Fact(t, d, field)
	if fact.Status != "proposed" {
		t.Fatalf("expected a proposal for %s, got %s", field, fact.Status)
	}
	return engine.Action{Type: "confirm_fact", FactRef: fact.Ref}
}

func writeGuideTurns(t *testing.T, name string, turns ...engine.Decision) {
	t.Helper()
	// Preserve cross-turn identifiers while replacing request entropy and encrypted tokens.
	ids := make(map[string]string)
	stable := func(id string) string {
		if ids[id] == "" {
			ids[id] = engine.ID(name, fmt.Sprint(len(ids)+1))
		}
		return ids[id]
	}
	for i := range turns {
		d := &turns[i]
		d.RequestID, d.ID = stable(d.RequestID), stable(d.ID)
		if d.SupersededID != nil {
			id := stable(*d.SupersededID)
			d.SupersededID = &id
		}
		if d.Question != nil {
			d.Question.ID = stable(d.Question.ID)
			if d.Question.ScopeID != nil {
				scope := stable(*d.Question.ScopeID)
				d.Question.ScopeID = &scope
			}
		}
		for j := range d.Claims {
			if d.Claims[j].ReviewStatus == "general" { // general claim IDs derive from the request ID
				d.Claims[j].ID = stable(d.Claims[j].ID)
			}
		}
		for j := range d.Facts {
			f := &d.Facts[j]
			f.Ref, f.ScopeID = stable(f.Ref), stable(f.ScopeID)
		}
		d.StateToken = fmt.Sprintf("fixture-state-%s-%d", name, i+1)
	}
	assertWebFixture(t, name, turns)
}

func assertWebFixture(t *testing.T, name string, turns any) {
	t.Helper()
	encoded, err := json.MarshalIndent(turns, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	encoded = append(encoded, '\n')
	dir := "../../../web/test/fixtures"
	path := filepath.Join(dir, name+".json")
	if *updateWebFixtures {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, encoded, 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	stored, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(stored, encoded) {
		t.Fatalf("fixture %s changed; run go test ./internal/httpapi -run '^TestWebGuideFixtures$' -update from api and review the diff", name)
	}
}

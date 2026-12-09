package state

import (
	"strings"
	"testing"

	"github.com/sunnakh/huquqim-app/api/internal/engine"
)

func TestJourneyUnknownTokenSemantics(t *testing.T) {
	for _, tc := range []struct {
		name   string
		count  int
		state  string
		open   bool
		chosen bool
		valid  bool
	}{
		{"legacy_zero", 0, engine.Clarify, true, false, true},
		{"first_unknown", 1, engine.Clarify, true, false, true},
		{"exhausted", 2, engine.Limited, false, false, true},
		{"out_of_range", 3, engine.Limited, false, false, false},
		{"negative", -1, engine.Clarify, true, false, false},
		{"question_after_limit", 2, engine.Limited, true, false, false},
		{"wrong_terminal_state", 2, engine.Guide, false, false, false},
		{"counter_with_chosen_journey", 1, engine.Clarify, false, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := engine.Case{IssuedAt: 1, Expires: 2, JourneyUnknownCount: tc.count, Last: &engine.LastDecision{State: tc.state}}
			if tc.open {
				c.Pending = &engine.Question{Field: "journey", AllowUnknown: true}
			}
			if tc.chosen {
				journey, scope := "wages", "wage-scope"
				c.Journey, c.ActiveScope = &journey, &scope
				c.Scopes = []engine.Scope{{ID: scope, Kind: "pay_period"}}
			}
			if got := validCase(c); got != tc.valid {
				t.Fatalf("validCase = %t, want %t", got, tc.valid)
			}
		})
	}
}

func TestGeneralTokenSemantics(t *testing.T) {
	prompt := "Shartnoma yozma tuzilganmi?"
	journey, scope := "wages", "wage-scope"
	for _, tc := range []struct {
		name  string
		edit  func(*engine.Case)
		valid bool
	}{
		{"asks_for_the_question", func(c *engine.Case) {
			c.Pending = &engine.Question{Field: engine.GeneralQuestionField}
		}, true},
		{"follow_up_with_one_turn", func(c *engine.Case) {
			c.General.Question = "Uy egasi chiqarib yubormoqchi."
			c.Pending = &engine.Question{Field: engine.GeneralFollowUpField, AllowUnknown: true, Prompt: &prompt}
		}, true},
		{"answered_without_history", func(*engine.Case) {}, true},
		{"history_after_answer", func(c *engine.Case) { c.General.Question = "Savol." }, true},
		{"history_over_limit", func(c *engine.Case) {
			c.General.Question = strings.Repeat("a", engine.MaxStoredQuestion+1)
		}, false},
		{"follow_up_without_history", func(c *engine.Case) {
			c.Pending = &engine.Question{Field: engine.GeneralFollowUpField, AllowUnknown: true, Prompt: &prompt}
		}, false},
		{"follow_up_without_prompt", func(c *engine.Case) {
			c.General.Question = "Savol."
			c.Pending = &engine.Question{Field: engine.GeneralFollowUpField, AllowUnknown: true}
		}, false},
		{"question_allows_unknown", func(c *engine.Case) {
			c.Pending = &engine.Question{Field: engine.GeneralQuestionField, AllowUnknown: true}
		}, false},
		{"general_with_journey", func(c *engine.Case) {
			c.Journey, c.ActiveScope = &journey, &scope
			c.Scopes = []engine.Scope{{ID: scope, Kind: "pay_period"}}
		}, false},
		{"general_with_unknown_count", func(c *engine.Case) { c.JourneyUnknownCount = 1 }, false},
		{"general_field_without_general", func(c *engine.Case) {
			c.General = nil
			c.Pending = &engine.Question{Field: engine.GeneralQuestionField}
		}, false},
		{"guided_field_with_prompt", func(c *engine.Case) {
			c.General = nil
			c.Pending = &engine.Question{Field: "journey", AllowUnknown: true, Prompt: &prompt}
		}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := engine.Case{IssuedAt: 1, Expires: 2, General: &engine.GeneralState{}, Last: &engine.LastDecision{State: engine.Clarify}}
			tc.edit(&c)
			if got := validCase(c); got != tc.valid {
				t.Fatalf("validCase = %t, want %t", got, tc.valid)
			}
		})
	}
}

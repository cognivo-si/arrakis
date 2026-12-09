package httpapi

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/generate"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
	"github.com/sunnakh/huquqim-app/api/internal/state"
)

// Synthetic test passage; the wording is invented and is not LexUZ text.
var housingPassage = engine.Passage{ID: "test:housing:7", ActTitle: "Synthetic housing act", Locator: "7-modda",
	Language: "uz_latn", URL: "https://example.invalid/housing/7",
	Text: "Ijaraga beruvchi shartnomani muddatidan oldin bekor qilish uchun ijarachini kamida bir oy oldin yozma ogohlantiradi."}

const housingQuote = "kamida bir oy oldin yozma ogohlantiradi"

type fakeGenerator struct {
	calls   []generate.In
	replies []engine.Generated
	err     error
}

func (f *fakeGenerator) Generate(_ context.Context, in generate.In) (engine.Generated, error) {
	f.calls = append(f.calls, in)
	if f.err != nil {
		return engine.Generated{}, f.err
	}
	reply := f.replies[0]
	if len(f.replies) > 1 {
		f.replies = f.replies[1:]
	}
	return reply, nil
}

// otherTopic simulates a remote Analyze that classified the question outside the guided journeys.
func otherTopic(fallback string) resolverFunc {
	return func(_ context.Context, _ analyze.In) (engine.Proposals, string) {
		if fallback != "none" {
			return engine.Proposals{}, fallback
		}
		return engine.Proposals{Other: true, Domain: "housing", Candidates: []string{"missing:1", housingPassage.ID}}, "none"
	}
}

func cited(text, quote string) engine.GeneratedClaim {
	return engine.GeneratedClaim{Text: text, Citations: []engine.GeneratedCitation{{ProvisionID: housingPassage.ID, Quote: quote}}}
}

func generalClient(t *testing.T, gen *fakeGenerator, resolver Resolver) (*clientTest, *fakeRepository) {
	t.Helper()
	snap := guidetest.Snapshot(t)
	snap.Channels = []engine.ChannelRecord{{ID: "help", Kind: "website", Destination: "https://example.invalid/help",
		Labels: map[string]string{"uz_latn": "Namuna maslahat markazi"}}}
	repo := &fakeRepository{snap: snap, passages: []engine.Passage{housingPassage}}
	options := Options{AllowDraft: true}
	if gen != nil {
		options.Generator = gen
	}
	return newTestClient(t, repo, resolver, options), repo
}

func TestGeneralAnswer(t *testing.T) {
	question := "Uy egasi meni oldindan aytmasdan chiqarib yubormoqchi."
	t.Run("verified_claims_answer_with_their_quotes", func(t *testing.T) {
		gen := &fakeGenerator{replies: []engine.Generated{{Claims: []engine.GeneratedClaim{
			cited("Uy egasi oldindan yozma ogohlantirishi kerak.", housingQuote),
			cited("Bu da'vo manbada yo'q.", "manbada umuman yo'q bo'lgan iqtibos"),
		}}}}
		c, repo := generalClient(t, gen, otherTopic("none"))
		d := c.step(t, &question)
		if d.State != engine.Guide || d.AnswerLevel != engine.LevelGeneral || d.Draft || len(d.Claims) != 1 {
			t.Fatalf("general answer = %s/%s draft=%t claims=%d", d.State, d.AnswerLevel, d.Draft, len(d.Claims))
		}
		cite := d.Claims[0].Citations[0]
		if d.Claims[0].ReviewStatus != "general" || cite.Quote != housingQuote || cite.URL != housingPassage.URL || cite.Locator != "7-modda" {
			t.Fatal("a general claim must carry its verified quote and official link")
		}
		in := gen.calls[0]
		if in.Question != question || in.Domain != "housing" || len(in.History) != 0 || len(in.Passages) != 1 ||
			in.Passages[0].ID != housingPassage.ID {
			t.Fatal("Generate must see the question and only the passages loaded from storage")
		}
		if !slices.Equal(repo.passageIDs, []string{"missing:1", housingPassage.ID}) {
			t.Fatal("passages must be requested in Analyze's ranking order")
		}
		if event := repo.events[len(repo.events)-1]; event.AnswerLevel != engine.LevelGeneral || event.Journey != nil {
			t.Fatal("the decision event must record the general level without a journey")
		}
	})
	t.Run("unverifiable_claims_leave_nothing_to_say", func(t *testing.T) {
		gen := &fakeGenerator{replies: []engine.Generated{{Claims: []engine.GeneratedClaim{cited("Taxmin.", "bu matn passageda yo'q")}}}}
		c, _ := generalClient(t, gen, otherTopic("none"))
		requireGeneralHelp(t, c.step(t, &question), "general_abstain")
	})
	t.Run("abstain_reaches_professional_help", func(t *testing.T) {
		gen := &fakeGenerator{replies: []engine.Generated{{Abstain: true, Claims: []engine.GeneratedClaim{cited("Qisman.", housingQuote)}}}}
		c, _ := generalClient(t, gen, otherTopic("none"))
		requireGeneralHelp(t, c.step(t, &question), "general_abstain")
	})
	t.Run("risk_flags_reach_professional_help", func(t *testing.T) {
		for _, flag := range []string{"court", "dismissal", "criminal", "custody", "deadline"} {
			gen := &fakeGenerator{replies: []engine.Generated{{RiskFlags: []string{flag}, Claims: []engine.GeneratedClaim{cited("Ma'lumot.", housingQuote)}}}}
			c, _ := generalClient(t, gen, otherTopic("none"))
			d := c.step(t, &question)
			if d.State != engine.ProfessionalHelp || engine.Text(d.Reason) != "general_risk" || len(d.Claims) != 1 ||
				len(d.Channels) != 1 || d.AnswerLevel != engine.LevelGeneral {
				t.Fatalf("%s: decision = %s/%s claims=%d, want professional_help/general_risk with the verified claim kept",
					flag, d.State, engine.Text(d.Reason), len(d.Claims))
			}
		}
	})
	t.Run("no_candidates_abstain_without_calling_the_model", func(t *testing.T) {
		gen := &fakeGenerator{replies: []engine.Generated{{}}}
		c, _ := generalClient(t, gen, resolverFunc(func(context.Context, analyze.In) (engine.Proposals, string) {
			return engine.Proposals{Other: true}, "none"
		}))
		requireGeneralHelp(t, c.step(t, &question), "general_abstain")
		if len(gen.calls) != 0 {
			t.Fatal("Generate must not run without passages")
		}
	})
	t.Run("one_follow_up_carries_one_earlier_turn", func(t *testing.T) {
		follow := "Shartnomangiz yozma tuzilganmi?"
		gen := &fakeGenerator{replies: []engine.Generated{
			{FollowUp: &follow, Claims: []engine.GeneratedClaim{cited("Ogohlantirish shart.", housingQuote)}},
			{FollowUp: &follow, Claims: []engine.GeneratedClaim{cited("Yozma ogohlantirish shart.", housingQuote)}},
		}}
		var retrieval []string
		resolver := resolverFunc(func(ctx context.Context, in analyze.In) (engine.Proposals, string) {
			retrieval = append(retrieval, in.Question)
			return otherTopic("none")(ctx, in)
		})
		c, _ := generalClient(t, gen, resolver)
		asked := c.step(t, &question)
		if asked.State != engine.Clarify || asked.Question == nil || asked.Question.Field != engine.GeneralFollowUpField ||
			engine.Text(asked.Question.Prompt) != follow || !asked.Question.AllowUnknown || len(asked.Claims) != 1 {
			t.Fatal("a follow-up must be one clarify question with the model's prompt")
		}
		reply := "Ha, yozma."
		answer := c.step(t, &reply)
		in := gen.calls[1]
		if len(in.History) != 2 || in.History[0].Text != question || in.History[1].Text != follow || in.Question != reply {
			t.Fatal("the answer must reach Generate with exactly the one earlier turn")
		}
		if retrieval[1] != question+"\n"+reply {
			t.Fatal("retrieval for the answer must include the original question")
		}
		if answer.State != engine.Guide || answer.Question != nil {
			t.Fatal("a second follow-up is not asked; verified claims answer instead")
		}
	})
	t.Run("message_after_an_answer_keeps_the_case_context", func(t *testing.T) {
		gen := &fakeGenerator{replies: []engine.Generated{
			{Claims: []engine.GeneratedClaim{cited("Ogohlantirish shart.", housingQuote)}},
			{Claims: []engine.GeneratedClaim{cited("Yozma ogohlantirish shart.", housingQuote)}},
		}}
		var retrieval []string
		resolver := resolverFunc(func(ctx context.Context, in analyze.In) (engine.Proposals, string) {
			retrieval = append(retrieval, in.Question)
			return otherTopic("none")(ctx, in)
		})
		c, _ := generalClient(t, gen, resolver)
		if first := c.step(t, &question); first.State != engine.Guide {
			t.Fatalf("first turn = %s, want guide", first.State)
		}
		more := "Menimcha, oldingi egasi."
		c.step(t, &more)
		in := gen.calls[1]
		if len(in.History) != 1 || in.History[0].Role != "user" || in.History[0].Text != question || in.Question != more {
			t.Fatal("a message after an answer must reach Generate with what the person said before")
		}
		if retrieval[1] != question+"\n"+more {
			t.Fatalf("retrieval after an answer = %q, want the earlier question joined", retrieval[1])
		}
	})
	t.Run("longest_stored_turn_fits_the_state_token", func(t *testing.T) {
		long := strings.Repeat("ў", 4000)
		prompt := strings.Repeat("қ", 300)
		gen := &fakeGenerator{replies: []engine.Generated{{FollowUp: &prompt, Claims: []engine.GeneratedClaim{cited("Ogohlantirish shart.", housingQuote)}}}}
		c, _ := generalClient(t, gen, otherTopic("none"))
		asked := c.step(t, &long)
		if asked.Question == nil || asked.Question.Field != engine.GeneralFollowUpField || c.token == nil || len(*c.token) > state.MaxTokenBytes {
			t.Fatalf("a 4000-rune question with a 300-rune follow-up must seal within %d bytes, got %d", state.MaxTokenBytes, len(engine.Text(c.token)))
		}
		t.Logf("sealed token: %d bytes", len(*c.token))
	})
	t.Run("unknown_follow_up_answer", func(t *testing.T) {
		follow := "Qaysi shaharda?"
		gen := &fakeGenerator{replies: []engine.Generated{{FollowUp: &follow}, {Abstain: true}}}
		c, _ := generalClient(t, gen, otherTopic("none"))
		asked := c.step(t, &question)
		d := c.step(t, nil, answer(asked, `"unknown"`))
		if gen.calls[1].Question != "Bilmayman." || len(gen.calls[1].History) != 2 {
			t.Fatal("an unknown answer must reach Generate with the stored turn")
		}
		requireGeneralHelp(t, d, "general_abstain")
		requireError(t, c.guide(t, nil, engine.Action{Type: "answer_pending", QuestionID: asked.Question.ID, Value: []byte(`"yes"`)}),
			422, "invalid_request")
	})
	t.Run("retrieval_or_model_failure_is_unavailable", func(t *testing.T) {
		for _, tc := range []struct {
			resolver Resolver
			err      error
		}{{otherTopic("analyze_timeout"), nil}, {otherTopic("analyze_error"), nil}, {otherTopic("none"), errors.New("down")}} {
			gen := &fakeGenerator{replies: []engine.Generated{{}}, err: tc.err}
			c, _ := generalClient(t, gen, tc.resolver)
			choose := c.step(t, nil, engine.Action{Type: "choose_journey", Journey: "other"})
			if choose.Question == nil || choose.Question.Field != engine.GeneralQuestionField || choose.Question.AllowUnknown {
				t.Fatal("choosing another topic asks for the question in the person's words")
			}
			requireError(t, c.guide(t, &question), 503, "unavailable")
		}
	})
	t.Run("withdrawn_provision_limits_the_answer", func(t *testing.T) {
		gen := &fakeGenerator{replies: []engine.Generated{{Claims: []engine.GeneratedClaim{cited("Ogohlantirish shart.", housingQuote)}}}}
		c, repo := generalClient(t, gen, otherTopic("none"))
		repo.hit = true
		d := c.step(t, &question)
		if d.State != engine.Limited || engine.Text(d.Reason) != "withdrawn" || len(d.Claims) != 0 || d.AnswerLevel != engine.LevelGeneral {
			t.Fatal("a withdrawn cited provision must stop the general answer")
		}
	})
	t.Run("guided_questions_keep_the_rule_table", func(t *testing.T) {
		gen := &fakeGenerator{replies: []engine.Generated{{}}}
		c, _ := generalClient(t, gen, nil)
		d := c.step(t, &guidetest.Demos[0].Wages)
		if d.AnswerLevel != engine.LevelGuided || len(gen.calls) != 0 {
			t.Fatal("a wages question must stay on the guided level")
		}
	})
}

func TestGeneralDisabled(t *testing.T) {
	question := "Uy egasi meni chiqarib yubormoqchi."
	c, _ := generalClient(t, nil, otherTopic("none"))
	d := c.step(t, &question)
	if d.State != engine.Clarify || d.Question.Field != "journey" || !slices.Equal(d.Question.Options, []string{"wages", "purchase"}) ||
		d.AnswerLevel != engine.LevelGuided {
		t.Fatal("without general answers an unmatched question keeps the guided chooser")
	}
	requireError(t, c.guide(t, nil, engine.Action{Type: "choose_journey", Journey: "other"}), 422, "invalid_request")

	enabled, _ := generalClient(t, &fakeGenerator{replies: []engine.Generated{{}}}, analyze.Chain{})
	chooser := enabled.step(t, &question)
	if !slices.Equal(chooser.Question.Options, []string{"wages", "purchase", "other"}) {
		t.Fatal("with general answers enabled the chooser offers another topic")
	}
}

func requireGeneralHelp(t *testing.T, d engine.Decision, reason string) {
	t.Helper()
	if d.State != engine.ProfessionalHelp || engine.Text(d.Reason) != reason || len(d.Claims) != 0 ||
		d.AnswerLevel != engine.LevelGeneral || len(d.Channels) != 1 || d.Draft {
		t.Fatalf("decision = %s/%s claims=%d, want professional_help/%s with withheld claims", d.State, engine.Text(d.Reason), len(d.Claims), reason)
	}
	if strings.Contains(strings.ToLower(engine.Text(d.Reason)), "draft") {
		t.Fatal("general escalation is not a draft rule")
	}
}

// With the guided journeys off, a wages description is answered at the general level like any other question.
func TestGeneralOnly(t *testing.T) {
	message := "Oktabr oyligimning yarmini oldim."
	wages := resolverFunc(func(_ context.Context, _ analyze.In) (engine.Proposals, string) {
		return engine.Proposals{Journey: "wages", Candidates: []string{housingPassage.ID}}, "none"
	})
	gen := &fakeGenerator{replies: []engine.Generated{{Claims: []engine.GeneratedClaim{cited("Uy egasi oldindan yozma ogohlantirishi kerak.", housingQuote)}}}}
	repo := &fakeRepository{snap: guidetest.Snapshot(t), passages: []engine.Passage{housingPassage}}
	c := newTestClient(t, repo, wages, Options{AllowDraft: true, Generator: gen, GeneralOnly: true})

	d := c.step(t, &message)
	if d.AnswerLevel != engine.LevelGeneral || d.State != engine.Guide || len(gen.calls) != 1 || gen.calls[0].Question != message {
		t.Fatalf("general-only answer = %s/%s after %d Generate calls", d.State, d.AnswerLevel, len(gen.calls))
	}
	again := c.step(t, &message)
	if again.AnswerLevel != engine.LevelGeneral || len(gen.calls) != 2 {
		t.Fatal("a later message in the same case must stay at the general level")
	}
	fresh := c.step(t, nil, engine.Action{Type: "start_new_case"})
	if fresh.State != engine.Clarify || fresh.Question.Field != engine.GeneralQuestionField || fresh.AnswerLevel != engine.LevelGeneral {
		t.Fatal("a new case must ask for the question in the person's own words, not offer a topic chooser")
	}
	for _, action := range []engine.Action{
		{Type: "choose_journey", Journey: "wages"},
		{Type: "confirm_fact", FactRef: "any"},
	} {
		requireError(t, c.guide(t, nil, action), 422, "invalid_request")
	}
}

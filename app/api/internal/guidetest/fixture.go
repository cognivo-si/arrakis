// Package guidetest builds test snapshots from the validated demo release.
package guidetest

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/analyzestub"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/release"
)

const ContractsDir = "../../../contracts"
const AnalyzeSchema = ContractsDir + "/analyze.schema.json"
const ReleaseDir = "../../../db/releases/demo-draft-r1"
const WageSpan = "lexuz:-6257288:uz_latn:0:253#cp:0:401"
const StubURL = "http://analyze.test/internal/v1/analyze"
const stubToken = "fixture-token"

type Demo struct {
	Locale, Wages, Year, Paid, Purchase, Seller, Private string
}

var Demos = []Demo{
	{"uz_latn", "Oktabr oyligimning yarmini oldim.", "2026.", "Qolganini ham hozir to‘lashdi.",
		"Telefon oldim. Ikki kundan keyin ishlamay qoldi.", "Do‘kondan.", "Adashdim, uni bir tanishimdan oldim."},
	{"uz_cyrl", "Октябр ойлигимнинг ярмини олдим.", "2026.", "Қолганини ҳам ҳозир тўлашди.",
		"Телефон олдим. Икки кундан кейин ишламай қолди.", "Дўкондан.", "Адашдим, уни бир танишимдан олдим."},
	{"ru", "Мне выплатили только половину зарплаты за октябрь.", "2026.", "Остальное тоже уже выплатили.",
		"Я купил телефон, через два дня он перестал работать.", "В магазине.", "Ошибся, я купил его у знакомого."},
}

func Snapshot(t testing.TB) engine.Snapshot {
	t.Helper()
	validator, err := release.NewValidator(ContractsDir)
	if err != nil {
		t.Fatal(err)
	}
	validated, err := validator.Validate(ReleaseDir)
	if err != nil {
		t.Fatal(err)
	}
	id, releaseID, provisions, spans, rules, channels := validated.GuideRows()
	provisionIndex := make(map[string]engine.Evidence)
	for _, p := range provisions {
		provisionIndex[p.ID] = engine.Evidence{Present: true, SourceText: p.SourceText, Reviewed: p.Reviewed,
			ValidityReviewed: p.ValidityReviewed, ValidityProvenance: p.ValidityProvenance,
			ValidFrom: date(t, p.ValidFrom), ValidUntil: date(t, p.ValidUntilExclusive),
			Citation: engine.Citation{ProvisionID: p.ID, Language: p.SourceLanguage, ActTitle: p.ActTitle,
				Locator: p.ArticleLocator, URL: p.SourceURL}}
	}
	spanIndex := make(map[string]engine.Evidence)
	for _, sp := range spans {
		e := provisionIndex[sp.ProvisionID]
		e.SpanID, e.Quote = sp.ID, sp.Quote
		spanIndex[sp.ID] = e
	}
	snap := engine.Snapshot{BundleID: id, ReleaseID: releaseID}
	for _, r := range rules {
		item := engine.Rule{ID: r.ID, Revision: r.Revision, Journey: r.Journey, Status: r.Status, Risk: r.Risk,
			NextActionID: r.NextActionID, RequiredFacts: r.RequiredFacts, ClaimIDs: r.PermittedClaimIDs,
			Locales: r.Locales, DateBasis: r.DateBasis}
		if err := json.Unmarshal(r.Predicates, &item.Predicates); err != nil {
			t.Fatal(err)
		}
		for group, refs := range r.Evidence {
			for _, ref := range refs {
				id := fmt.Sprintf("%s#cp:%d:%d", ref.ProvisionID, ref.Start, ref.End)
				e, found := spanIndex[id]
				if !found {
					t.Fatalf("validated span %s is missing", id)
				}
				e.Group = group
				item.Evidence = append(item.Evidence, e)
			}
		}
		for _, c := range r.Renderings {
			item.Renderings = append(item.Renderings, engine.Rendering{
				ClaimID: c.ClaimID, Locale: c.Locale, Text: c.Text, ReviewStatus: c.ReviewStatus})
		}
		snap.Rules = append(snap.Rules, item)
	}
	for _, channel := range channels {
		c := engine.ChannelRecord{ID: channel.ID, Kind: channel.Kind, Destination: channel.Destination}
		if err := json.Unmarshal(channel.Labels, &c.Labels); err != nil {
			t.Fatal(err)
		}
		snap.Channels = append(snap.Channels, c)
	}
	return snap
}

func date(t testing.TB, raw *string) *time.Time {
	t.Helper()
	if raw == nil {
		return nil
	}
	value, err := time.Parse(time.DateOnly, *raw)
	if err != nil {
		t.Fatal(err)
	}
	return &value
}

type Transport func(*http.Request) (*http.Response, error)

func (f Transport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func Stub(t testing.TB, options analyzestub.Options) http.Handler {
	t.Helper()
	options.Token = stubToken
	handler, err := analyzestub.New(AnalyzeSchema, options)
	if err != nil {
		t.Fatal(err)
	}
	return handler
}

func InMemory(handler http.Handler) Transport {
	return func(r *http.Request) (*http.Response, error) {
		defer func() { _ = r.Body.Close() }()
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, r)
		result := w.Result()
		result.Request = r
		return result, nil
	}
}

func Remote(t testing.TB, transport http.RoundTripper) *analyze.V1Client {
	t.Helper()
	client, err := analyze.NewV1(StubURL, stubToken, AnalyzeSchema, &http.Client{Transport: transport})
	if err != nil {
		t.Fatal(err)
	}
	return client
}

func Confirm(facts []engine.Fact) []engine.Action {
	actions := make([]engine.Action, 0, len(facts))
	for _, fact := range facts {
		if fact.Status == "proposed" {
			actions = append(actions, engine.Action{Type: "confirm_fact", FactRef: fact.Ref})
		}
	}
	return actions
}

func Fact(t testing.TB, d engine.Decision, field string) engine.Fact {
	t.Helper()
	for i := len(d.Facts) - 1; i >= 0; i-- {
		if d.Facts[i].Field == field {
			return d.Facts[i]
		}
	}
	t.Fatalf("missing fact %s", field)
	return engine.Fact{}
}

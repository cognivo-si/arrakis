package analyzestub

import (
	"context"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/generate"
	"github.com/sunnakh/huquqim-app/api/internal/verify"
)

const contracts = "../../../contracts/"

// Synthetic corpus rows; the wording is invented and is not LexUZ text.
const corpus = `{"provision_version_id":"test:housing:1","source_text":"Ijaraga beruvchi ijarachini shartnoma bekor qilinishidan bir oy oldin yozma ogohlantiradi. Boshqa qoidalar."}
{"provision_version_id":"test:family:1","source_text":"Aliment farzand voyaga yetguncha to'lanadi."}
`

func stub(t *testing.T) (*analyze.V1Client, *generate.Client) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "related_corpus.jsonl")
	if err := os.WriteFile(path, []byte(corpus), 0o600); err != nil {
		t.Fatal(err)
	}
	entries, err := LoadCorpus(path)
	if err != nil || len(entries) != 2 {
		t.Fatalf("corpus = %d entries, %v", len(entries), err)
	}
	handler, err := New(contracts+"analyze.schema.json", Options{Token: "secret",
		GenerateSchema: contracts + "generate.schema.json", Corpus: entries})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	analyzer, err := analyze.NewV1(srv.URL+"/internal/v1/analyze", "secret", contracts+"analyze.schema.json", nil)
	if err != nil {
		t.Fatal(err)
	}
	gen, err := generate.New(srv.URL+"/internal/v1/generate", "secret", contracts+"generate.schema.json", time.Second, nil)
	if err != nil {
		t.Fatal(err)
	}
	return analyzer, gen
}

func TestStubGeneralFlow(t *testing.T) {
	analyzer, gen := stub(t)
	ctx := context.Background()
	question := "Ijarachini shartnoma bekor qilinishidan oldin ogohlantirish kerakmi va qanday tartibda?"
	found, err := analyzer.Analyze(ctx, analyze.In{RequestID: "r1", ReleaseID: "rel", Question: question, Locale: "uz_latn"})
	if err != nil || !found.Other || len(found.Candidates) == 0 || found.Candidates[0] != "test:housing:1" {
		t.Fatalf("analyze = %+v, %v; want the housing row ranked first", found, err)
	}
	wages, err := analyzer.Analyze(ctx, analyze.In{RequestID: "r2", ReleaseID: "rel", Question: "Ish haqimni to'lashmadi.", Locale: "uz_latn"})
	if err != nil || wages.Other || len(wages.Candidates) != 0 {
		t.Fatal("a guided journey must not carry general candidates")
	}

	text := "Ijaraga beruvchi ijarachini shartnoma bekor qilinishidan bir oy oldin yozma ogohlantiradi. Boshqa qoidalar."
	passages := []engine.Passage{{ID: "test:housing:1", ActTitle: "Namuna", Locator: "1-modda", Language: "uz_latn", Text: text}}
	in := generate.In{RequestID: "g1", ReleaseID: "rel", Question: question, Locale: "uz_latn", Domain: "housing", Passages: passages}
	out, err := gen.Generate(ctx, in)
	if err != nil || out.Abstain || out.FollowUp != nil || len(out.Claims) != 1 || len(out.RiskFlags) != 0 {
		t.Fatalf("generate = %+v, %v", out, err)
	}
	cite := out.Claims[0].Citations[0]
	if !verify.Citation(map[string]string{cite.ProvisionID: text}, cite.ProvisionID, cite.Quote) {
		t.Fatal("the stub's quote must pass the API's own citation check")
	}

	in.RequestID, in.Question = "g2", "Ijara bekor?"
	if short, err := gen.Generate(ctx, in); err != nil || short.FollowUp == nil {
		t.Fatal("a short first question gets one follow-up")
	}
	in.History = []engine.HistoryTurn{{Role: "user", Text: "Ijara bekor?"}, {Role: "assistant", Text: "Batafsil?"}}
	if again, err := gen.Generate(ctx, in); err != nil || again.FollowUp != nil {
		t.Fatal("a question after a follow-up is answered without another follow-up")
	}
	in.RequestID, in.History, in.Question = "g3", nil, "Uy egasi meni sudga bermoqchi, nima qilishim kerak?"
	if risky, err := gen.Generate(ctx, in); err != nil || !slices.Equal(risky.RiskFlags, []string{"court"}) {
		t.Fatal("a court mention raises the court risk flag")
	}
}

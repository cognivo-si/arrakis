package analyzestub

import (
	"bufio"
	"cmp"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"slices"
	"strings"
	"unicode"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/generate"
	"github.com/sunnakh/huquqim-app/api/internal/release"
	"github.com/sunnakh/huquqim-app/api/internal/wire"
)

// CorpusEntry is one related-corpus provision used for demo retrieval.
type CorpusEntry struct {
	ID    string
	terms map[string]bool
}

// LoadCorpus reads a release's related_corpus.jsonl for keyword retrieval in local demos.
func LoadCorpus(path string) ([]CorpusEntry, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = file.Close() }()
	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 0, 1<<20), 16<<20)
	var entries []CorpusEntry
	for scanner.Scan() {
		var row struct {
			ID   string `json:"provision_version_id"`
			Text string `json:"source_text"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &row); err != nil {
			return nil, err
		}
		entries = append(entries, CorpusEntry{row.ID, termSet(row.Text)})
	}
	return entries, scanner.Err()
}

// termSet keeps five-letter word stems, a crude match for Uzbek and Russian suffixes.
func termSet(text string) map[string]bool {
	terms := make(map[string]bool)
	for _, word := range strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && r != 'ʻ' && r != '‘'
	}) {
		runes := []rune(word)
		if len(runes) >= 4 {
			terms[string(runes[:min(5, len(runes))])] = true
		}
	}
	return terms
}

func candidates(corpus []CorpusEntry, question string) []analyze.Candidate {
	query := termSet(question)
	var hits []analyze.Candidate
	for _, entry := range corpus {
		score := 0
		for term := range query {
			if entry.terms[term] {
				score++
			}
		}
		if score > 0 {
			hits = append(hits, analyze.Candidate{ProvisionID: entry.ID, Score: float64(score)})
		}
	}
	slices.SortStableFunc(hits, func(a, b analyze.Candidate) int { return cmp.Compare(b.Score, a.Score) })
	return hits[:min(len(hits), 5)]
}

var (
	stubFollowUp = map[string]string{"uz_latn": "Vaziyatni batafsilroq yozing: nima bo‘ldi va qachon?",
		"uz_cyrl": "Вазиятни батафсилроқ ёзинг: нима бўлди ва қачон?", "ru": "Опишите подробнее: что произошло и когда?"}
	stubClaim = map[string]string{"uz_latn": "Namuna javob: %s, %s bu haqda quyidagini aytadi.",
		"uz_cyrl": "Намуна жавоб: %s, %s бу ҳақда қуйидагини айтади.", "ru": "Пример ответа: %s, %s говорит об этом следующее."}
	riskWords = map[string]string{"sud": "court", "суд": "court", "jinoyat": "criminal", "уголов": "criminal",
		"ishdan boʻshat": "dismissal", "ishdan bo‘shat": "dismissal", "уволи": "dismissal"}
)

// generateHandler answers deterministically: a short question gets one follow-up, risky words
// get a risk flag, and otherwise the first sentence of the top passage is quoted.
func generateHandler(schemaPath string, options Options) (http.HandlerFunc, error) {
	request, response, err := generate.LoadSchemas(schemaPath)
	if err != nil {
		return nil, err
	}
	return func(w http.ResponseWriter, r *http.Request) {
		if !authorized(w, r, options) {
			return
		}
		raw, err := readBody(w, r, 512*1024)
		var in generate.WireRequest
		doc, decodeErr := release.DecodeJSON(raw)
		if err != nil || decodeErr != nil || wire.Match(request, doc) != nil || json.Unmarshal(raw, &in) != nil {
			w.WriteHeader(http.StatusUnprocessableEntity)
			return
		}
		out := generate.WireResponse{RequestID: in.RequestID, ModelRevision: "demo-stub-v1", Claims: []generate.WireClaim{}, RiskFlags: []string{}}
		lower := strings.ToLower(in.Question)
		for word, flag := range riskWords {
			if strings.Contains(lower, word) && !slices.Contains(out.RiskFlags, flag) {
				out.RiskFlags = append(out.RiskFlags, flag)
			}
		}
		slices.Sort(out.RiskFlags)
		if len(in.History) == 0 && len(strings.Fields(in.Question)) < 5 {
			prompt := stubFollowUp[in.Locale]
			out.FollowUp = &prompt
		}
		top := in.Passages[0]
		sentence, _, _ := strings.Cut(top.Text, ". ")
		if runes := []rune(sentence); len(runes) > 240 {
			sentence = string(runes[:240])
		}
		if len([]rune(sentence)) >= 10 {
			out.Claims = append(out.Claims, generate.WireClaim{Text: fmt.Sprintf(stubClaim[in.Locale], top.ActTitle, top.Locator),
				Citations: []generate.WireCitation{{ProvisionID: top.ID, Quote: sentence}}})
		} else {
			out.Abstain = true
		}
		writeValid(w, response, out)
	}, nil
}

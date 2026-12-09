package analyze_test

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/analyzestub"
	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
)

func TestMonthStemsAndOriginalOffsets(t *testing.T) {
	for _, tc := range []struct {
		name   string
		months []string
	}{
		{"uz_latn", strings.Fields("yanvardagi fevraldan martda apreldagi maydagi iyundan iyulda avgustdan sentabrda oktabrdagi noyabrdan dekabrda")},
		{"uz_cyrl", strings.Fields("январда февралдан мартда апрелда майда июндан июлда августдан сентябрда октябрда ноябрдан декабрда")},
		{"ru", strings.Fields("января февраля марта апреля мая июня июля августа сентября октября ноября декабря")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for i, word := range tc.months {
				text := "🙂 " + word + "!"
				p, err := (analyze.KeywordAnalyzer{}).Analyze(t.Context(), analyze.In{Question: text, Locale: tc.name})
				if err != nil || len(p.Facts) != 1 || p.Facts[0].Field != "payment_month" || string(p.Facts[0].Value) != fmt.Sprint(i+1) {
					t.Fatalf("%s did not resolve to month %d", word, i+1)
				}
				runes := []rune(text)
				if got := string(runes[p.Facts[0].Start:p.Facts[0].End]); got != word {
					t.Fatalf("original span = %q, want %q", got, word)
				}
			}
		})
	}
}

func TestPaymentMonthContext(t *testing.T) {
	for _, tc := range []struct{ name, locale, message, value, word string }{
		{"latn_wage_span", "uz_latn", "Oktyabrda safarga chiqdim. Oktabr oyligimning yarmini oldim.", "10", "Oktabr"},
		{"cyrl_wage_span", "uz_cyrl", "Сентябрда сафар бўлди. Сентябрь ойлигим кечикди.", "9", "Сентябрь"},
		{"ru_wage_span", "ru", "В ноябре встретились. Зарплату за ноябрь перечислили.", "11", "ноябрь"},
		{"latn_distinct_months", "uz_latn", "Mart va apreldagi maoshimni to‘lashmadi.", "", ""},
		{"cyrl_distinct_months", "uz_cyrl", "Октябр ойлигимни ноябрда тўлашди.", "", ""},
		{"ru_distinct_months", "ru", "В декабре выплатили половину зарплаты за октябрь.", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			proposals, err := (analyze.KeywordAnalyzer{}).Analyze(t.Context(), analyze.In{Question: tc.message, Locale: tc.locale})
			if err != nil {
				t.Fatal(err)
			}
			i := slices.IndexFunc(proposals.Facts, func(p engine.Proposal) bool { return p.Field == "payment_month" })
			if tc.value == "" {
				if i >= 0 {
					t.Fatal("two distinct months produced a payment_month proposal")
				}
				return
			}
			if i < 0 {
				t.Fatal("missing payment_month proposal")
			}
			p := proposals.Facts[i]
			if word := string([]rune(tc.message)[p.Start:p.End]); string(p.Value) != tc.value || word != tc.word {
				t.Fatalf("payment_month = %s at %q, want %s at %q", p.Value, word, tc.value, tc.word)
			}
		})
	}
}

func TestAnalyzeChainWithholdsAmbiguousMonth(t *testing.T) {
	id := engine.ID("multiple-months", "request")
	remote := guidetest.Remote(t, guidetest.InMemory(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = fmt.Fprintf(w, `{"request_id":%q,"release_id":"demo-draft-r1","retrieval_revision":"test","journey":"wages","domain":"wages","mentions":[{"field":"payment_period","value":"2026-10","start":0,"end":7}],"candidates":[]}`, id)
	})))
	chain := analyze.Chain{Remote: remote}
	p, fallback := chain.Resolve(t.Context(), analyze.In{RequestID: id, ReleaseID: "demo-draft-r1", Question: "Октябрь или ноябрь?", Locale: "ru"})
	if fallback != "none" || slices.ContainsFunc(p.Facts, func(f engine.Proposal) bool { return f.Field == "payment_month" }) {
		t.Fatal("the Analyze chain selected a month despite two distinct names")
	}
}

func TestKeywordElapsedDays(t *testing.T) {
	for _, tc := range []struct{ words, want string }{
		{"bir kun", "1"}, {"икки кун", "2"}, {"три дня", "3"}, {"to‘rt kundan", "4"}, {"беш кундан", "5"},
		{"шесть дней", "6"}, {"yetti kun", "7"}, {"саккиз кун", "8"}, {"девять суток", "9"}, {"o‘n kun", "10"}, {"15 дней", "15"},
	} {
		p, err := (analyze.KeywordAnalyzer{}).Analyze(t.Context(), analyze.In{Question: tc.words})
		if err != nil || len(p.Facts) != 1 || p.Facts[0].Field != "days_after_purchase" || string(p.Facts[0].Value) != tc.want {
			t.Fatalf("elapsed-day phrase %q did not resolve to %s", tc.words, tc.want)
		}
	}
}

func TestAnalyzeErrorFallback(t *testing.T) {
	for _, mode := range []string{"500", "invalid-json", "invalid_span", "wrong_release"} {
		t.Run(mode, func(t *testing.T) {
			id := engine.ID(mode, "request")
			var handler http.Handler
			switch mode {
			case "500", "invalid-json":
				handler = guidetest.Stub(t, analyzestub.Options{Failure: mode})
			default:
				handler = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					releaseID := "demo-draft-r1"
					end := 1000
					if mode == "wrong_release" {
						releaseID, end = "another-release", 2
					}
					_, _ = fmt.Fprintf(w, `{"request_id":%q,"release_id":%q,"retrieval_revision":"test","journey":"wages","domain":"wages","mentions":[{"field":"payment_status","value":"full","start":0,"end":%d}],"candidates":[]}`, id, releaseID, end)
				})
			}
			chain := analyze.Chain{Remote: guidetest.Remote(t, guidetest.InMemory(handler))}
			p, fallback := chain.Resolve(t.Context(), analyze.In{RequestID: id,
				ReleaseID: "demo-draft-r1", Question: guidetest.Demos[0].Wages, Locale: "uz_latn"})
			if fallback != "analyze_error" || p.Journey != "wages" || len(p.Facts) != 2 || p.Facts[0].Source != "keyword" {
				t.Fatal("failed Analyze response did not fall back to local facts")
			}
		})
	}
}

func TestAnalyzeRequestUsesOnlySupportedConfirmedFacts(t *testing.T) {
	const scope = "scope"
	wage := "wages"
	state := engine.Case{Journey: &wage, ActiveScope: newPointer(scope), Facts: []engine.CaseFact{
		{Fact: engine.Fact{ScopeID: scope, Field: "payment_year", Value: json.RawMessage(`2026`), Status: "confirmed"}},
		{Fact: engine.Fact{ScopeID: scope, Field: "payment_month", Value: json.RawMessage(`10`), Status: "corrected"}},
		{Fact: engine.Fact{ScopeID: scope, Field: "payment_status", Value: json.RawMessage(`"partial"`), Status: "proposed"}},
		{Fact: engine.Fact{ScopeID: scope, Field: "dismissal_reported", Value: json.RawMessage(`"yes"`), Status: "confirmed"}},
	}}
	id := engine.ID("privacy", "request")
	remote := guidetest.Remote(t, guidetest.InMemory(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var fields map[string]json.RawMessage
		body, err := io.ReadAll(r.Body)
		if err != nil || json.Unmarshal(body, &fields) != nil || len(fields) != 5 {
			t.Fatal("unexpected Analyze request shape")
		}
		for _, key := range []string{"request_id", "release_id", "question", "locale", "facts"} {
			if fields[key] == nil {
				t.Fatalf("missing Analyze field %s", key)
			}
		}
		var facts []analyze.WireFact
		if err := json.Unmarshal(fields["facts"], &facts); err != nil || len(facts) != 1 ||
			facts[0].Field != "payment_period" || string(facts[0].Value) != `"2026-10"` || r.URL.RequestURI() != "/internal/v1/analyze" {
			t.Fatal("unexpected fact or URL exposed to Analyze")
		}
		_, _ = fmt.Fprintf(w, `{"request_id":%q,"release_id":"demo-draft-r1","retrieval_revision":"test","journey":"wages","domain":"wages","mentions":[{"field":"payment_period","value":"2026-10","start":0,"end":7}],"candidates":[]}`, id)
	})))
	proposals, err := remote.Analyze(t.Context(), analyze.In{RequestID: id, ReleaseID: "demo-draft-r1", Question: "2026-10", Locale: "uz_latn", Case: state})
	if err != nil || len(proposals.Facts) != 2 || proposals.Facts[0].Field != "payment_year" || proposals.Facts[1].Field != "payment_month" {
		t.Fatal("Analyze did not split the validated payment period")
	}
}

func newPointer(s string) *string { return &s }

func TestKeywordPhrases(t *testing.T) {
	for _, tc := range []struct{ name, message, journey, facts string }{
		{"uz_latn/full", "Ish haqimni to‘liq to‘lashdi.", "wages", "payment_status=full"},
		{"uz_latn/negative_plural", "Maoshimni umuman to‘lashmadilar.", "wages", "payment_status=none"},
		{"uz_latn/negative_passive", "Maosh to‘liq to‘lanmayapti.", "wages", ""},
		{"uz_latn/unpaid_remainder", "Qolganini hali berishmadi.", "", ""},
		{"uz_latn/payment_contrast", "Maoshni to‘liq to‘lashmadi, lekin qisman to‘lashdi.", "wages", "payment_status=partial"},
		{"uz_latn/dismissal", "Kecha meni ishdan bo‘shatishgan.", "wages", "dismissal_reported=yes"},
		{"uz_latn/negative_dismissal", "Xodimlar ishdan bo‘shatilmagan.", "", ""},
		{"uz_latn/negative_passive_plural", "Bizni ishdan bo‘shatilmadilar.", "", ""},
		{"uz_latn/free_time", "Ishdan bo‘sh vaqtimda sayr qilaman.", "", ""},
		{"uz_latn/seller_private", "Do‘kondan emas, qo‘shnimdan oldim.", "purchase", "seller_type=private"},
		{"uz_latn/seller_business", "Tanishimdan emas, korxonadan oldim.", "purchase", "seller_type=business"},
		{"uz_latn/false_stems", "Birgalikda mayda martaba belgilarini ko‘rdim.", "", ""},
		{"uz_latn/real_forms", "Mayda maoshimning yarmini oldim.", "wages", "payment_month=5 payment_status=partial"},
		{"uz_latn/day_substring", "Uch kundalik daftar oldim.", "", ""},
		{"uz_latn/negative_auxiliary", "Oyligimni to‘liq to‘lab berishmadi.", "wages", ""},
		{"uz_latn/repeated_seller_denied", "Do‘kon deb o‘yladim. Do‘kondan emas.", "", ""},
		{"uz_cyrl/full", "Маошимни тўлиқ тўлаб беришди.", "wages", "payment_status=full"},
		{"uz_cyrl/negative_plural", "Иш ҳақимни умуман тўлашмаган.", "wages", "payment_status=none"},
		{"uz_cyrl/negative_passive", "Ойлигим тўлиқ тўланмаган.", "wages", ""},
		{"uz_cyrl/unpaid_remainder", "Қолганини беришмайди.", "", ""},
		{"uz_cyrl/payment_contrast", "Маошни тўлиқ тўлашмади, аммо қисман тўлашди.", "wages", "payment_status=partial"},
		{"uz_cyrl/dismissal", "Мени бугун ишдан бўшатиб юборишди.", "wages", "dismissal_reported=yes"},
		{"uz_cyrl/negative_dismissal", "Уни ишдан бўшатишмайди.", "", ""},
		{"uz_cyrl/negative_passive_plural", "Ходимлар ишдан бўшатилмадилар.", "", ""},
		{"uz_cyrl/free_time", "Ишдан бўш пайтда дарсга бораман.", "", ""},
		{"uz_cyrl/seller_private", "Дўкондан эмас, қўшнимдан олдим.", "purchase", "seller_type=private"},
		{"uz_cyrl/seller_business", "Танишдан эмас, корхонадан олдим.", "purchase", "seller_type=business"},
		{"uz_cyrl/false_stems", "Биргаликда маймун ва мартаба ҳақида гаплашдик.", "", ""},
		{"uz_cyrl/real_forms", "Мартда маошнинг ярмини олдим.", "wages", "payment_month=3 payment_status=partial"},
		{"uz_cyrl/day_substring", "Уч кундалик дафтар олдим.", "", ""},
		{"uz_cyrl/negative_auxiliary", "Ишдан бўшатиб юборишмаган.", "", ""},
		{"uz_cyrl/contract_termination", "Меҳнат шартномам бекор қилинди.", "wages", "dismissal_reported=yes"},
		{"ru/full", "Мне полностью выплатили зарплату.", "wages", "payment_status=full"},
		{"ru/negative", "Зарплату так и не перечислили.", "wages", "payment_status=none"},
		{"ru/negative_full", "Зарплату не выплатили полностью.", "wages", ""},
		{"ru/negative_particle", "Всё остальное ни выплатили, ни перевели.", "", ""},
		{"ru/payment_contrast", "Зарплату не выплатили полностью, а выплатили только половину.", "wages", "payment_status=partial"},
		{"ru/dismissal", "Меня вчера уволили без предупреждения.", "wages", "dismissal_reported=yes"},
		{"ru/negative_dismissal", "Меня не уволили.", "", ""},
		{"ru/negative_dismissal_alt", "Его ни уволили, ни перевели.", "", ""},
		{"ru/free_time", "В свободное от работы время читаю книги.", "", ""},
		{"ru/seller_private", "Купил не в магазине, а у соседа.", "purchase", "seller_type=private"},
		{"ru/seller_business", "Не у частного лица, а в магазине.", "purchase", "seller_type=business"},
		{"ru/false_stems", "Майор и мартовская улица на рисунке.", "", ""},
		{"ru/real_forms", "В мае выдали половину зарплаты.", "wages", "payment_month=5 payment_status=partial"},
		{"ru/day_substring", "Два дневника лежат на столе.", "", ""},
		{"ru/negative_passive", "Зарплата не выплачена.", "wages", "payment_status=none"},
		{"ru/month_homonym", "Майя купила телефон.", "purchase", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			locale, _, _ := strings.Cut(tc.name, "/")
			proposals, err := (analyze.KeywordAnalyzer{}).Analyze(t.Context(), analyze.In{Question: tc.message, Locale: locale})
			if err != nil {
				t.Fatal(err)
			}
			got := make([]string, 0, len(proposals.Facts))
			length := len([]rune(tc.message))
			for _, fact := range proposals.Facts {
				if fact.Source != "keyword" || fact.Start < 0 || fact.End <= fact.Start || fact.End > length {
					t.Fatal("invalid keyword span or source")
				}
				got = append(got, fact.Field+"="+strings.Trim(string(fact.Value), `"`))
			}
			slices.Sort(got)
			if proposals.Journey != tc.journey || strings.Join(got, " ") != tc.facts || proposals.Answer != nil {
				t.Fatalf("got journey %q with proposals %v, want %q with %q", proposals.Journey, got, tc.journey, tc.facts)
			}
		})
	}
}

package analyze

import (
	"context"
	"encoding/json"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"github.com/sunnakh/huquqim-app/api/internal/engine"
)

type KeywordAnalyzer struct{}

type token struct {
	text       string
	start, end int
	clause     int
}
type hit struct {
	token
	found bool
}

var monthStems = [][]string{
	{"yanvar", "январ"}, {"fevral", "феврал"}, {"mart", "март"},
	{"aprel", "апрел"}, nil, {"iyun", "июн"},
	{"iyul", "июл"}, {"avgust", "август"}, {"sentabr", "sentyabr", "сентябр"},
	{"oktabr", "oktyabr", "октябр"}, {"noyabr", "ноябр"}, {"dekabr", "декабр"},
}

var wagePhrases = []string{
	"oylig", "oylik", "maosh", "ish haqi", "ish haqim", "ish haqimni", "ish haqini", "ish haqimiz",
	"иш ҳақи", "иш ҳақим", "иш ҳақимни", "иш ҳақини", "иш ҳақимиз", "ойлиг", "ойлик", "маош", "маошим", "маошимни", "маошни",
	"зарплат", "заработн", "оклад",
}

var numberWords = map[string]int{
	"bir": 1, "ikki": 2, "uch": 3, "to'rt": 4, "besh": 5, "olti": 6, "yetti": 7, "sakkiz": 8, "to'qqiz": 9, "o'n": 10,
	"бир": 1, "икки": 2, "уч": 3, "тўрт": 4, "беш": 5, "олти": 6, "етти": 7, "саккиз": 8, "тўққиз": 9, "ўн": 10,
	"один": 1, "одна": 1, "одного": 1, "два": 2, "две": 2, "двух": 2, "три": 3, "трёх": 3, "трех": 3, "четыре": 4,
	"четырёх": 4, "пять": 5, "пяти": 5, "шесть": 6, "шести": 6, "семь": 7, "семи": 7, "восемь": 8, "восьми": 8,
	"девять": 9, "девяти": 9, "десять": 10, "десяти": 10,
}

func (k KeywordAnalyzer) Analyze(_ context.Context, input In) (engine.Proposals, error) {
	proposals, _ := k.scan(input)
	return proposals, nil
}

func (KeywordAnalyzer) scan(input In) (engine.Proposals, bool) {
	tokens := lex(input.Question)
	var result engine.Proposals
	add := func(field string, value any, where hit) {
		if !where.found {
			return
		}
		raw, _ := json.Marshal(value)
		result.Facts = append(result.Facts, engine.Proposal{Field: field, Value: raw,
			Start: where.start, End: where.end, Source: "keyword"})
	}
	wages := first(tokens, wagePhrases...)
	purchase := first(tokens, "telefon", "телефон", "sotib oldim", "sotib oldi", "sotib oldik",
		"xarid", "сотиб олдим", "сотиб олди", "сотиб олдик", "харид", "купил", "купила", "покуп")
	defect := first(tokens, "ishlama", "ишлама", "buzil", "бузил", "nosoz", "носоз", "не работа", "перестал работа", "сломался", "сломалась", "сломал", "дефект")
	seller, sellerHit := detectSeller(tokens)
	risk := detectDismissal(tokens)
	add("dismissal_reported", "yes", risk)

	status, payHit := detectPayment(tokens, wages.found || engine.Text(input.Case.Journey) == "wages",
		purchase.found || defect.found || sellerHit.found)
	add("payment_status", status, payHit)
	pendingMonth := input.Case.Pending != nil && input.Case.Pending.Field == "payment_month"
	month, monthHit, ambiguousMonth := paymentMonth(tokens, pendingMonth)
	add("payment_month", month, monthHit)
	for _, t := range tokens {
		num, err := strconv.Atoi(t.text)
		if err == nil && len(t.text) == 4 && num >= 1900 && num <= 2100 {
			add("payment_year", num, hit{t, true})
			break
		}
	}
	add("defect_reported", "yes", defect)
	add("seller_type", seller, sellerHit)
	for i := 0; i+1 < len(tokens); i++ {
		n, ok := numberWords[tokens[i].text]
		if !ok {
			v, err := strconv.Atoi(tokens[i].text)
			n, ok = v, err == nil && v >= 0 && int64(v) <= 9007199254740991
		}
		if ok && tokens[i+1].clause == tokens[i].clause && slices.Contains(dayForms, tokens[i+1].text) {
			add("days_after_purchase", n, hit{token: token{start: tokens[i].start, end: tokens[i+1].end}, found: true})
			break
		}
	}
	switch {
	case wages.found || payHit.found:
		result.Journey = "wages"
	case purchase.found || defect.found || sellerHit.found:
		result.Journey = "purchase"
	case risk.found:
		result.Journey = "wages"
	}
	if pending := input.Case.Pending; pending != nil && pending.Field != "journey" && len(tokens) <= 4 {
		unknown := first(tokens, "bilmayman", "билмайман", "bilmasam", "билмасам", "не знаю", "не помню", "eslolmay", "эслолмай", "unknown")
		if unknown.found {
			result.Answer = &engine.Proposal{Field: pending.Field, Value: json.RawMessage(`"unknown"`),
				Start: unknown.start, End: unknown.end, Source: "keyword"}
			return result, ambiguousMonth
		}
		for _, proposal := range result.Facts {
			if proposal.Field == pending.Field && shortReply(tokens, proposal) {
				result.Answer = &proposal
				break
			}
		}
		if result.Answer == nil && pending.Field == "defect_reported" && len(tokens) == 1 {
			t := tokens[0]
			switch t.text {
			case "ha", "ҳа", "да", "yes":
				result.Answer = &engine.Proposal{Field: pending.Field, Value: json.RawMessage(`"yes"`), Start: t.start, End: t.end, Source: "keyword"}
			case "yo'q", "йўқ", "нет", "no":
				result.Answer = &engine.Proposal{Field: pending.Field, Value: json.RawMessage(`"no"`), Start: t.start, End: t.end, Source: "keyword"}
			}
		}
	}
	return result, ambiguousMonth
}

// paymentMonth prefers a nearby wage phrase for repeated mentions of one month.
// A turn with distinct months needs the user to choose a single payment period.
func paymentMonth(tokens []token, pending bool) (int, hit, bool) {
	var month int
	var selected hit
	var wageBound bool
	for i, t := range tokens {
		number := monthNumber(t.text)
		if number == 0 {
			continue
		}
		bound := first(nearby(tokens, i, 3), wagePhrases...).found
		if (t.text == "mayda" || t.text == "майда") && !bound && !pending && len(tokens) != 1 {
			continue // This form is also an adjective meaning small.
		}
		if month != 0 && month != number {
			return 0, hit{}, true
		}
		if !selected.found || (bound && !wageBound) {
			month, selected, wageBound = number, hit{t, true}, bound
		}
	}
	return month, selected, false
}

func shortReply(tokens []token, proposal engine.Proposal) bool {
	if proposal.Start == tokens[0].start && proposal.End == tokens[len(tokens)-1].end {
		return true
	}
	if len(tokens) != 2 {
		return false
	}
	switch proposal.Field {
	case "payment_year":
		return proposal.Start == tokens[0].start && matches(tokens[1].text, "yil", "yili", "йил", "йили", "год", "года", "году")
	case "seller_type":
		return proposal.Start == tokens[1].start && (matches(tokens[0].text, "в", "у", "из", "от"))
	}
	return false
}

func lex(original string) []token {
	points := []rune(original)
	for i, r := range points {
		if strings.ContainsRune("‘’ʻʼ`", r) {
			points[i] = '\''
		} else {
			points[i] = unicode.ToLower(r)
		}
	}
	isWord := func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsMark(r) || r == '\'' }
	tokens := []token{}
	clause := 0
	for i := 0; i < len(points); {
		if !isWord(points[i]) {
			if strings.ContainsRune(".!?,;:\n", points[i]) {
				clause++
			}
			i++
			continue
		}
		start := i
		for i < len(points) && isWord(points[i]) {
			i++
		}
		word := string(points[start:i])
		if matches(word, "lekin", "ammo", "balki", "лекин", "аммо", "балки", "а", "но", "зато") {
			clause++
			continue
		}
		tokens = append(tokens, token{text: word, start: start, end: i, clause: clause})
	}
	return tokens
}

// matches allows stem prefixes only when the stem has more than four letters.
func matches(word string, stems ...string) bool {
	for _, stem := range stems {
		if word == stem || (letterCount(stem) > 4 && strings.HasPrefix(word, stem)) {
			return true
		}
	}
	return false
}

func letterCount(s string) int {
	count := 0
	for _, ch := range s {
		if unicode.IsLetter(ch) {
			count++
		}
	}
	return count
}

func first(tokens []token, patterns ...string) hit {
	return find(tokens, false, patterns...)
}

func find(tokens []token, affirmed bool, patterns ...string) hit {
	for i := range tokens {
		for _, pattern := range patterns {
			if end, ok := matchAt(tokens, i, pattern); ok && (!affirmed || !negated(tokens, i, end)) {
				return span(tokens[i], tokens[end])
			}
		}
	}
	return hit{}
}

func matchAt(tokens []token, start int, pattern string) (int, bool) {
	parts := strings.Fields(pattern)
	end := start + len(parts) - 1
	if end >= len(tokens) || tokens[end].clause != tokens[start].clause {
		return 0, false
	}
	for j, stem := range parts {
		if !matches(tokens[start+j].text, stem) {
			return 0, false
		}
	}
	return end, true
}

func span(start, end token) hit {
	return hit{token: token{start: start.start, end: end.end, clause: start.clause}, found: true}
}

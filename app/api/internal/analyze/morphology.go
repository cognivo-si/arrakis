package analyze

import (
	"slices"
	"strings"
)

var monthSuffixes = []string{
	"", "da", "dan", "ga", "ni", "dagi", "ning", "gacha", "ida",
	"да", "дан", "га", "ни", "даги", "нинг", "гача", "ида",
	"а", "у", "ом", "е", "я", "ю", "ем", "ь",
}

var mayForms = strings.Fields("may mayda maydan mayga mayni maydagi mayning maygacha mayida " +
	"май майда майдан майга майни майдаги майнинг майгача майида мая маю мае маем")

func monthNumber(word string) int {
	if slices.Contains(mayForms, word) {
		return 5
	}
	for i, stems := range monthStems {
		for _, stem := range stems {
			end, ok := strings.CutPrefix(word, stem)
			if ok && slices.Contains(monthSuffixes, end) {
				return i + 1
			}
		}
	}
	return 0
}

var dayForms = strings.Fields(
	"kun kunda kundan kunga kuni kunlar kunlari kunlik " +
		"кун кунда кундан кунга куни кунлар кунлари кунлик " +
		"день дня дней дню днём днем днями днях сутки суток сутками сутках",
)

func negated(tokens []token, start, end int) bool {
	if end+1 < len(tokens) && tokens[end+1].clause == tokens[end].clause && matches(tokens[end+1].text, "emas", "эмас") {
		return true
	}
	previous := start - 1
	if previous >= 0 && matches(tokens[previous].text, "в", "во", "у", "из", "от", "с") {
		previous--
	}
	return previous >= 0 && tokens[previous].clause == tokens[start].clause && matches(tokens[previous].text, "не", "ни")
}

func detectSeller(tokens []token) (string, hit) {
	business := sellerMention(tokens, "do'kon", "дўкон", "магазин", "компани", "korxona", "корхона", "yuridik shaxs", "юридик шахс")
	private := sellerMention(tokens, "tanish", "таниш", "qo'shni", "қўшни", "знаком", "сосед",
		"частник", "частн лицо", "частн лица", "частн лицом", "частного лица", "частное лицо", "частным лицом",
		"jismoniy shaxs", "жисмоний шахс")
	switch {
	case private.found && (!business.found || private.start > business.start):
		return "private", private
	case business.found:
		return "business", business
	default:
		return "", hit{}
	}
}

func sellerMention(tokens []token, patterns ...string) hit {
	var result hit
	for i := range tokens {
		for _, pattern := range patterns {
			if end, ok := matchAt(tokens, i, pattern); ok {
				result = hit{}
				if !negated(tokens, i, end) {
					result = span(tokens[i], tokens[end])
				}
				break
			}
		}
	}
	return result
}

type verbForm int

const (
	noVerb verbForm = iota
	affirmative
	negative
	converb
)

var uzVerbEndings = strings.Fields(
	"di dim ding dik dingiz dilar gan ganman gansiz ganlar gandi gandim ganmiz yapti yapsiz yapman yapmiz yaptilar " +
		"yotgan yotgandi yotibdi yotganlar ydi ydim ydilar yman ymiz ysan ysiz ysin ydigan " +
		"aydi ayman aymiz aysan aysiz ayapti ayapman ayapmiz ar ardi ardim " +
		"sa sam sang sak sangiz salar sin sinlar bdi ibdi ibdilar moqda diyu " +
		"ди дим динг дик дингиз дилар ган ганман гансиз ганлар ганди гандим ганмиз япти япсиз япман япмиз яптилар " +
		"ётган ётганди ётибди ётганлар йди йдим йдилар йман ймиз йсан йсиз йсин йдиган йдиганлар " +
		"ади айди айман аймиз айсан айсиз аяпти аяпман аяпмиз ар арди ардим са сам санг сак сангиз салар син синлар бди ибди ибдилар моқда дию",
)

var uzDerivedEndings = strings.Fields("ish il in sh tir dir lash n l t иш ил ин ш тир дир лаш н л т")

func uzEnding(end string, depth int) verbForm {
	if plain, ok := strings.CutPrefix(end, "ma"); ok {
		if plain == "y" || plain == "s" || plain == "sdik" || slices.Contains(uzVerbEndings, plain) {
			return negative
		}
	}
	if plain, ok := strings.CutPrefix(end, "ма"); ok {
		if plain == "й" || plain == "с" || plain == "сдик" || slices.Contains(uzVerbEndings, plain) {
			return negative
		}
	}
	if slices.Contains(uzVerbEndings, end) {
		return affirmative
	}
	if slices.Contains([]string{"ib", "b", "иб", "б"}, end) {
		return converb
	}
	if depth == 0 {
		return noVerb
	}
	for _, affix := range uzDerivedEndings {
		if remaining, ok := strings.CutPrefix(end, affix); ok {
			if form := uzEnding(remaining, depth-1); form != noVerb {
				return form
			}
		}
	}
	return noVerb
}

func uzVerb(word string, roots ...string) verbForm {
	for _, root := range roots {
		if end, ok := strings.CutPrefix(word, root); ok {
			if form := uzEnding(end, 3); form != noVerb {
				return form
			}
		}
	}
	return noVerb
}

var ruVerbEndings = strings.Fields(
	"ил ила или ило ились ился илась ить ят ит яем яете им ишь ю я юсь л ла ло ли лись " +
		"али ал ала ать аю аешь ают аете аем ает ена ен ены ено ён ёна ёны ёно " +
		"н на ны но ано ало яли ял яла яло ять яют яет яю и ели ела ело едут едёт едет",
)

func ruVerb(word string, roots ...string) bool {
	for _, root := range roots {
		if end, ok := strings.CutPrefix(word, root); ok && slices.Contains(ruVerbEndings, end) {
			return true
		}
	}
	return false
}

func verbAt(tokens []token, i int, form verbForm) (verbForm, hit) {
	end := i
	if form == converb && i+1 < len(tokens) && tokens[i+1].clause == tokens[i].clause {
		form = uzVerb(tokens[i+1].text, "ber", "yubor", "tashla", "qo'y", "bo'l", "бер", "юбор", "ташла", "қўй", "бўл")
		end++
	}
	if form == affirmative && negated(tokens, i, end) {
		form = negative
	}
	return form, span(tokens[i], tokens[end])
}

func detectDismissal(tokens []token) hit {
	for i, t := range tokens {
		form := uzVerb(t.text, "bo'shat", "hayda", "quv", "бўшат", "ҳайда", "қув")
		switch {
		case form != noVerb && !first(nearby(tokens, i, 5), "ishdan", "ишдан").found:
			form = noVerb
		case ruVerb(t.text, "увол", "увольн"):
			form = affirmative
		case ruVerb(t.text, "расторг", "расторгн") && first(nearby(tokens, i, 5), "трудов договор").found:
			form = affirmative
		case i > 0 && tokens[i-1].clause == t.clause && matches(tokens[i-1].text, "bekor", "бекор") &&
			first(nearby(tokens, i, 5), "mehnat shartnoma", "меҳнат шартнома").found:
			form = uzVerb(t.text, "qil", "қил")
		}
		if form, where := verbAt(tokens, i, form); form == affirmative {
			return where
		}
	}
	return hit{}
}

func nearby(tokens []token, i, distance int) []token {
	start, end := i, i+1
	for start > max(0, i-distance) && tokens[start-1].clause == tokens[i].clause {
		start--
	}
	for end < min(len(tokens), i+distance+1) && tokens[end].clause == tokens[i].clause {
		end++
	}
	return tokens[start:end]
}

func detectPayment(tokens []token, wages, purchase bool) (string, hit) {
	var status string
	var evidence hit
	for start := 0; start < len(tokens); {
		end := start + 1
		for end < len(tokens) && tokens[end].clause == tokens[start].clause {
			end++
		}
		if value, where := paymentInClause(tokens[start:end], wages, purchase); where.found {
			status, evidence = value, where
		}
		start = end
	}
	return status, evidence
}

var partialMarkers = []string{"yarim", "yarmini", "yarmi", "qisman", "bir qismini", "ярим", "ярмини", "ярми", "қисман", "бир қисмини", "половин", "частичн", "часть"}
var fullMarkers = []string{"to'liq", "тўлиқ", "полностью", "qolgan", "қолган", "осталь", "оставш", "целиком",
	"oxirigacha", "охиригача", "hammasini", "ҳаммасини", "barchasini", "барчасини", "всю зарплат"}

func paymentInClause(clause []token, wages, purchase bool) (string, hit) {
	part := find(clause, true, partialMarkers...)
	full := find(clause, true, fullMarkers...)
	var paid, unpaid hit
	for i, t := range clause {
		form := uzVerb(t.text, "to'la", "тўла")
		if ruVerb(t.text, "плат", "выплат", "выплач", "заплат", "оплат", "оплач", "перечисл", "погас") {
			form = affirmative
		}
		if form == noVerb && (wages || full.found) {
			form = uzVerb(t.text, "ber", "ol", "бер", "ол")
			if ruVerb(t.text, "получ", "выда", "перев") {
				form = affirmative
			}
		}
		switch form, where := verbAt(clause, i, form); form {
		case affirmative:
			paid = where
		case negative:
			unpaid = where
		}
	}
	switch {
	case full.found && paid.found && !unpaid.found && (!part.found || full.start > part.start):
		return "full", spanCover(full, paid)
	case part.found && (paid.found || (wages && !unpaid.found)):
		return "partial", part
	case unpaid.found && (wages || !purchase) && !first(clause, fullMarkers...).found && !first(clause, partialMarkers...).found:
		return "none", unpaid
	default:
		return "", hit{}
	}
}

func spanCover(a, b hit) hit {
	return hit{token: token{start: min(a.start, b.start), end: max(a.end, b.end), clause: a.clause}, found: true}
}

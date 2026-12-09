package verify

import (
	"strings"
	"unicode/utf8"
)

var apostrophes = strings.NewReplacer("‘", "'", "’", "'", "ʻ", "'", "ʼ", "'", "`", "'")

func normalize(text string) string {
	return strings.Join(strings.Fields(apostrophes.Replace(text)), " ")
}

// Citation accepts only a quote contained in the cited passage loaded for this request.
func Citation(passages map[string]string, provisionID, quote string) bool {
	passage, found := passages[provisionID]
	if !found || !utf8.ValidString(quote) || utf8.RuneCountInString(quote) < 10 {
		return false
	}
	normalized := normalize(quote)
	return normalized != "" && strings.Contains(normalize(passage), normalized)
}

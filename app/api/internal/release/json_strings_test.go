package release

import (
	"errors"
	"testing"
)

func TestJSONSurrogateEscapes(t *testing.T) {
	tests := []struct {
		name  string
		raw   string
		value string
	}{
		{"lone high", `{"text":"\uD83D"}`, ""},
		{"lone low", `{"text":"\uDE42"}`, ""},
		{"reversed pair", `{"text":"\uDE42\uD83D"}`, ""},
		{"high followed by ordinary character", `{"text":"\uD83D\u0041"}`, ""},
		{"surrogate in key", `{"\uD800":"value"}`, ""},
		{"valid escaped emoji", `{"text":"\ud83D\uDe42"}`, "🙂"},
		{"literal backslash", `{"text":"\\uD83D"}`, "\\uD83D"},
		{"escaped quote", `{"text":"\"\uD83D\uDE42"}`, "\"🙂"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			document, err := readJSON([]byte(test.raw))
			if test.value == "" {
				if !errors.Is(err, errUnpairedSurrogate) {
					t.Fatalf("expected unpaired surrogate rejection, got %v", err)
				}
				return
			}
			value, ok := document.(map[string]any)
			if err != nil || !ok || value["text"] != test.value {
				t.Fatalf("valid JSON string did not decode as expected: %v", err)
			}
		})
	}
}

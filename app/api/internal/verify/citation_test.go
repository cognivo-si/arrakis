package verify

import "testing"

func TestCitation(t *testing.T) {
	passages := map[string]string{
		"a": "O‘zbekcha matn bor. A🙂БВГДЕЖЗИ. ЙКЛМНОПРС.",
		"b": "A different loaded passage.",
	}
	for _, tc := range []struct {
		name, id, quote string
		want            bool
	}{
		{"near_miss", "a", "O‘zbekcha matm", false},
		{"other_loaded", "a", "different loaded", false},
		{"unloaded", "c", "O‘zbekcha matn bor", false},
		{"nine", "a", "ЙКЛМНОПРС", false},
		{"ten_with_emoji", "a", "A🙂БВГДЕЖЗИ", true},
		{"emoji_is_one", "a", "🙂БВГДЕЖЗИ", false},
		{"apostrophe", "a", "Oʼzbekcha matn", true},
		{"whitespace", "a", "\u00a0O‘zbekcha\t\n matn   bor. ", true},
		{"case", "a", "o‘zbekcha matn", false},
		{"decomposition", "a", "A\u0301🙂БВГДЕЖЗИ", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := Citation(passages, tc.id, tc.quote); got != tc.want {
				t.Fatalf("Citation = %v, want %v", got, tc.want)
			}
		})
	}
}

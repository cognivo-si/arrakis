package auth

import (
	"context"
	"strings"
	"testing"
)

func TestPasswordHash(t *testing.T) {
	h := newHasher(1)
	ctx := context.Background()
	encoded, err := h.hash(ctx, "correct horse battery")
	if err != nil || !strings.HasPrefix(encoded, "$argon2id$v=19$m=19456,t=2,p=1$") {
		t.Fatalf("hash = %q, %v", encoded, err)
	}
	if again, _ := h.hash(ctx, "correct horse battery"); again == encoded {
		t.Fatal("every hash must use a fresh salt")
	}
	if ok, err := h.verify(ctx, encoded, "correct horse battery"); !ok || err != nil {
		t.Fatal("the right password must verify")
	}
	if ok, err := h.verify(ctx, encoded, "correct horse batterY"); ok || err != nil {
		t.Fatal("a wrong password must not verify")
	}
	parts := strings.Split(encoded, "$")
	for _, tampered := range []string{
		strings.Replace(encoded, "m=19456", "m=4194304", 1),
		strings.Replace(encoded, "t=2", "t=1000", 1),
		strings.Replace(encoded, "argon2id", "argon2i", 1),
		"$argon2id$v=19$m=19456,t=2,p=1$" + parts[4],
		"plain text",
	} {
		if ok, err := h.verify(ctx, tampered, "correct horse battery"); ok || err == nil {
			t.Fatalf("hash %q must be refused", tampered)
		}
	}
}

func TestCodeMessage(t *testing.T) {
	for _, locale := range []string{"uz_latn", "uz_cyrl", "ru", "unknown"} {
		for _, purpose := range []string{PurposeSignUp, PurposeReset} {
			subject, body := codeMessage(locale, purpose, "042917")
			if !strings.HasPrefix(subject, "Huquqim AI: ") || !strings.Contains(body, ": 042917\n") || strings.Count(body, "042917") != 1 {
				t.Fatalf("%s/%s message = %q / %q", locale, purpose, subject, body)
			}
		}
	}
	if subject, _ := codeMessage("unknown", PurposeSignUp, "000000"); subject != "Huquqim AI: tasdiqlash kodi" {
		t.Fatal("an unknown page language must fall back to Uzbek Latin")
	}
}

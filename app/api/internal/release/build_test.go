package release

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// corpusRow derives a synthetic unreviewed row from a demo provision; the text is invented.
func corpusRow(t *testing.T, base []byte, id, text string) []byte {
	t.Helper()
	var row map[string]any
	if err := json.Unmarshal(base, &row); err != nil {
		t.Fatal(err)
	}
	row["provision_version_id"], row["source_text"], row["source_text_sha256"], row["reviewed"] =
		id, text, digest([]byte(text)), false
	out, err := json.Marshal(row)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestBuildRelated(t *testing.T) {
	provisions, err := os.ReadFile(filepath.Join(demoDir, provisionFile))
	if err != nil {
		t.Fatal(err)
	}
	first := jsonLines(provisions)[0]
	corpus := bytes.Join([][]byte{
		first, // already in the base release: skipped, not duplicated
		corpusRow(t, first, "test:related:1", "Namuna matn bir."),
		corpusRow(t, first, "test:related:2", "Namuna matn ikki."),
	}, []byte("\n"))
	corpusPath := filepath.Join(t.TempDir(), "provisions.jsonl")
	if err := os.WriteFile(corpusPath, append(corpus, '\n'), 0o600); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(t.TempDir(), "demo-draft-r2")
	if err := BuildRelated(demoDir, corpusPath, out, "demo-draft-r2", time.Date(2026, 12, 2, 0, 0, 0, 0, time.UTC)); err != nil {
		t.Fatal(err)
	}
	validator, err := NewValidator("../../../contracts")
	if err != nil {
		t.Fatal(err)
	}
	built, err := validator.Validate(out)
	if err != nil {
		t.Fatalf("built release must validate: %v", err)
	}
	related := 0
	for _, p := range built.provisions {
		if p.related {
			related++
		}
	}
	if built.manifest.ReleaseID != "demo-draft-r2" || related != 2 || len(built.provisions) != 5 || len(built.rules) != 3 {
		t.Fatalf("release = %s with %d provisions (%d related), %d rules", built.manifest.ReleaseID, len(built.provisions), related, len(built.rules))
	}
	source, err := os.ReadFile(filepath.Join(out, "SOURCE.md"))
	if err != nil || !strings.Contains(string(source), digest(append(corpus, '\n'))) || !strings.Contains(string(source), "except the 1 rows") {
		t.Fatal("SOURCE.md must record the corpus digest and the skipped rows")
	}
	if err := BuildRelated(demoDir, corpusPath, out, "demo-draft-r2", time.Now()); err == nil {
		t.Fatal("an existing release must not be overwritten")
	}

	duplicate := filepath.Join(t.TempDir(), "provisions.jsonl")
	row := corpusRow(t, first, "test:related:1", "Namuna matn bir.")
	if err := os.WriteFile(duplicate, append(append(append(row, '\n'), row...), '\n'), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := BuildRelated(demoDir, duplicate, filepath.Join(t.TempDir(), "out"), "x", time.Now()); err == nil {
		t.Fatal("a corpus with a repeated provision must be rejected")
	}
}

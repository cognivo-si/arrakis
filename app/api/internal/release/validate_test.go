package release

import (
	"bytes"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const (
	contractsDir = "../../../contracts"
	demoDir      = "../../../db/releases/demo-draft-r1"
	mlFixtureDir = "../../../contracts/fixtures/release"
	draft253     = "lexuz:-6257288:uz_latn:0:253"
)

func newValidator(t *testing.T) *Validator {
	t.Helper()
	v, err := NewValidator(contractsDir)
	if err != nil {
		t.Fatal(err)
	}
	return v
}

func validated(t *testing.T, v *Validator, dir string) *Release {
	t.Helper()
	r, err := v.Validate(dir)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestDemoRelease(t *testing.T) {
	r := validated(t, newValidator(t), demoDir)
	p, s, rules, channels := r.Counts()
	if p != 3 || s != 4 || rules != 3 || channels != 0 {
		t.Fatalf("demo counts: got %d provisions, %d spans, %d rules, %d channels", p, s, rules, channels)
	}
	wages, purchase, dismissal := r.rules[0], r.rules[1], r.rules[2]
	for _, rule := range r.rules {
		if rule.Status != "draft" || len(rule.Renderings) != 3 {
			t.Fatal("demo rules require draft renderings in all three locales")
		}
		for _, rendering := range rule.Renderings {
			if rendering.ReviewStatus != "draft" || !strings.HasPrefix(rendering.Text, "DRAFT") {
				t.Fatal("demo rendering is missing its draft marker")
			}
		}
	}
	if wages.ID != "W1" || !slices.Equal(wages.RequiredFacts, []string{"payment_month", "payment_year", "payment_status"}) ||
		len(wages.groups) != 1 || !slices.Equal(wages.groups[0], []string{draft253 + "#cp:0:401"}) {
		t.Fatal("wages evidence or clarification order changed")
	}
	purchaseID := "lexuz:-4704:uz_latn:0:13"
	if purchase.ID != "P1" || purchase.DateBasis != nil ||
		!slices.Equal(purchase.RequiredFacts, []string{"defect_reported", "days_after_purchase", "seller_type"}) ||
		len(purchase.groups) != 1 ||
		!slices.Equal(purchase.groups[0], []string{purchaseID + "#cp:0:164", purchaseID + "#cp:165:257"}) {
		t.Fatal("purchase evidence, date handling or clarification order changed")
	}
	var predicates []struct {
		Field string          `json:"field"`
		Op    string          `json:"op"`
		Value json.RawMessage `json:"value"`
	}
	mustDecode(t, purchase.Predicates, &predicates)
	if len(predicates) != 3 || predicates[1].Field != "days_after_purchase" ||
		predicates[1].Op != "known" || len(predicates[1].Value) != 0 {
		t.Fatal("purchase duration must only be known")
	}
	if dismissal.ID != "RISK-DISMISSAL" || dismissal.Risk != "professional_help" ||
		len(dismissal.groups) != 1 || !slices.Equal(dismissal.groups[0], []string{"lexuz:-6257288:uz_latn:0:153#cp:0:259"}) {
		t.Fatal("dismissal risk or evidence changed")
	}
}

func TestMLFixtureAdapter(t *testing.T) {
	r := validated(t, newValidator(t), mlFixtureDir)
	if len(r.rules) != 1 || len(r.spans) != 1 || len(r.provisions) != 2 || !r.provisions[1].related {
		t.Fatal("legacy fixture entities were not mapped")
	}
	rule := r.rules[0]
	if rule.ID != "fixture-R1" || rule.Revision != 1 || rule.Status != "draft" ||
		len(rule.Renderings) != 3 || len(rule.groups) != 1 ||
		!slices.Equal(rule.groups[0], []string{"fixture-P1-v1#cp:0:94"}) ||
		!slices.Equal(rule.RequiredFacts, []string{"seller_type", "purchase_date"}) {
		t.Fatal("legacy rule mapping or draft normalization is wrong")
	}
	for _, rendering := range rule.Renderings {
		if rendering.ClaimID != "fixture-C1" || rendering.ReviewStatus != "draft" || rendering.Revision != 1 {
			t.Fatal("legacy rendering did not become draft")
		}
	}
}

func TestValidateRejectsInvalidRelease(t *testing.T) {
	v := newValidator(t)
	tests := []struct {
		name, want string
		mutate     func(*testing.T, string)
	}{
		{"invalid manifest", "JSON Schema validation failed", func(t *testing.T, dir string) {
			editManifest(t, dir, func(m *manifestDoc) { m.Version = "2" })
		}},
		{"duplicate payload", "duplicate manifest payload", func(t *testing.T, dir string) {
			editManifest(t, dir, func(m *manifestDoc) { m.Files = append(m.Files, m.Files[0]) })
		}},
		{"payload hash", "payload SHA-256 mismatch", func(t *testing.T, dir string) {
			path := filepath.Join(dir, provisionFile)
			mustWrite(t, path, append(mustRead(t, path), ' '))
		}},
		{"row count", "row count mismatch", func(t *testing.T, dir string) {
			editManifest(t, dir, func(m *manifestDoc) { m.Files[0].Rows++ })
		}},
		{"unlisted file", "unlisted release file", func(t *testing.T, dir string) {
			mustWrite(t, filepath.Join(dir, "extra.jsonl"), []byte("{}\n"))
		}},
		{"invalid provision", provisionFile + ":1: JSON Schema validation failed", func(t *testing.T, dir string) {
			editRow(t, dir, provisionFile, 0, func(p *provision) { p.SourceLanguage = "invalid" })
		}},
		{"invalid related provision", relatedFile + ":1: JSON Schema validation failed", func(t *testing.T, dir string) {
			replacePayload(t, dir, relatedFile, []byte("{}\n"), 1)
		}},
		{"source hash", "source text SHA-256 mismatch", func(t *testing.T, dir string) {
			editRow(t, dir, provisionFile, 0, func(p *provision) { p.SourceText += " " })
		}},
		{"invalid UTF-8", "invalid UTF-8", func(t *testing.T, dir string) {
			raw := mustRead(t, filepath.Join(dir, provisionFile))
			raw[0] = 0xff
			replacePayload(t, dir, provisionFile, raw, 3)
		}},
		{"escaped NUL", "record contains a NUL character", func(t *testing.T, dir string) {
			editRow(t, dir, provisionFile, 0, func(p *provision) {
				p.SourceText += "\x00"
				p.SourceTextSHA256 = digest([]byte(p.SourceText))
			})
		}},
		{"invalid rule", ruleFile + ":1: JSON Schema validation failed", func(t *testing.T, dir string) {
			editRow(t, dir, ruleFile, 0, func(r *rule) { r.Journey = "unknown" })
		}},
		{"mixed claim revisions", "claim renderings must share one revision", func(t *testing.T, dir string) {
			editRow(t, dir, ruleFile, 0, func(r *rule) { r.Renderings[0].Revision = 2 })
		}},
		{"invalid channel", channelFile + ":1: JSON Schema validation failed", func(t *testing.T, dir string) {
			replacePayload(t, dir, channelFile, []byte("{}\n"), 1)
		}},
		{"missing evidence", "absent from this release", func(t *testing.T, dir string) {
			editRow(t, dir, ruleFile, 0, func(r *rule) { r.Evidence[0][0].ProvisionID = "fixture-P1-v1" })
		}},
		{"short quote", "at least 10 code points", func(t *testing.T, dir string) {
			editRow(t, dir, ruleFile, 0, func(r *rule) { r.Evidence[0][0].End = 9 })
		}},
		{"end out of bounds", "outside the provision's code-point bounds", func(t *testing.T, dir string) {
			editRow(t, dir, ruleFile, 0, func(r *rule) { r.Evidence[0][0].End = 100000 })
		}},
		{"related evidence", "related corpus provision cannot be cited", func(t *testing.T, dir string) {
			row := loadRow[provision](t, dir, provisionFile, 1)
			row.ID = "related-only"
			replacePayload(t, dir, relatedFile, jsonLine(t, row), 1)
			editRow(t, dir, ruleFile, 0, func(r *rule) { r.Evidence[0][0].ProvisionID = row.ID })
		}},
		{"approved rule with unreviewed text", "requires reviewed provisions and validity", func(t *testing.T, dir string) {
			editManifest(t, dir, func(m *manifestDoc) { m.Environment = "reviewed" })
			editRow(t, dir, ruleFile, 0, approveRule)
		}},
		{"approved rule with unreviewed validity", "requires reviewed provisions and validity", func(t *testing.T, dir string) {
			editManifest(t, dir, func(m *manifestDoc) { m.Environment = "reviewed" })
			editRow(t, dir, ruleFile, 0, approveRule)
			editRow(t, dir, provisionFile, 1, func(p *provision) { p.Reviewed = true })
		}},
		{"duplicate provision", "duplicate provision version ID", func(t *testing.T, dir string) {
			path := filepath.Join(dir, provisionFile)
			first := loadRow[provision](t, dir, provisionFile, 0)
			replacePayload(t, dir, provisionFile, append(mustRead(t, path), jsonLine(t, first)...), 4)
		}},
		{"duplicate rule revision", "duplicate rule ID and revision", func(t *testing.T, dir string) {
			editRow(t, dir, ruleFile, 1, func(r *rule) { r.ID = "W1" })
		}},
		{"two revisions of the same rule", "rule appears in more than one revision in this release", func(t *testing.T, dir string) {
			revised := loadRow[rule](t, dir, ruleFile, 0)
			revised.Revision = 2
			revised.PermittedClaimIDs = []string{"W1-second-notice"}
			for i := range revised.Renderings {
				revised.Renderings[i].ClaimID = "W1-second-notice"
			}
			original := mustRead(t, filepath.Join(dir, ruleFile))
			replacePayload(t, dir, ruleFile, append(original, jsonLine(t, revised)...), 4)
		}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			dir := copyRelease(t, demoDir)
			test.mutate(t, dir)
			_, err := v.Validate(dir)
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("validation = %v, want error containing %q", err, test.want)
			}
		})
	}
}

func TestRuleReviewGate(t *testing.T) {
	v := newValidator(t)
	dir := copyRelease(t, demoDir)
	editRow(t, dir, ruleFile, 0, approveRule)
	fixture := validated(t, v, dir)
	if fixture.rules[0].Status != "draft" || fixture.rules[0].Renderings[0].ReviewStatus != "draft" {
		t.Fatal("fixture must demote approved input")
	}

	editManifest(t, dir, func(m *manifestDoc) { m.Environment = "reviewed" })
	editRow(t, dir, provisionFile, 1, func(p *provision) {
		p.Reviewed = true
		p.ValidityReviewed = true
	})
	reviewed := validated(t, v, dir)
	if reviewed.rules[0].Status != "approved" || reviewed.rules[0].Renderings[0].ReviewStatus != "approved" {
		t.Fatal("approved rule and renderings should survive the reviewed gate")
	}
}

func approveRule(r *rule) {
	r.Status = "approved"
	for i := range r.Renderings {
		r.Renderings[i].ReviewStatus = "approved"
	}
}

func TestUnicodeCodePointOffsets(t *testing.T) {
	const text = "🙂 Oʻz o‘zi o’zi o'zi"
	const textSHA = "fc4d968641d6832fd5828f6a005a50967e7e37dd1bbbf06a3b0b34222341a6d7"
	for _, tt := range []struct {
		name       string
		start, end int
		quote, sha string
	}{
		{"emoji", 0, 1, "🙂", "d06f1525f791397809f9bc98682b5c13318eca4c3123433467fd4dffda44fd14"},
		{"modifier apostrophe", 2, 5, "Oʻz", "e125c23a015b17a08dc6bbd3dbcf3a1d823dc61f55b0482844338b7902d396c5"},
		{"left curly", 6, 10, "o‘zi", "093ba1f6ca16939ee1c1d3bfdc4b73f9c461b19c8543cb42aa106017166cfbfe"},
		{"right curly", 11, 15, "o’zi", "c5dcc573626cebbb77abdd3a1c24568f18b6c45961aa78ff13b350b30d693bf8"},
		{"straight", 16, 20, "o'zi", "48a877d2622d1c33cc91136c500cacb7bf6a0731a09bd64bb8db85d1e81b96d3"},
		{"full text", 0, 20, text, textSHA},
	} {
		t.Run(tt.name, func(t *testing.T) {
			quote, err := sliceCodePoints(text, tt.start, tt.end)
			if err != nil || quote != tt.quote || digest([]byte(quote)) != tt.sha {
				t.Fatal("code-point slice or raw quote digest differs from the offset fixture")
			}
		})
	}
	for _, offsets := range [][2]int{{-1, 1}, {2, 2}, {4, 3}, {0, 21}} {
		if _, err := sliceCodePoints(text, offsets[0], offsets[1]); err == nil {
			t.Errorf("offsets %v should fail", offsets)
		}
	}
	span, err := makeSpan(text, spanRef{ProvisionID: "example", Start: 0, End: 20})
	if err != nil || span.ID != "example#cp:0:20" || span.QuoteSHA256 != textSHA {
		t.Fatal("span identity or hash differs from the full-text fixture")
	}
}

func TestDemoProvisionProvenance(t *testing.T) {
	root := "../../../../huquqim-ai-data"
	if _, err := os.Stat(root); errors.Is(err, fs.ErrNotExist) {
		t.Skip("sibling corpus checkout is absent")
	} else if err != nil {
		t.Fatal(err)
	}
	const snapshot = "sha256-6a8afa345528c5bbbc1ad9b002b317b633942c461c6b9a319ace694bf28b8e8b"
	raw := mustRead(t, filepath.Join(root, "lexuz", "core", snapshot, provisionFile))
	if digest(raw) != "15e41077cfb27040b26150d7be41da635e083d4d6b40c196c1941941cae57df6" {
		t.Fatal("pinned corpus source SHA-256 mismatch")
	}
	rows := bytes.SplitAfter(raw, []byte("\n"))
	if len(rows) < 2164 {
		t.Fatal("pinned corpus source has too few lines")
	}
	want := bytes.Join([][]byte{rows[153], rows[253], rows[2163]}, nil)
	if !bytes.Equal(mustRead(t, filepath.Join(demoDir, provisionFile)), want) {
		t.Fatal("draft demo does not preserve the three exact source lines")
	}
}

type manifestDoc struct {
	manifest
	Version        string `json:"schema_version"`
	CorpusSnapshot string `json:"corpus_snapshot"`
}

func editManifest(t *testing.T, dir string, edit func(*manifestDoc)) {
	t.Helper()
	path := filepath.Join(dir, manifestFile)
	var m manifestDoc
	mustDecode(t, mustRead(t, path), &m)
	edit(&m)
	mustWrite(t, path, jsonLine(t, m))
}

func replacePayload(t *testing.T, dir, name string, raw []byte, rows int) {
	t.Helper()
	mustWrite(t, filepath.Join(dir, name), raw)
	editManifest(t, dir, func(m *manifestDoc) {
		for i := range m.Files {
			entry := &m.Files[i]
			if entry.Path == name {
				entry.Rows, entry.SHA256 = rows, digest(raw)
				return
			}
		}
		t.Fatal("test payload absent from manifest")
	})
}

func loadRow[T any](t *testing.T, dir, file string, index int) T {
	t.Helper()
	raw := mustRead(t, filepath.Join(dir, file))
	var row T
	mustDecode(t, bytes.Split(raw, []byte("\n"))[index], &row)
	return row
}

func editRow[T any](t *testing.T, dir, file string, index int, change func(*T)) {
	t.Helper()
	raw := mustRead(t, filepath.Join(dir, file))
	rows := bytes.SplitAfter(bytes.TrimSuffix(raw, []byte("\n")), []byte("\n"))
	row := loadRow[T](t, dir, file, index)
	change(&row)
	rows[index] = jsonLine(t, row)
	updated := bytes.Join(rows, nil)
	if !bytes.HasSuffix(updated, []byte("\n")) {
		updated = append(updated, '\n')
	}
	replacePayload(t, dir, file, updated, len(rows))
}

func copyRelease(t *testing.T, from string) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.CopyFS(dir, os.DirFS(from)); err != nil {
		t.Fatal(err)
	}
	return dir
}

func mustRead(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func mustWrite(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
}

func mustDecode(t *testing.T, raw []byte, dest any) {
	t.Helper()
	if err := json.Unmarshal(raw, dest); err != nil {
		t.Fatal(err)
	}
}

func jsonLine(t *testing.T, value any) []byte {
	t.Helper()
	raw, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	return append(raw, '\n')
}

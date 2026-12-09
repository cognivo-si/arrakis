package release

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

// Validate reads and validates a full release without connecting to the database.
func (v *Validator) Validate(dir string) (*Release, error) {
	raw, err := os.ReadFile(filepath.Join(dir, manifestFile))
	if err != nil {
		return nil, fmt.Errorf("read manifest: %w", err)
	}
	r := &Release{digest: digest(raw)}
	if err := decodeRecord(v.manifest, raw, &r.manifest); err != nil {
		return nil, fmt.Errorf("%s: %w", manifestFile, err)
	}

	files, err := readPayloads(dir, r.manifest.Files)
	if err != nil {
		return nil, err
	}
	provisions := make(map[string]provision)
	for _, name := range []string{provisionFile, relatedFile} {
		for i, raw := range files[name] {
			var p provision
			if err := decodeRecord(v.provision, raw, &p); err != nil {
				return nil, rowError(name, i, err)
			}
			p.related = name == relatedFile
			if err := validateProvision(p); err != nil {
				return nil, rowError(name, i, err)
			}
			if _, duplicate := provisions[p.ID]; duplicate {
				return nil, rowError(name, i, errors.New("duplicate provision version ID"))
			}
			provisions[p.ID] = p
			r.provisions = append(r.provisions, p)
		}
	}

	if err := v.readRules(r, files[ruleFile], provisions); err != nil {
		return nil, err
	}
	channelIDs := make(map[string]bool)
	for i, raw := range files[channelFile] {
		var c channel
		if err := decodeRecord(v.channel, raw, &c); err != nil {
			return nil, rowError(channelFile, i, err)
		}
		if channelIDs[c.ID] {
			return nil, rowError(channelFile, i, errors.New("duplicate channel ID"))
		}
		channelIDs[c.ID] = true
		r.channels = append(r.channels, c)
	}
	return r, nil
}

func readPayloads(dir string, entries []payload) (map[string][][]byte, error) {
	listed := make(map[string]bool)
	for _, entry := range entries {
		if listed[entry.Path] {
			return nil, fmt.Errorf("duplicate manifest payload %s", entry.Path)
		}
		listed[entry.Path] = true
	}
	for _, name := range []string{provisionFile, ruleFile, channelFile} {
		if !listed[name] {
			return nil, fmt.Errorf("manifest is missing %s", name)
		}
	}

	actual, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("read release directory: %w", err)
	}
	for _, entry := range actual {
		name := entry.Name()
		// SOURCE.md is optional provenance metadata, outside the v1 payload format.
		if name != manifestFile && name != "SOURCE.md" && !listed[name] {
			return nil, fmt.Errorf("unlisted release file %q", name)
		}
		if !entry.Type().IsRegular() {
			return nil, fmt.Errorf("release entry %q is not a regular file", name)
		}
	}

	files := make(map[string][][]byte)
	for _, entry := range entries {
		raw, err := os.ReadFile(filepath.Join(dir, entry.Path))
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", entry.Path, err)
		}
		if digest(raw) != entry.SHA256 {
			return nil, fmt.Errorf("%s: payload SHA-256 mismatch", entry.Path)
		}
		if !utf8.Valid(raw) {
			return nil, fmt.Errorf("%s: invalid UTF-8", entry.Path)
		}
		var rows [][]byte
		if len(raw) != 0 {
			lines := bytes.TrimSuffix(raw, []byte("\n"))
			rows = bytes.Split(lines, []byte("\n"))
		}
		if len(rows) != entry.Rows {
			return nil, fmt.Errorf("%s: row count mismatch", entry.Path)
		}
		files[entry.Path] = rows
	}
	return files, nil
}

func readJSON(raw []byte) (any, error) {
	if !utf8.Valid(raw) {
		return nil, errors.New("invalid UTF-8")
	}
	if err := checkSurrogateEscapes(raw); err != nil {
		return nil, err
	}
	value, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		return nil, errors.New("invalid JSON")
	}
	if containsNUL(value) {
		return nil, errors.New("record contains a NUL character")
	}
	return value, nil
}

func containsNUL(value any) bool {
	switch value := value.(type) {
	case string:
		return strings.ContainsRune(value, 0)
	case []any:
		return slices.ContainsFunc(value, containsNUL)
	case map[string]any:
		for key, element := range value {
			if strings.ContainsRune(key, 0) || containsNUL(element) {
				return true
			}
		}
	}
	return false
}

func decodeRecord(schema *jsonschema.Schema, raw []byte, dest any) error {
	value, err := readJSON(raw)
	if err != nil {
		return err
	}
	return decodeValidated(schema, value, raw, dest)
}

func decodeValidated(schema *jsonschema.Schema, value any, raw []byte, dest any) error {
	if err := schema.Validate(value); err != nil {
		// Library errors may include values from the row.
		return errors.New("JSON Schema validation failed")
	}
	if err := json.Unmarshal(raw, dest); err != nil {
		return errors.New("record field cannot be decoded")
	}
	return nil
}

func rowError(name string, index int, err error) error {
	return fmt.Errorf("%s:%d: %w", name, index+1, err)
}

func validateProvision(p provision) error {
	if digest([]byte(p.SourceText)) != p.SourceTextSHA256 {
		return errors.New("source text SHA-256 mismatch")
	}
	if p.related && p.Reviewed {
		return errors.New("related provision must be unreviewed")
	}
	for _, date := range []*string{p.ValidFrom, p.ValidUntilExclusive} {
		if date != nil {
			if _, err := time.Parse(time.DateOnly, *date); err != nil {
				return errors.New("invalid provision validity date")
			}
		}
	}
	if p.ValidFrom != nil && p.ValidUntilExclusive != nil && *p.ValidFrom >= *p.ValidUntilExclusive {
		return errors.New("invalid provision validity interval")
	}
	return nil
}

func (v *Validator) readRules(release *Release, rows [][]byte, provisions map[string]provision) error {
	type claimKey struct{ claim, locale string }
	ruleRevisions := make(map[string]int)
	claimIDs := make(map[claimKey]bool)
	claimRevisions := make(map[string]int)
	spanIDs := make(map[string]bool)

	for i, raw := range rows {
		fixture := release.manifest.Environment == "fixture"
		r, err := v.decodeRule(raw, fixture)
		if err != nil {
			return rowError(ruleFile, i, err)
		}
		if previous, exists := ruleRevisions[r.ID]; exists {
			if previous == r.Revision {
				return rowError(ruleFile, i, errors.New("duplicate rule ID and revision"))
			}
			return rowError(ruleFile, i, errors.New("rule appears in more than one revision in this release"))
		}
		ruleRevisions[r.ID] = r.Revision
		for j := range r.Renderings {
			item := &r.Renderings[j]
			if item.Revision == 0 {
				item.Revision = 1
			}
			if previous, exists := claimRevisions[item.ClaimID]; exists && previous != item.Revision {
				return rowError(ruleFile, i, errors.New("claim renderings must share one revision in a release"))
			}
			claimRevisions[item.ClaimID] = item.Revision
			if fixture {
				item.ReviewStatus = "draft"
			}
			key := claimKey{item.ClaimID, item.Locale}
			if claimIDs[key] {
				return rowError(ruleFile, i, errors.New("duplicate claim ID and locale"))
			}
			claimIDs[key] = true
			if !slices.Contains(r.PermittedClaimIDs, item.ClaimID) || !slices.Contains(r.Locales, item.Locale) {
				return rowError(ruleFile, i, errors.New("unexpected claim rendering or locale"))
			}
			if r.Status == "approved" && item.ReviewStatus != "approved" {
				return rowError(ruleFile, i, errors.New("approved rule requires approved claim renderings"))
			}
		}
		if len(r.Renderings) != len(r.PermittedClaimIDs)*len(r.Locales) {
			return rowError(ruleFile, i, errors.New("missing claim rendering"))
		}
		for _, group := range r.Evidence {
			var ids []string
			for _, ref := range group {
				p, ok := provisions[ref.ProvisionID]
				if !ok {
					return rowError(ruleFile, i, errors.New("evidence provision is absent from this release"))
				}
				if p.related {
					return rowError(ruleFile, i, errors.New("related corpus provision cannot be cited"))
				}
				if r.Status == "approved" && (!p.Reviewed || !p.ValidityReviewed) {
					return rowError(ruleFile, i, errors.New("approved rule requires reviewed provisions and validity"))
				}
				s, err := makeSpan(p.SourceText, ref)
				if err != nil {
					return rowError(ruleFile, i, err)
				}
				ids = append(ids, s.ID)
				if !spanIDs[s.ID] {
					spanIDs[s.ID] = true
					release.spans = append(release.spans, s)
				}
			}
			r.groups = append(r.groups, ids)
		}
		release.rules = append(release.rules, r)
	}
	return nil
}

func (v *Validator) decodeRule(raw []byte, fixture bool) (rule, error) {
	value, err := readJSON(raw)
	if err != nil {
		return rule{}, err
	}
	fields, _ := value.(map[string]any)
	if _, legacy := fields["claim_text"]; legacy {
		if !fixture {
			return rule{}, errors.New("legacy ML rules are only accepted in fixture releases")
		}
		var src fixtureRule
		if err := decodeValidated(v.legacy, value, raw, &src); err != nil {
			return rule{}, err
		}
		r := adaptFixture(src)
		return r, validateRuleFacts(r, true)
	}
	var r rule
	if err := decodeValidated(v.rule, value, raw, &r); err != nil {
		return rule{}, err
	}
	if fixture {
		r.Status = "draft"
	}
	return r, validateRuleFacts(r, false)
}

func makeSpan(text string, ref spanRef) (span, error) {
	quote, err := sliceCodePoints(text, ref.Start, ref.End)
	if err != nil {
		return span{}, err
	}
	if ref.End-ref.Start < 10 {
		return span{}, errors.New("evidence quote must contain at least 10 code points")
	}
	return span{
		spanRef: ref, ID: fmt.Sprintf("%s#cp:%d:%d", ref.ProvisionID, ref.Start, ref.End),
		Quote: quote, QuoteSHA256: digest([]byte(quote)),
	}, nil
}

func sliceCodePoints(text string, start, end int) (string, error) {
	points := []rune(text)
	if start < 0 || start >= end || end > len(points) {
		return "", errors.New("evidence offsets are outside the provision's code-point bounds")
	}
	return string(points[start:end]), nil
}

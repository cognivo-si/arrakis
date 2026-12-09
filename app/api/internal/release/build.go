package release

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// BuildRelated writes a new release that keeps the base release's reviewed payloads and adds every
// corpus row the base does not already carry as unreviewed related corpus. Corpus rows keep their
// original bytes so their source_text_sha256 values stay checkable.
func BuildRelated(baseDir, corpusPath, outDir, releaseID string, createdAt time.Time) error {
	if entries, err := os.ReadDir(outDir); err == nil && len(entries) > 0 {
		return errors.New("output directory is not empty")
	}
	raw, err := os.ReadFile(filepath.Join(baseDir, manifestFile))
	if err != nil {
		return fmt.Errorf("read base manifest: %w", err)
	}
	var base map[string]any
	if err := json.Unmarshal(raw, &base); err != nil {
		return fmt.Errorf("decode base manifest: %w", err)
	}
	payloads := make(map[string][]byte)
	for _, name := range []string{provisionFile, ruleFile, channelFile} {
		if payloads[name], err = os.ReadFile(filepath.Join(baseDir, name)); err != nil {
			return fmt.Errorf("read base %s: %w", name, err)
		}
	}
	known := make(map[string]bool)
	for _, row := range jsonLines(payloads[provisionFile]) {
		id, err := provisionID(row)
		if err != nil {
			return fmt.Errorf("base %s: %w", provisionFile, err)
		}
		known[id] = true
	}
	corpus, err := os.ReadFile(corpusPath)
	if err != nil {
		return fmt.Errorf("read corpus: %w", err)
	}
	var related bytes.Buffer
	seen := make(map[string]bool)
	skipped := 0
	for i, row := range jsonLines(corpus) {
		id, err := provisionID(row)
		if err != nil {
			return fmt.Errorf("corpus row %d: %w", i+1, err)
		}
		if seen[id] {
			return fmt.Errorf("corpus row %d: duplicate provision version ID", i+1)
		}
		seen[id] = true
		if known[id] {
			skipped++
			continue
		}
		related.Write(row)
		related.WriteByte('\n')
	}
	payloads[relatedFile] = related.Bytes()
	payloads["SOURCE.md"] = fmt.Appendf(nil, "# Related corpus provenance\n\n`%s` holds the rows of `%s` (SHA-256 `%s`) "+
		"in their original bytes, except the %d rows already in `%s`. Related rows are unreviewed and can never be cited by a rule.\n",
		relatedFile, filepath.Base(corpusPath), digest(corpus), skipped, provisionFile)

	files := make([]payload, 0, 4)
	for _, name := range []string{provisionFile, ruleFile, channelFile, relatedFile} {
		files = append(files, payload{Path: name, Rows: len(jsonLines(payloads[name])), SHA256: digest(payloads[name])})
	}
	base["release_id"], base["created_at"], base["files"] = releaseID, createdAt.UTC().Format(time.RFC3339), files
	manifest, err := json.MarshalIndent(base, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	payloads[manifestFile] = append(manifest, '\n')
	for name, body := range payloads {
		if err := os.WriteFile(filepath.Join(outDir, name), body, 0o644); err != nil {
			return err
		}
	}
	return nil
}

// jsonLines splits a JSON Lines payload the same way Validate does.
func jsonLines(raw []byte) [][]byte {
	if len(raw) == 0 {
		return nil
	}
	return bytes.Split(bytes.TrimSuffix(raw, []byte("\n")), []byte("\n"))
}

func provisionID(row []byte) (string, error) {
	var p struct {
		ID string `json:"provision_version_id"`
	}
	if err := json.Unmarshal(row, &p); err != nil || p.ID == "" {
		return "", errors.New("row has no provision_version_id")
	}
	return p.ID, nil
}

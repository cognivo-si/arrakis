package contracts_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const contractsDir = "../../../contracts"

type vendoredFile struct {
	path     string
	upstream string
	commit   string
	sha256   string
}

func readFile(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func TestReleaseFixtureHashes(t *testing.T) {
	const manifestName = "manifest.json"
	dir := filepath.Join(contractsDir, "fixtures", "release")
	var manifest struct {
		Files []struct {
			Path   string `json:"path"`
			SHA256 string `json:"sha256"`
		} `json:"files"`
	}
	if err := json.Unmarshal(readFile(t, filepath.Join(dir, manifestName)), &manifest); err != nil {
		t.Fatalf("parse release manifest: %v", err)
	}
	if len(manifest.Files) == 0 {
		t.Fatal("release manifest has no payload entries")
	}

	listed := make(map[string]bool, len(manifest.Files))
	for _, file := range manifest.Files {
		if !filepath.IsLocal(file.Path) || filepath.Base(file.Path) != file.Path || file.Path == manifestName {
			t.Fatalf("invalid release payload path %q", file.Path)
		}
		if listed[file.Path] {
			t.Fatalf("duplicate release payload %q", file.Path)
		}
		listed[file.Path] = true
		t.Run(file.Path, func(t *testing.T) {
			digest := sha256.Sum256(readFile(t, filepath.Join(dir, file.Path)))
			if got := hex.EncodeToString(digest[:]); got != file.SHA256 {
				t.Errorf("SHA-256 = %s, want %s", got, file.SHA256)
			}
		})
	}

	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if entry.Name() != manifestName && !listed[entry.Name()] {
			t.Errorf("release entry %q is missing from the manifest", entry.Name())
		}
	}
}

func TestVendoredHashesRejectsChanges(t *testing.T) {
	t.Run("changed_schema", func(t *testing.T) {
		dir := copyVendoredFiles(t)
		path := filepath.Join(dir, "provision.schema.json")
		data := readFile(t, path)
		data[0] ^= 1
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
		const want = "provision.schema.json: SHA-256 mismatch"
		if err := verifyVendoredHashes(dir); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("verifyVendoredHashes: got %v, want %q", err, want)
		}
	})

	t.Run("unlisted_file", func(t *testing.T) {
		dir := copyVendoredFiles(t)
		path := filepath.Join(dir, "fixtures", "release", "unlisted.jsonl")
		if err := os.WriteFile(path, []byte("{}\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		const want = `vendored file "fixtures/release/unlisted.jsonl" is missing from SOURCE.md`
		if err := verifyVendoredHashes(dir); err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("verifyVendoredHashes: got %v, want %q", err, want)
		}
	})
}

func TestVendoredHashes(t *testing.T) {
	if err := verifyVendoredHashes(contractsDir); err != nil {
		t.Fatal(err)
	}
}

func verifyVendoredHashes(dir string) error {
	tree := os.DirFS(dir)
	files, err := readVendoredFiles(tree)
	if err != nil {
		return err
	}
	for _, file := range files {
		data, err := fs.ReadFile(tree, file.path)
		if err != nil {
			return err
		}
		digest := sha256.Sum256(data)
		if got := hex.EncodeToString(digest[:]); got != file.sha256 {
			return fmt.Errorf("%s: SHA-256 mismatch: got %s, want %s", file.path, got, file.sha256)
		}
	}
	return nil
}

func copyVendoredFiles(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.CopyFS(dir, os.DirFS(contractsDir)); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestVendoredSource(t *testing.T) {
	mlRepo, explicit := os.LookupEnv("ML_REPO")
	if !explicit {
		mlRepo = "../../../../huquqim-ai"
	} else if !filepath.IsAbs(mlRepo) {
		t.Fatal("ML_REPO must be an absolute path")
	}
	if _, err := os.Stat(mlRepo); err != nil {
		if !explicit && errors.Is(err, fs.ErrNotExist) {
			t.Skip("sibling ML checkout is absent")
		}
		t.Fatal(err)
	}

	files, err := readVendoredFiles(os.DirFS(contractsDir))
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		t.Run(file.path, func(t *testing.T) {
			// Use stdout alone and preserve the Git blob bytes, including an empty file.
			ref := file.commit + ":" + file.upstream
			original, err := exec.Command("git", "-C", mlRepo, "show", ref).Output()
			if exitErr, ok := errors.AsType[*exec.ExitError](err); ok {
				t.Fatalf("read ML source %s: %s", file.upstream, exitErr.Stderr)
			}
			if err != nil {
				t.Fatal(err)
			}
			local := readFile(t, filepath.Join(contractsDir, filepath.FromSlash(file.path)))
			if !bytes.Equal(local, original) {
				t.Errorf("vendored file differs from %s", ref)
			}
		})
	}
}

func readVendoredFiles(tree fs.FS) ([]vendoredFile, error) {
	source, err := fs.ReadFile(tree, "SOURCE.md")
	if err != nil {
		return nil, err
	}
	var files []vendoredFile
	listed := make(map[string]bool)
	for _, line := range strings.Split(string(source), "\n") {
		if !strings.HasPrefix(line, "| `") {
			continue
		}
		fields := strings.Split(strings.Trim(line, "|"), "|")
		if len(fields) != 4 {
			return nil, fmt.Errorf("invalid source mapping: %s", line)
		}
		for i, field := range fields {
			fields[i] = strings.Trim(strings.TrimSpace(field), "`")
		}
		path, ok := strings.CutPrefix(fields[0], "contracts/")
		if !ok || !fs.ValidPath(path) || path == "." || path == "SOURCE.md" || listed[path] {
			return nil, fmt.Errorf("invalid or duplicate vendored path: %s", fields[0])
		}
		upstream, commit := fields[1], fields[2]
		if _, err := hex.DecodeString(commit); len(commit) != 40 || err != nil || !fs.ValidPath(upstream) {
			return nil, fmt.Errorf("invalid ML source: %s", line)
		}
		digest := fields[3]
		if decoded, err := hex.DecodeString(digest); err != nil || len(decoded) != sha256.Size {
			return nil, fmt.Errorf("invalid SHA-256 for %s: %q", path, digest)
		}
		files = append(files, vendoredFile{path: path, upstream: upstream, commit: commit, sha256: digest})
		listed[path] = true
	}
	if len(files) == 0 {
		return nil, errors.New("SOURCE.md has no vendored source mappings")
	}
	err = fs.WalkDir(tree, ".", func(path string, entry fs.DirEntry, err error) error {
		if err == nil && !entry.IsDir() && path != "SOURCE.md" && !listed[path] {
			return fmt.Errorf("vendored file %q is missing from SOURCE.md", path)
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	return files, nil
}

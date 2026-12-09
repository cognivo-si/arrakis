package release

import (
	"bytes"
	"embed"
	"fmt"
	"os"
	"path/filepath"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

//go:embed schemas/*.schema.json
var ownedSchemas embed.FS

// Validator loads the pinned wire schemas and the Go-owned release schemas.
type Validator struct {
	manifest, provision, rule, legacy, channel *jsonschema.Schema
}

// NewValidator loads the vendored manifest and provision contracts from contractsDir.
func NewValidator(contractsDir string) (*Validator, error) {
	compiler := jsonschema.NewCompiler()
	compiler.AssertFormat()
	for _, name := range []string{"release_manifest", "provision", "rule", "channel"} {
		file := name + ".schema.json"
		read := os.ReadFile
		path := filepath.Join(contractsDir, file)
		if name == "rule" || name == "channel" {
			read, path = ownedSchemas.ReadFile, "schemas/"+file
		}
		raw, err := read(path)
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", file, err)
		}
		doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
		if err != nil {
			return nil, fmt.Errorf("parse %s: %w", file, err)
		}
		if err := compiler.AddResource(file, doc); err != nil {
			return nil, fmt.Errorf("register %s: %w", file, err)
		}
	}

	var schemas Validator
	for _, entry := range []struct {
		location string
		target   **jsonschema.Schema
	}{
		{"release_manifest.schema.json", &schemas.manifest},
		{"provision.schema.json", &schemas.provision},
		{"rule.schema.json", &schemas.rule},
		{"rule.schema.json#/definitions/mlFixtureV1", &schemas.legacy},
		{"channel.schema.json", &schemas.channel},
	} {
		schema, err := compiler.Compile(entry.location)
		if err != nil {
			return nil, fmt.Errorf("compile %s: %w", entry.location, err)
		}
		*entry.target = schema
	}
	return &schemas, nil
}

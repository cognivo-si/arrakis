package wire

import (
	"bytes"
	"errors"
	"io/fs"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

func Compile(raw []byte, name, fragment string) (*jsonschema.Schema, error) {
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	c := jsonschema.NewCompiler()
	c.AssertFormat()
	if err := c.AddResource(name, doc); err != nil {
		return nil, err
	}
	return c.Compile(name + fragment)
}

func Load(from fs.FS, path string) (*jsonschema.Schema, error) {
	data, err := fs.ReadFile(from, path)
	if err != nil {
		return nil, err
	}
	return Compile(data, path, "")
}

func Match(schema *jsonschema.Schema, decoded any) error {
	if err := schema.Validate(decoded); err != nil {
		return errors.New("schema validation failed")
	}
	return nil
}

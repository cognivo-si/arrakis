package httpapi

import (
	"embed"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/sunnakh/huquqim-app/api/internal/wire"
)

//go:embed schemas/*.schema.json
var contractFiles embed.FS

type Schemas struct{ Request, Response, State *jsonschema.Schema }

func LoadSchemas() (Schemas, error) {
	var result Schemas
	for _, item := range []struct {
		path   string
		target **jsonschema.Schema
	}{
		{"schemas/guide_request.schema.json", &result.Request},
		{"schemas/guide_response.schema.json", &result.Response},
		{"schemas/state_token.schema.json", &result.State},
	} {
		schema, err := wire.Load(contractFiles, item.path)
		if err != nil {
			return Schemas{}, err
		}
		*item.target = schema
	}
	return result, nil
}

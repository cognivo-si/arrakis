// Package generate calls the private ML Generate endpoint and returns its untrusted output.
package generate

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"slices"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/release"
	"github.com/sunnakh/huquqim-app/api/internal/wire"
)

// MaxPassageText is the contract's limit on one passage, in Unicode code points.
const MaxPassageText = 6000

var domains = []string{"purchase", "wages", "employment", "housing", "family", "education", "benefits",
	"administrative", "business", "criminal", "migration", "other"}

type In struct {
	RequestID, ReleaseID, Question, Locale, Domain string
	History                                        []engine.HistoryTurn
	Passages                                       []engine.Passage
}

type Generator interface {
	Generate(context.Context, In) (engine.Generated, error)
}

type wireTurn struct {
	Role string `json:"role"`
	Text string `json:"text"`
}

type wirePassage struct {
	ID       string `json:"provision_version_id"`
	ActTitle string `json:"act_title"`
	Locator  string `json:"locator"`
	Language string `json:"source_language"`
	Text     string `json:"text"`
}

type WireRequest struct {
	RequestID string        `json:"request_id"`
	ReleaseID string        `json:"release_id"`
	Question  string        `json:"question"`
	History   []wireTurn    `json:"history"`
	Locale    string        `json:"locale"`
	Facts     []any         `json:"facts"`
	Domain    string        `json:"domain"`
	Passages  []wirePassage `json:"passages"`
}

type WireCitation struct {
	ProvisionID string `json:"provision_version_id"`
	Quote       string `json:"quote"`
}

type WireClaim struct {
	Text      string         `json:"text"`
	Citations []WireCitation `json:"citations"`
}

type WireResponse struct {
	RequestID     string      `json:"request_id"`
	ModelRevision string      `json:"model_revision"`
	Abstain       bool        `json:"abstain"`
	Claims        []WireClaim `json:"claims"`
	FollowUp      *string     `json:"follow_up_question"`
	RiskFlags     []string    `json:"risk_flags"`
}

type Client struct {
	url, bearer                   string
	timeout                       time.Duration
	http                          *http.Client
	requestSchema, responseSchema *jsonschema.Schema
}

func LoadSchemas(path string) (*jsonschema.Schema, *jsonschema.Schema, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	request, err := wire.Compile(raw, "generate.schema.json", "#/definitions/GenerateRequest")
	if err != nil {
		return nil, nil, err
	}
	response, err := wire.Compile(raw, "generate.schema.json", "#/definitions/GenerateResponse")
	return request, response, err
}

func New(url, bearer, schemaPath string, timeout time.Duration, client *http.Client) (*Client, error) {
	req, res, err := LoadSchemas(schemaPath)
	if err != nil {
		return nil, err
	}
	transport := http.DefaultTransport
	if client != nil && client.Transport != nil {
		transport = client.Transport
	}
	httpClient := &http.Client{Transport: transport, CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
		return http.ErrUseLastResponse
	}}
	return &Client{url: url, bearer: bearer, timeout: timeout, http: httpClient, requestSchema: req, responseSchema: res}, nil
}

// Request builds the contract payload; passages must already be trimmed with FitPassages.
func Request(in In) WireRequest {
	domain := in.Domain
	if !slices.Contains(domains, domain) {
		domain = "other"
	}
	out := WireRequest{RequestID: in.RequestID, ReleaseID: in.ReleaseID, Question: in.Question, History: []wireTurn{},
		Locale: in.Locale, Facts: []any{}, Domain: domain, Passages: []wirePassage{}}
	for _, turn := range in.History {
		out.History = append(out.History, wireTurn{turn.Role, turn.Text})
	}
	for _, p := range in.Passages {
		out.Passages = append(out.Passages, wirePassage{p.ID, p.ActTitle, p.Locator, p.Language, p.Text})
	}
	return out
}

// FitPassages applies the contract limits so verification checks exactly the text the model saw.
func FitPassages(passages []engine.Passage) []engine.Passage {
	out := slices.Clone(passages[:min(len(passages), engine.MaxPassages)])
	for i := range out {
		if runes := []rune(out[i].Text); len(runes) > MaxPassageText {
			out[i].Text = string(runes[:MaxPassageText])
		}
	}
	return out
}

func (c *Client) Generate(ctx context.Context, in In) (engine.Generated, error) {
	payload, err := json.Marshal(Request(in))
	if err != nil || !validWire(c.requestSchema, payload) {
		return engine.Generated{}, errors.New("invalid Generate request")
	}
	bounded, cancel := context.WithTimeout(ctx, c.timeout)
	defer cancel()
	req, err := http.NewRequestWithContext(bounded, http.MethodPost, c.url, bytes.NewReader(payload))
	if err != nil {
		return engine.Generated{}, errors.New("invalid Generate endpoint")
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.bearer)
	resp, err := c.http.Do(req)
	if err != nil {
		return engine.Generated{}, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return engine.Generated{}, errors.New("Generate returned non-2xx")
	}
	const limit = 256 * 1024
	raw, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return engine.Generated{}, err
	}
	var message WireResponse
	if len(raw) > limit || !validWire(c.responseSchema, raw) || json.Unmarshal(raw, &message) != nil ||
		message.RequestID != in.RequestID {
		return engine.Generated{}, errors.New("invalid Generate response")
	}
	return Decode(message), nil
}

// Decode converts a validated response into the engine's untrusted output type.
func Decode(message WireResponse) engine.Generated {
	out := engine.Generated{Abstain: message.Abstain, FollowUp: message.FollowUp, RiskFlags: message.RiskFlags}
	for _, claim := range message.Claims {
		g := engine.GeneratedClaim{Text: claim.Text}
		for _, cite := range claim.Citations {
			g.Citations = append(g.Citations, engine.GeneratedCitation{ProvisionID: cite.ProvisionID, Quote: cite.Quote})
		}
		out.Claims = append(out.Claims, g)
	}
	return out
}

func validWire(schema *jsonschema.Schema, raw []byte) bool {
	doc, err := release.DecodeJSON(raw)
	return err == nil && wire.Match(schema, doc) == nil
}

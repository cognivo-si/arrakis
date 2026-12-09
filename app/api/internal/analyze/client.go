package analyze

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/release"
	"github.com/sunnakh/huquqim-app/api/internal/wire"
)

const Deadline = 800 * time.Millisecond

type In struct {
	RequestID, ReleaseID, Question, Locale string
	Case                                   engine.Case
}

type Analyzer interface {
	Analyze(context.Context, In) (engine.Proposals, error)
}

type WireFact struct {
	Field string          `json:"field"`
	Value json.RawMessage `json:"value"`
}

type WireRequest struct {
	RequestID string     `json:"request_id"`
	ReleaseID string     `json:"release_id"`
	Question  string     `json:"question"`
	Locale    string     `json:"locale"`
	Facts     []WireFact `json:"facts"`
}

type Mention struct {
	WireFact
	Start int `json:"start"`
	End   int `json:"end"`
}

type WireResponse struct {
	RequestID         string      `json:"request_id"`
	ReleaseID         string      `json:"release_id"`
	RetrievalRevision string      `json:"retrieval_revision"`
	Journey           string      `json:"journey"`
	Mentions          []Mention   `json:"mentions"`
	Candidates        []Candidate `json:"candidates"`
	Domain            string      `json:"domain"`
}

type Candidate struct {
	ProvisionID string  `json:"provision_version_id"`
	Score       float64 `json:"score"`
}

type V1Client struct {
	url, bearer                   string
	http                          *http.Client
	requestSchema, responseSchema *jsonschema.Schema
}

func LoadV1Schemas(path string) (*jsonschema.Schema, *jsonschema.Schema, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	request, err := wire.Compile(raw, "analyze.schema.json", "#/definitions/AnalyzeRequest")
	if err != nil {
		return nil, nil, err
	}
	response, err := wire.Compile(raw, "analyze.schema.json", "#/definitions/AnalyzeResponse")
	return request, response, err
}

func NewV1(url, bearer, schemaPath string, client *http.Client) (*V1Client, error) {
	req, res, err := LoadV1Schemas(schemaPath)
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
	return &V1Client{url: url, bearer: bearer, http: httpClient, requestSchema: req, responseSchema: res}, nil
}

func (c *V1Client) Analyze(ctx context.Context, in In) (engine.Proposals, error) {
	payload, err := json.Marshal(WireRequest{in.RequestID, in.ReleaseID, in.Question, in.Locale, v1Facts(in.Case)})
	if err != nil || !validWire(c.requestSchema, payload) {
		return engine.Proposals{}, errors.New("invalid Analyze request")
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.url, bytes.NewReader(payload))
	if err != nil {
		return engine.Proposals{}, errors.New("invalid Analyze endpoint")
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+c.bearer)
	resp, err := c.http.Do(req)
	if err != nil {
		return engine.Proposals{}, err
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return engine.Proposals{}, errors.New("Analyze returned non-2xx")
	}
	const limit = 64 * 1024
	raw, err := io.ReadAll(io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return engine.Proposals{}, err
	}
	var message WireResponse
	if len(raw) > limit || !validWire(c.responseSchema, raw) || json.Unmarshal(raw, &message) != nil ||
		message.RequestID != in.RequestID || message.ReleaseID != in.ReleaseID {
		return engine.Proposals{}, errors.New("invalid Analyze response")
	}
	result := engine.Proposals{Journey: message.Journey, Domain: message.Domain}
	if result.Journey == "other" {
		result.Journey, result.Other = "", true
	}
	result.Candidates = rankedCandidates(message.Candidates)
	points := utf8.RuneCountInString(in.Question)
	for _, mention := range message.Mentions {
		if mention.Start < 0 || mention.Start >= mention.End || mention.End > points {
			return engine.Proposals{}, errors.New("invalid Analyze mention span")
		}
		p := engine.Proposal{Field: mention.Field, Value: mention.Value, Start: mention.Start, End: mention.End, Source: "analyze"}
		switch mention.Field {
		case "payment_status", "seller_type", "defect_reported":
			result.Facts = append(result.Facts, p)
		case "payment_period":
			var period string
			if json.Unmarshal(mention.Value, &period) != nil {
				continue
			}
			year, month, ok := strings.Cut(period, "-")
			y, ye := strconv.Atoi(year)
			m, me := strconv.Atoi(month)
			if !ok || ye != nil || me != nil || y < 1000 || y > 9999 || m < 1 || m > 12 {
				continue
			}
			p.Field, p.Value = "payment_year", json.RawMessage(strconv.Itoa(y))
			result.Facts = append(result.Facts, p)
			p.Field, p.Value = "payment_month", json.RawMessage(strconv.Itoa(m))
			result.Facts = append(result.Facts, p)
		}
	}
	return result, nil
}

// rankedCandidates orders retrieval hits by score and drops duplicate provisions.
func rankedCandidates(items []Candidate) []string {
	sorted := slices.Clone(items)
	slices.SortStableFunc(sorted, func(a, b Candidate) int { return cmp.Compare(b.Score, a.Score) })
	ids := []string{}
	for _, item := range sorted {
		if item.ProvisionID != "" && !slices.Contains(ids, item.ProvisionID) {
			ids = append(ids, item.ProvisionID)
		}
	}
	return ids
}

func validWire(schema *jsonschema.Schema, raw []byte) bool {
	doc, err := release.DecodeJSON(raw)
	return err == nil && wire.Match(schema, doc) == nil
}

func v1Facts(c engine.Case) []WireFact {
	items := []WireFact{}
	var year, month int
	for _, f := range c.ConfirmedFacts() {
		switch f.Field {
		case "payment_status", "seller_type", "defect_reported":
			items = append(items, WireFact{f.Field, f.Value})
		case "payment_year":
			_ = json.Unmarshal(f.Value, &year)
		case "payment_month":
			_ = json.Unmarshal(f.Value, &month)
		}
	}
	if year != 0 && month != 0 {
		items = append(items, WireFact{"payment_period", json.RawMessage(fmt.Sprintf("%q", fmt.Sprintf("%04d-%02d", year, month)))})
	}
	return items
}

type Chain struct {
	Remote  Analyzer
	Keyword KeywordAnalyzer
	// Timeout bounds the remote call; zero means Deadline.
	Timeout time.Duration
}

func (c Chain) Resolve(ctx context.Context, in In) (engine.Proposals, string) {
	// Local recognition runs before any remote call and supplies the v1 gaps.
	local, ambiguousMonth := c.Keyword.scan(in)
	if c.Remote == nil {
		return local, "analyze_off"
	}
	limit := c.Timeout
	if limit <= 0 {
		limit = Deadline
	}
	bounded, cancel := context.WithTimeout(ctx, limit)
	defer cancel()
	remote, err := c.Remote.Analyze(bounded, in)
	if errors.Is(bounded.Err(), context.DeadlineExceeded) || errors.Is(err, context.DeadlineExceeded) {
		return local, "analyze_timeout"
	}
	if err != nil {
		return local, "analyze_error"
	}
	if remote.Journey != "" {
		local.Journey = remote.Journey
	}
	// A local guided match outranks a remote "other"; general routing needs both to agree.
	local.Other = remote.Other && local.Journey == ""
	local.Domain, local.Candidates = remote.Domain, remote.Candidates
	for _, f := range remote.Facts {
		if f.Source != "analyze" || (ambiguousMonth && f.Field == "payment_month") {
			continue
		}
		replaced := false
		for i, existing := range local.Facts {
			if existing.Field == f.Field {
				local.Facts[i], replaced = f, true
				break
			}
		}
		if !replaced {
			local.Facts = append(local.Facts, f)
		}
	}
	return local, "none"
}

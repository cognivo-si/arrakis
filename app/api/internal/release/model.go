package release

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"time"
)

const (
	manifestFile  = "manifest.json"
	provisionFile = "provisions.jsonl"
	relatedFile   = "related_corpus.jsonl"
	ruleFile      = "rules.jsonl"
	channelFile   = "channels.jsonl"
)

type manifest struct {
	ReleaseID   string    `json:"release_id"`
	Environment string    `json:"environment"`
	CreatedAt   time.Time `json:"created_at"`
	Files       []payload `json:"files"`
}

type payload struct {
	Path   string `json:"path"`
	Rows   int    `json:"rows"`
	SHA256 string `json:"sha256"`
}

type provision struct {
	ID                  string    `json:"provision_version_id"`
	OfficialActID       string    `json:"official_act_id"`
	ActTitle            string    `json:"act_title"`
	ArticleLocator      string    `json:"article_locator"`
	SourceLanguage      string    `json:"source_language"`
	SourceURL           string    `json:"source_url"`
	SourceText          string    `json:"source_text"`
	SourceTextSHA256    string    `json:"source_text_sha256"`
	RetrievedAt         time.Time `json:"retrieved_at"`
	ValidFrom           *string   `json:"valid_from"`
	ValidUntilExclusive *string   `json:"valid_until_exclusive"`
	ValidityReviewed    bool      `json:"validity_reviewed"`
	ValidityProvenance  string    `json:"validity_provenance"`
	Reviewed            bool      `json:"reviewed"`
	related             bool
}

type spanRef struct {
	ProvisionID string `json:"provision_version_id"`
	Start       int    `json:"start_cp"`
	End         int    `json:"end_cp"`
}

type span struct {
	spanRef
	ID, Quote, QuoteSHA256 string
}

type rule struct {
	ID                string          `json:"rule_id"`
	Revision          int             `json:"revision"`
	Journey           string          `json:"journey"`
	Status            string          `json:"status"`
	Predicates        json.RawMessage `json:"fact_predicates"`
	RequiredFacts     []string        `json:"required_facts"`
	DateBasis         *string         `json:"date_basis"`
	Evidence          [][]spanRef     `json:"evidence_groups"`
	PermittedClaimIDs []string        `json:"permitted_claim_ids"`
	NextActionID      string          `json:"next_action_id"`
	Locales           []string        `json:"locales"`
	Risk              string          `json:"risk"`
	Renderings        []rendering     `json:"claim_renderings"`
	groups            [][]string
}

type rendering struct {
	ClaimID      string `json:"claim_id"`
	Revision     int    `json:"revision,omitempty"`
	Locale       string `json:"locale"`
	Text         string `json:"text"`
	ReviewStatus string `json:"review_status"`
}

type channel struct {
	ID          string          `json:"channel_id"`
	Kind        string          `json:"kind"`
	Destination string          `json:"destination"`
	Labels      json.RawMessage `json:"labels"`
}

// Release holds the validated rows and the bytes' manifest digest before import.
type Release struct {
	manifest   manifest
	digest     string
	provisions []provision
	spans      []span
	rules      []rule
	channels   []channel
}

// Counts returns aggregate release sizes suitable for CLI output.
func (r *Release) Counts() (provisions, spans, rules, channels int) {
	return len(r.provisions), len(r.spans), len(r.rules), len(r.channels)
}

func digest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

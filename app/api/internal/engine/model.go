package engine

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"time"
)

const (
	ProfessionalHelp   = "professional_help"
	Clarify            = "clarify"
	Guide              = "guide"
	Limited            = "limited"
	DismissalField     = "dismissal_reported"
	MaxJourneyUnknowns = 2

	// Answer levels: guided answers come from the rule table, general ones from verified Generate output.
	LevelGuided  = "guided"
	LevelGeneral = "general"
)

type Snapshot struct {
	BundleID, ReleaseID string
	Rules               []Rule
	Channels            []ChannelRecord
}

type Rule struct {
	ID, Journey, Status, Risk, NextActionID string
	Revision                                int
	Predicates                              []Predicate
	RequiredFacts, ClaimIDs, Locales        []string
	DateBasis                               *string
	Evidence                                []Evidence
	Renderings                              []Rendering
}

type Predicate struct {
	Field string          `json:"field"`
	Op    string          `json:"op"`
	Value json.RawMessage `json:"value"`
}

type Evidence struct {
	Citation
	Group                               int
	Present, Reviewed, ValidityReviewed bool
	OpenFrom, OpenUntil                 bool
	SourceText, ValidityProvenance      string
	ValidFrom, ValidUntil               *time.Time
}

type Rendering struct {
	ClaimID, Locale, Text, ReviewStatus string
}

type ChannelRecord struct {
	ID, Kind, Destination string
	Labels                map[string]string
}

type Request struct {
	Message      *string  `json:"message"`
	AnswerLocale string   `json:"answer_locale"`
	Actions      []Action `json:"actions"`
	StateToken   *string  `json:"state_token"`
}

type Action struct {
	Type       string          `json:"type"`
	Journey    string          `json:"journey"`
	FactRef    string          `json:"fact_ref"`
	QuestionID string          `json:"question_id"`
	Value      json.RawMessage `json:"value"`
}

type Proposal struct {
	Field      string
	Value      json.RawMessage
	Start, End int
	Source     string
}

type Proposals struct {
	Journey string
	Facts   []Proposal
	Answer  *Proposal
	// Other is set only when the remote Analyze classified the question outside the guided journeys.
	Other      bool
	Domain     string
	Candidates []string
}

type TurnInput struct {
	RequestID, Locale string
	Actions           []Action
	Analysis          Proposals
	GeneralEnabled    bool
}

type Case struct {
	Version             int           `json:"v"`
	SID                 string        `json:"sid"`
	IssuedAt            int64         `json:"iat"`
	Expires             int64         `json:"exp"`
	BundleID            string        `json:"bundle_id"`
	Revision            int64         `json:"case_revision"`
	Journey             *string       `json:"journey"`
	JourneyUnknownCount int           `json:"journey_unknown_count,omitempty"`
	Scopes              []Scope       `json:"scopes"`
	ActiveScope         *string       `json:"active_scope_id"`
	Facts               []CaseFact    `json:"facts"`
	Pending             *Question     `json:"pending_question"`
	Last                *LastDecision `json:"last_decision"`
	LastGuide           *LastDecision `json:"last_guide,omitempty"`
	General             *GeneralState `json:"general,omitempty"`
}

// GeneralState marks a case answered from the wider corpus. Question holds the previous user
// turn only while a follow-up is pending; the follow-up itself is the pending question's prompt.
type GeneralState struct {
	Question string `json:"question,omitempty"`
}

type Scope struct {
	ID   string `json:"scope_id"`
	Kind string `json:"kind"`
}

type Fact struct {
	Ref     string          `json:"fact_ref"`
	ScopeID string          `json:"scope_id"`
	Field   string          `json:"field"`
	Value   json.RawMessage `json:"value"`
	Status  string          `json:"status"`
	Source  string          `json:"source"`
}

type CaseFact struct {
	Fact
	UnknownCount int  `json:"unknown_count"`
	Correction   bool `json:"correction"`
}

type Question struct {
	ID            string          `json:"question_id"`
	Field         string          `json:"field"`
	ScopeID       *string         `json:"scope_id"`
	AllowUnknown  bool            `json:"allow_unknown"`
	ProposedValue json.RawMessage `json:"proposed_value"`
	Options       []string        `json:"options"`
	Prompt        *string         `json:"prompt"`
}

type LastDecision struct {
	ID           string   `json:"decision_id"`
	State        string   `json:"state"`
	RuleID       *string  `json:"rule_id"`
	RuleRevision *int     `json:"rule_revision"`
	Dependencies []string `json:"depends_on_fact_refs"`
}

type Citation struct {
	SpanID      string `json:"span_id"`
	ProvisionID string `json:"-"`
	Quote       string `json:"quote"`
	Language    string `json:"source_language"`
	ActTitle    string `json:"act_title"`
	Locator     string `json:"article_locator"`
	URL         string `json:"source_url"`
}

type Claim struct {
	ID           string     `json:"claim_id"`
	Text         string     `json:"text"`
	ReviewStatus string     `json:"review_status"`
	Citations    []Citation `json:"citations"`
}

type Channel struct {
	ID          string `json:"channel_id"`
	Kind        string `json:"kind"`
	Destination string `json:"destination"`
	Label       string `json:"label"`
}

type NextAction struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

type Decision struct {
	RequestID    string      `json:"request_id"`
	BundleID     string      `json:"bundle_id"`
	State        string      `json:"state"`
	AnswerLevel  string      `json:"answer_level"`
	Draft        bool        `json:"draft"`
	Reason       *string     `json:"reason_code"`
	Question     *Question   `json:"question"`
	Facts        []Fact      `json:"facts"`
	Claims       []Claim     `json:"claims"`
	NextAction   *NextAction `json:"next_action"`
	Channels     []Channel   `json:"channels"`
	ID           string      `json:"decision_id"`
	SupersededID *string     `json:"superseded_decision_id"`
	StateToken   string      `json:"state_token"`
	ExpiresAt    string      `json:"expires_at"`
	RuleID       *string     `json:"-"`
	RuleRevision *int        `json:"-"`
	Dependencies []string    `json:"-"`
}

func (d *Decision) Limit(reason string) {
	d.State, d.Reason, d.Question = Limited, &reason, nil
	d.Claims, d.Channels, d.NextAction = []Claim{}, []Channel{}, nil
	d.Dependencies = []string{}
}

func (d Decision) Record() *LastDecision {
	return &LastDecision{d.ID, d.State, d.RuleID, d.RuleRevision, d.Dependencies}
}

func Text(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}

// ID derives opaque per-turn references from a random request identifier.
func ID(seed, purpose string) string {
	data := sha256.Sum256([]byte(seed + "\x00" + purpose))
	data[6] = (data[6] & 0x0f) | 0x40
	data[8] = (data[8] & 0x3f) | 0x80
	s := hex.EncodeToString(data[:16])
	return s[:8] + "-" + s[8:12] + "-" + s[12:16] + "-" + s[16:20] + "-" + s[20:]
}

package engine

import (
	"fmt"
	"strings"

	"github.com/sunnakh/huquqim-app/api/internal/verify"
)

const (
	GeneralQuestionField = "general_question"
	GeneralFollowUpField = "general_follow_up"
	// MaxStoredQuestion caps the one earlier turn kept in the encrypted state token.
	MaxStoredQuestion = 1000
	// MaxPassages matches the Generate contract's passage limit.
	MaxPassages = 8
	maxClaims   = 8
)

// Passage is canonical provision text loaded from the active bundle for one request.
type Passage struct {
	ID, ActTitle, Locator, Language, Text, URL string
}

type GeneratedCitation struct {
	ProvisionID, Quote string
}

type GeneratedClaim struct {
	Text      string
	Citations []GeneratedCitation
}

// Generated is untrusted model output; DecideGeneral verifies it before anything reaches the user.
type Generated struct {
	Abstain   bool
	Claims    []GeneratedClaim
	FollowUp  *string
	RiskFlags []string
}

type HistoryTurn struct {
	Role, Text string
}

// GeneralRoute reports whether a prepared turn is answered from the wider corpus.
func GeneralRoute(p Prepared, analysis Proposals, hasMessage, enabled bool) bool {
	c := p.Case
	if !enabled {
		return false
	}
	if c.Pending != nil && c.Pending.Field == GeneralFollowUpField {
		return hasMessage || p.generalUnknown
	}
	return hasMessage && c.Journey == nil && analysis.Journey == "" && (analysis.Other || c.General != nil)
}

// GeneralHistory returns what the person already said in this case, plus the open follow-up
// question if there is one, so a short next message ("I think it was the previous owner") keeps
// its context.
func GeneralHistory(c Case) []HistoryTurn {
	if c.General == nil || c.General.Question == "" {
		return nil
	}
	turns := []HistoryTurn{{"user", c.General.Question}}
	if c.Pending != nil && c.Pending.Field == GeneralFollowUpField && c.Pending.Prompt != nil {
		turns = append(turns, HistoryTurn{"assistant", *c.Pending.Prompt})
	}
	return turns
}

// GeneralUnknown reports whether this turn answers the follow-up with "I don't know".
func (p Prepared) GeneralUnknown() bool { return p.generalUnknown }

// DecideGeneral maps verified Generate output onto the four public states.
func DecideGeneral(snapshot Snapshot, p Prepared, turn TurnInput, question string, passages []Passage, out Generated) (Decision, Case) {
	c := p.Case
	if c.General == nil {
		c.General = &GeneralState{}
	}
	d := Decision{RequestID: turn.RequestID, BundleID: snapshot.BundleID, ID: ID(turn.RequestID, "decision"),
		AnswerLevel: LevelGeneral, Facts: []Fact{}, Claims: []Claim{}, Channels: []Channel{}, Dependencies: []string{}}
	followUpOpen := c.Pending != nil && c.Pending.Field == GeneralFollowUpField
	claims := verifiedClaims(turn.RequestID, passages, out.Claims)
	switch {
	case len(out.RiskFlags) > 0:
		escalate(&d, "general_risk", snapshot.Channels, turn.Locale)
		// A risk sends the person to a professional, but the verified articles still help them
		// understand their situation and prepare; each one quotes the law exactly.
		d.Claims = claims
	case out.Abstain:
		escalate(&d, "general_abstain", snapshot.Channels, turn.Locale)
	case out.FollowUp != nil && strings.TrimSpace(*out.FollowUp) != "" && !followUpOpen:
		// One follow-up per case keeps the stored history to a single earlier turn.
		prompt := strings.TrimSpace(*out.FollowUp)
		d.State, d.Claims = Clarify, claims
		d.Question = &Question{ID: ID(turn.RequestID, "question"), Field: GeneralFollowUpField, AllowUnknown: true, Prompt: &prompt}
	case len(claims) > 0:
		d.State, d.Claims = Guide, claims
	default:
		escalate(&d, "general_abstain", snapshot.Channels, turn.Locale)
	}
	// Keep everything the person has said in this case (capped), whatever the outcome, so the
	// next message is searched and answered with that context.
	said := strings.TrimSpace(question)
	if prior := GeneralHistory(p.Case); len(prior) > 0 {
		said = prior[0].Text + "\n" + said
	}
	c.General.Question = capRunes(said, MaxStoredQuestion)
	c.Pending, c.Last, c.LastGuide = d.Question, d.Record(), nil
	c.Revision++
	return d, c
}

func escalate(d *Decision, reason string, channels []ChannelRecord, locale string) {
	d.State, d.Reason, d.Question = ProfessionalHelp, &reason, nil
	// Risky or unanswerable questions go to people. Claims are cleared here; the risk branch
	// puts back the ones that passed verification.
	d.Claims = []Claim{}
	for _, channel := range channels {
		if label := channel.Labels[locale]; label != "" {
			d.Channels = append(d.Channels, Channel{channel.ID, channel.Kind, channel.Destination, label})
		}
	}
}

// verifiedClaims keeps a claim only when every citation is an exact quote from a passage sent in this request.
func verifiedClaims(requestID string, passages []Passage, generated []GeneratedClaim) []Claim {
	texts := make(map[string]string, len(passages))
	meta := make(map[string]Passage, len(passages))
	for _, p := range passages {
		texts[p.ID], meta[p.ID] = p.Text, p
	}
	claims := []Claim{}
	for _, g := range generated {
		text := strings.TrimSpace(g.Text)
		if text == "" || len(g.Citations) == 0 || len(claims) == maxClaims {
			continue
		}
		citations := []Citation{}
		valid := true
		for _, cite := range g.Citations {
			p, found := meta[cite.ProvisionID]
			if !found || !verify.Citation(texts, cite.ProvisionID, cite.Quote) {
				valid = false
				break
			}
			citations = append(citations, Citation{SpanID: ID(cite.ProvisionID+"\x00"+cite.Quote, "general-span"),
				ProvisionID: p.ID, Quote: cite.Quote, Language: p.Language, ActTitle: p.ActTitle, Locator: p.Locator, URL: p.URL})
		}
		if valid {
			claims = append(claims, Claim{ID(requestID, fmt.Sprintf("general-claim-%d", len(claims))), text, "general", citations})
		}
	}
	return claims
}

func capRunes(text string, limit int) string {
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	return string(runes[:limit])
}

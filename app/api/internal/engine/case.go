package engine

import (
	"bytes"
	"encoding/json"
	"errors"
	"slices"

	"github.com/sunnakh/huquqim-app/api/internal/release"
)

var ErrInvalidAction = errors.New("invalid action for current state")

const unknownValue = `"unknown"`

type Prepared struct {
	Case              Case
	corrected         []string
	dismissalAnswered bool
	generalUnknown    bool
}

// Prepare reconciles the active bundle and applies explicit client actions.
func Prepare(snapshot Snapshot, previous Case, actions []Action, requestID string) (Prepared, error) {
	p := Prepared{Case: previous}
	c := &p.Case
	c.Facts = append([]CaseFact{}, c.Facts...)
	c.Scopes = append([]Scope{}, c.Scopes...)
	if c.BundleID != snapshot.BundleID {
		c.BundleID = snapshot.BundleID
		c.Facts = slices.DeleteFunc(c.Facts, func(f CaseFact) bool {
			return release.GuideFactKind(c.scopeJourney(f.ScopeID), f.Field) == ""
		})
		for i := range c.Facts {
			c.Facts[i].Status = "proposed"
			c.Facts[i].UnknownCount = 0
			c.Facts[i].Correction = false
		}
		c.Pending, c.LastGuide = nil, nil
	} else if c.Last != nil && c.Last.State == Guide {
		c.LastGuide = c.Last
	}
	for i, action := range actions {
		if err := p.apply(action, ID(requestID, string(rune(i+1)))); err != nil {
			return Prepared{}, err
		}
	}
	return p, nil
}

func (p *Prepared) apply(a Action, seed string) error {
	c := &p.Case
	switch a.Type {
	case "start_new_case":
		p.clear()
	case "choose_journey":
		if a.Journey == "other" {
			// The caller rejects "other" unless general answers are enabled.
			p.clear()
			c.General = &GeneralState{}
			return nil
		}
		if a.Journey != "wages" && a.Journey != "purchase" {
			return ErrInvalidAction
		}
		p.choose(a.Journey, seed)
	case "confirm_fact", "correct_fact":
		index := slices.IndexFunc(c.Facts, func(f CaseFact) bool { return f.Ref == a.FactRef })
		if index < 0 {
			return ErrInvalidAction
		}
		f := c.Facts[index]
		journey := c.scopeJourney(f.ScopeID)
		if f.ScopeID != Text(c.ActiveScope) && release.GuideFactKind(journey, f.Field) != "risk_cue" {
			return ErrInvalidAction
		}
		if a.Type == "confirm_fact" && (f.Status != "proposed" || !release.ValidGuideFact(journey, f.Field, f.Value)) {
			return ErrInvalidAction
		}
		if a.Type == "correct_fact" {
			if !release.ValidGuideFact(journey, f.Field, a.Value) {
				return ErrInvalidAction
			}
			f.Value, f.Correction = a.Value, true
		}
		p.confirm(f)
	case "answer_pending":
		if c.Pending == nil || c.Pending.ID != a.QuestionID || !p.answerPending(a.Value, seed) {
			return ErrInvalidAction
		}
	default:
		return ErrInvalidAction
	}
	return nil
}

func (p *Prepared) clear() {
	c := &p.Case
	c.Journey, c.ActiveScope, c.Pending, c.Last = nil, nil, nil, nil
	c.JourneyUnknownCount = 0
	c.General = nil
	p.generalUnknown = false
	c.LastGuide = nil
	c.Facts, c.Scopes = []CaseFact{}, []Scope{}
	p.corrected = nil
	p.dismissalAnswered = false
}

func (p *Prepared) choose(journey, seed string) {
	c := &p.Case
	if Text(c.Journey) == journey {
		return
	}
	// The open dismissal question belongs to the case across journeys.
	pending := c.Pending
	var dismissalFacts []CaseFact
	if pending != nil && pending.Field == DismissalField {
		dismissalFacts = slices.DeleteFunc(slices.Clone(c.Facts), func(f CaseFact) bool {
			return f.Field != DismissalField || f.ScopeID != Text(pending.ScopeID)
		})
	}
	p.clear()
	if len(dismissalFacts) > 0 {
		c.Pending, c.Facts = pending, dismissalFacts
		c.Scopes = append(c.Scopes, Scope{ID: Text(pending.ScopeID), Kind: scopeKind("wages")})
	}
	scope := c.ensureScope(journey, seed)
	c.Journey, c.ActiveScope = &journey, &scope
}

func scopeKind(journey string) string {
	kind := "pay_period"
	if journey == "purchase" {
		kind = "purchase_item"
	}
	return kind
}

func (c Case) scopeFor(journey string) string {
	for _, scope := range c.Scopes {
		if scope.Kind == scopeKind(journey) {
			return scope.ID
		}
	}
	return ""
}

func (c Case) scopeJourney(id string) string {
	for _, journey := range []string{"wages", "purchase"} {
		if id != "" && c.scopeFor(journey) == id {
			return journey
		}
	}
	return ""
}

func (c *Case) ensureScope(journey, seed string) string {
	if existing := c.scopeFor(journey); existing != "" {
		return existing
	}
	id := ID(seed, scopeKind(journey))
	c.Scopes = append(c.Scopes, Scope{ID: id, Kind: scopeKind(journey)})
	return id
}

func (c Case) known(field string) *CaseFact { return c.scopedFact(Text(c.ActiveScope), field, true) }

func (c Case) current(field string) *CaseFact { return c.scopedFact(Text(c.ActiveScope), field, false) }

func (c Case) questionScope(field string) string {
	if field == DismissalField {
		return c.scopeFor("wages")
	}
	return Text(c.ActiveScope)
}

func (c Case) pendingFactScope() string {
	if c.Pending == nil || c.Pending.Field == "journey" {
		return ""
	}
	scope := c.questionScope(c.Pending.Field)
	if scope != Text(c.Pending.ScopeID) {
		return ""
	}
	return scope
}

func (c Case) scopedFact(scope, field string, confirmedOnly bool) *CaseFact {
	for i := len(c.Facts) - 1; i >= 0; i-- {
		f := c.Facts[i]
		if f.ScopeID == scope && f.Field == field && (!confirmedOnly || f.Status == "confirmed" || f.Status == "corrected") {
			return &f
		}
	}
	return nil
}

func (p *Prepared) confirm(f CaseFact) {
	c := &p.Case
	prior := c.scopedFact(f.ScopeID, f.Field, true)
	changed := prior != nil && !equalValue(prior.Value, f.Value)
	f.Status, f.Source, f.UnknownCount = "confirmed", "user", 0
	if f.Correction || changed {
		f.Status = "corrected"
	}
	if changed {
		p.corrected = append(p.corrected, prior.Ref)
	}
	if f.Field == DismissalField {
		p.dismissalAnswered = true
	}
	f.Correction = false
	c.Facts = slices.DeleteFunc(c.Facts, func(other CaseFact) bool {
		return other.ScopeID == f.ScopeID && other.Field == f.Field
	})
	c.Facts = append(c.Facts, f)
	if c.Pending != nil && Text(c.Pending.ScopeID) == f.ScopeID && c.Pending.Field == f.Field {
		c.Pending = nil
	}
}

func (p *Prepared) answerPending(value json.RawMessage, seed string) bool {
	c := &p.Case
	if c.Pending.Field == GeneralFollowUpField {
		// Free-text answers arrive as messages; only "I don't know" is an action.
		p.generalUnknown = equalValue(value, json.RawMessage(unknownValue))
		return p.generalUnknown
	}
	if c.Pending.Field == GeneralQuestionField {
		return false
	}
	if c.Pending.Field == "journey" {
		if !equalValue(value, json.RawMessage(unknownValue)) {
			return false
		}
		c.JourneyUnknownCount = min(MaxJourneyUnknowns, c.JourneyUnknownCount+1)
		return true
	}
	scope := c.pendingFactScope()
	if scope == "" {
		return false
	}
	field := c.Pending.Field
	if equalValue(value, json.RawMessage(unknownValue)) {
		p.recordUnknown(scope, field, "user", seed)
		return true
	}
	if !release.ValidGuideFact(c.scopeJourney(scope), field, value) {
		return false
	}
	p.confirm(CaseFact{Fact: Fact{Ref: ID(seed, field), ScopeID: scope, Field: field, Value: value}})
	return true
}

func (p *Prepared) recordUnknown(scope, field, source, seed string) {
	c := &p.Case
	f := CaseFact{Fact: Fact{Ref: ID(seed, field), ScopeID: scope, Field: field, Value: json.RawMessage(unknownValue),
		Status: "unknown", Source: source}, UnknownCount: 1, Correction: c.scopedFact(scope, field, true) != nil}
	if current := c.scopedFact(scope, field, false); current != nil {
		f.UnknownCount = min(2, current.UnknownCount+1)
	}
	if field == DismissalField {
		p.dismissalAnswered = true
	}
	c.replaceProposal(f)
}

func (c *Case) replaceProposal(next CaseFact) {
	c.Facts = slices.DeleteFunc(c.Facts, func(other CaseFact) bool {
		return other.ScopeID == next.ScopeID && other.Field == next.Field &&
			(other.Status == "proposed" || other.Status == "unknown")
	})
	c.Facts = append(c.Facts, next)
}

func (p *Prepared) propose(proposals Proposals, seed string) {
	c := &p.Case
	if c.Journey == nil && (proposals.Journey == "wages" || proposals.Journey == "purchase") {
		p.choose(proposals.Journey, seed)
	}
	if c.Journey == nil {
		for _, f := range proposals.Facts {
			if f.Field == DismissalField && equalValue(f.Value, json.RawMessage(`"yes"`)) {
				p.choose("wages", seed)
				break
			}
		}
	}
	resolved := ""
	if answer, scope := proposals.Answer, c.pendingFactScope(); answer != nil && scope != "" &&
		answer.Field == c.Pending.Field && (answer.Field != DismissalField || !p.dismissalAnswered) {
		resolved = answer.Field
		if equalValue(answer.Value, json.RawMessage(unknownValue)) {
			p.recordUnknown(scope, answer.Field, answer.Source, seed)
		} else {
			p.proposeFact(*answer, seed)
		}
	}
	for _, f := range proposals.Facts {
		if f.Field != resolved {
			p.proposeFact(f, seed)
		}
	}
}

func (p *Prepared) proposeFact(f Proposal, seed string) {
	c := &p.Case
	journey, scope := Text(c.Journey), Text(c.ActiveScope)
	dismissal := f.Field == DismissalField
	if dismissal && journey != "" && release.ValidGuideFact("wages", f.Field, f.Value) {
		if p.dismissalAnswered {
			return
		}
		journey, scope = "wages", c.ensureScope("wages", seed)
	}
	if !release.ValidGuideFact(journey, f.Field, f.Value) {
		return
	}
	known := c.scopedFact(scope, f.Field, true)
	current := c.scopedFact(scope, f.Field, false)
	ref := ID(seed, f.Field)
	if (!dismissal && known != nil && equalValue(known.Value, f.Value)) ||
		(current != nil && current.Status == "proposed" && equalValue(current.Value, f.Value) && (!dismissal || current.Ref == ref)) {
		return
	}
	next := CaseFact{Fact: Fact{Ref: ref, ScopeID: scope, Field: f.Field, Value: f.Value, Status: "proposed", Source: f.Source},
		Correction: known != nil && !equalValue(known.Value, f.Value)}
	if current != nil && (!dismissal || (c.Pending != nil && c.Pending.Field == DismissalField)) {
		next.UnknownCount = current.UnknownCount
	}
	c.replaceProposal(next)
}

func equalValue(a, b json.RawMessage) bool {
	if bytes.Equal(a, b) {
		return true
	}
	var left, right *string
	if json.Unmarshal(a, &left) == nil && json.Unmarshal(b, &right) == nil && left != nil && right != nil {
		return *left == *right
	}
	var x, y *int64
	return json.Unmarshal(a, &x) == nil && json.Unmarshal(b, &y) == nil && x != nil && y != nil && *x == *y
}

// ConfirmedFacts returns the current scope's confirmed values for Analyze.
func (c Case) ConfirmedFacts() []Fact {
	facts := []Fact{}
	for _, fact := range c.Facts {
		if fact.ScopeID == Text(c.ActiveScope) && (fact.Status == "confirmed" || fact.Status == "corrected") {
			facts = append(facts, fact.Fact)
		}
	}
	return facts
}

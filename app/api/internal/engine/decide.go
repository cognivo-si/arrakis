package engine

import (
	"encoding/json"
	"slices"
	"strings"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/release"
	"github.com/sunnakh/huquqim-app/api/internal/verify"
)

// Decide applies a complete turn without I/O.
func Decide(snapshot Snapshot, caseState Case, turn TurnInput, now time.Time, allowDraft bool) (Decision, Case, error) {
	prepared, err := Prepare(snapshot, caseState, turn.Actions, turn.RequestID)
	if err != nil {
		return Decision{}, Case{}, err
	}
	d, c := DecidePrepared(snapshot, prepared, turn, now, allowDraft)
	return d, c, nil
}

// DecidePrepared evaluates a turn whose actions have already been applied for Analyze.
func DecidePrepared(snapshot Snapshot, p Prepared, turn TurnInput, _ time.Time, allowDraft bool) (Decision, Case) {
	p.propose(turn.Analysis, turn.RequestID)
	c := p.Case
	d := Decision{RequestID: turn.RequestID, BundleID: snapshot.BundleID, ID: ID(turn.RequestID, "decision"),
		AnswerLevel: LevelGuided, Facts: []Fact{}, Claims: []Claim{}, Channels: []Channel{}, Dependencies: []string{}}
	if c.General != nil {
		d.AnswerLevel = LevelGeneral
	}
	for _, f := range c.Facts {
		d.Facts = append(d.Facts, f.Fact)
	}
	if c.LastGuide != nil && slices.ContainsFunc(c.LastGuide.Dependencies, func(ref string) bool { return slices.Contains(p.corrected, ref) }) {
		d.SupersededID = &c.LastGuide.ID
		c.LastGuide = nil
	}
	evaluate(snapshot, c, turn.Locale, allowDraft, turn.GeneralEnabled, &d)
	c.Pending, c.Last = d.Question, d.Record()
	c.Revision++
	return d, c
}

func evaluate(snapshot Snapshot, c Case, locale string, allowDraft, general bool, d *Decision) {
	if c.Journey == nil {
		switch {
		case c.General != nil:
			// The person chose another topic; ask for the question in their own words.
			clarify(c, GeneralQuestionField, d)
		case c.JourneyUnknownCount >= MaxJourneyUnknowns:
			d.Limit("repeated_unknown")
		default:
			clarify(c, "journey", d)
			if general {
				d.Question.Options = append(d.Question.Options, "other")
			}
		}
		return
	}
	rules := slices.Clone(snapshot.Rules)
	slices.SortStableFunc(rules, func(a, b Rule) int { return strings.Compare(a.ID, b.ID) })
	if evaluateDismissal(rules, snapshot.Channels, c, locale, allowDraft, d) {
		return
	}

	draftBlocked := false
	var rejected *Rule
	for _, r := range rules {
		if r.Journey != Text(c.Journey) || r.Risk != "normal" || r.Status == "withdrawn" ||
			slices.ContainsFunc(r.RequiredFacts, func(field string) bool { return release.GuideFactKind(r.Journey, field) != "material" }) {
			continue
		}
		if !eligible(r, allowDraft) {
			draftBlocked = draftBlocked || r.Status == "draft"
			continue
		}
		if slices.ContainsFunc(r.Predicates, func(pred Predicate) bool {
			f := c.known(pred.Field)
			return f != nil && !match(pred, f.Value, r, allowDraft)
		}) {
			if rejected == nil && !slices.ContainsFunc(r.RequiredFacts, func(field string) bool { return c.known(field) == nil }) {
				rejected = &r
			}
			continue
		}
		d.selectRule(r)
		for _, field := range r.RequiredFacts {
			f := c.current(field)
			if c.known(field) != nil && (f == nil || !f.Correction) {
				continue
			}
			if f != nil && f.Status == "unknown" && f.UnknownCount >= 2 {
				d.Limit("repeated_unknown")
			} else {
				clarify(c, field, d)
			}
			return
		}
		if !evidenceComplete(r) {
			d.Limit("evidence_missing")
			return
		}
		if r.DateBasis != nil {
			date, ok := dateBasis(c, *r.DateBasis)
			if !ok || !validAt(r, date, allowDraft) {
				d.Limit("temporal_unverified")
				return
			}
		}
		claims, why := claimsFor(r, locale)
		if why != "" {
			d.Limit(why)
			return
		}
		d.State, d.Claims, d.NextAction = Guide, claims, pendingReviewAction(r.NextActionID, locale)
		for _, field := range r.RequiredFacts {
			d.Dependencies = append(d.Dependencies, c.known(field).Ref)
		}
		return
	}
	switch {
	case rejected != nil:
		d.selectRule(*rejected)
		d.Limit("predicates_false")
	case draftBlocked:
		d.Limit("draft_disabled")
	default:
		d.Limit("no_matching_rule")
	}
}

func (d *Decision) selectRule(r Rule) {
	d.RuleID, d.RuleRevision = &r.ID, &r.Revision
	d.Draft = r.Status == "draft"
}

func eligible(r Rule, allowDraft bool) bool {
	return r.Status == "approved" || (allowDraft && r.Status == "draft")
}

func clarify(c Case, field string, d *Decision) {
	q := &Question{ID: ID(d.RequestID, "question"), Field: field, AllowUnknown: true}
	if scope := c.questionScope(field); scope != "" {
		q.ScopeID = &scope
	}
	if field == "journey" {
		q.ScopeID, q.Options = nil, []string{"wages", "purchase"}
	}
	if field == GeneralQuestionField {
		q.ScopeID, q.AllowUnknown = nil, false
	}
	if c.Pending != nil && c.Pending.Field == field && Text(c.Pending.ScopeID) == Text(q.ScopeID) {
		q.ID = c.Pending.ID
	}
	if f := c.scopedFact(Text(q.ScopeID), field, false); f != nil && f.Status == "proposed" && string(f.Value) != unknownValue {
		q.ProposedValue = f.Value
	}
	d.State, d.Question = Clarify, q
}

func evaluateDismissal(rules []Rule, channels []ChannelRecord, c Case, locale string, allowDraft bool, d *Decision) bool {
	yes := json.RawMessage(`"yes"`)
	f := c.scopedFact(c.questionScope(DismissalField), DismissalField, false)
	if f == nil || (f.Status != "unknown" && !equalValue(f.Value, yes)) {
		return false
	}
	for _, r := range rules {
		// A withdrawn risk rule leaves the original journey to normal evaluation.
		if r.Risk != ProfessionalHelp || r.Journey != "wages" || !eligible(r, true) || len(r.Predicates) == 0 ||
			slices.ContainsFunc(r.Predicates, func(pred Predicate) bool {
				return pred.Field != DismissalField || !match(pred, yes, r, allowDraft)
			}) {
			continue
		}
		if f.Status == "proposed" || (f.Status == "unknown" && f.UnknownCount < 2) {
			clarify(c, DismissalField, d)
			return true
		}
		d.selectRule(r)
		reason := "risk_dismissal"
		d.State, d.Reason = ProfessionalHelp, &reason
		d.Draft = d.Draft && allowDraft
		if eligible(r, allowDraft) {
			if claims, why := claimsFor(r, locale); why == "" {
				d.Claims, d.NextAction = claims, pendingReviewAction(r.NextActionID, locale)
			}
		}
		for _, channel := range channels {
			if label := channel.Labels[locale]; label != "" {
				d.Channels = append(d.Channels, Channel{channel.ID, channel.Kind, channel.Destination, label})
			}
		}
		return true
	}
	return false
}

func match(pred Predicate, value json.RawMessage, r Rule, allowDraft bool) bool {
	switch pred.Op {
	case "known":
		return len(value) > 0 && string(value) != unknownValue
	case "eq":
		return equalValue(pred.Value, value)
	case "in":
		var choices []json.RawMessage
		return json.Unmarshal(pred.Value, &choices) == nil &&
			slices.ContainsFunc(choices, func(option json.RawMessage) bool { return equalValue(option, value) })
	case "date_in_interval":
		var raw string
		if json.Unmarshal(value, &raw) != nil {
			return false
		}
		date, err := time.Parse(time.DateOnly, raw)
		return err == nil && validAt(r, date, allowDraft)
	}
	return false
}

func dateBasis(c Case, field string) (time.Time, bool) {
	if field == "payment_period" {
		year, month := c.known("payment_year"), c.known("payment_month")
		var y, m int
		if year == nil || month == nil || json.Unmarshal(year.Value, &y) != nil || json.Unmarshal(month.Value, &m) != nil ||
			y < 1000 || y > 9999 || m < 1 || m > 12 {
			return time.Time{}, false
		}
		return time.Date(y, time.Month(m), 1, 0, 0, 0, 0, time.UTC), true
	}
	f := c.known(field)
	if f == nil {
		return time.Time{}, false
	}
	var raw string
	if json.Unmarshal(f.Value, &raw) != nil {
		return time.Time{}, false
	}
	date, err := time.Parse(time.DateOnly, raw)
	return date, err == nil
}

func validAt(r Rule, date time.Time, allowDraft bool) bool {
	for _, e := range r.Evidence {
		if !e.Present {
			return false
		}
		openStart := e.ValidityReviewed && e.OpenFrom
		openEnd := (e.ValidityReviewed && e.OpenUntil) || (allowDraft && r.Status == "draft" &&
			e.ValidityProvenance == "act_entry_into_force" && e.ValidFrom != nil)
		if (e.ValidFrom == nil && !openStart) || (e.ValidUntil == nil && !openEnd) ||
			(e.ValidFrom != nil && date.Before(*e.ValidFrom)) ||
			(e.ValidUntil != nil && !date.Before(*e.ValidUntil)) {
			return false
		}
	}
	return len(r.Evidence) > 0
}

func evidenceComplete(r Rule) bool {
	return len(r.Evidence) > 0 && !slices.ContainsFunc(r.Evidence, func(e Evidence) bool {
		return !e.Present || (r.Status == "approved" && (!e.Reviewed || !e.ValidityReviewed))
	})
}

func claimsFor(r Rule, locale string) ([]Claim, string) {
	if !slices.Contains(r.Locales, locale) {
		return nil, "locale_unsupported"
	}
	if !evidenceComplete(r) || len(r.ClaimIDs) == 0 {
		return nil, "evidence_missing"
	}
	passages := make(map[string]string)
	for _, e := range r.Evidence {
		passages[e.ProvisionID] = e.SourceText
	}
	citations := []Citation{}
	seen := make(map[string]bool)
	for _, e := range r.Evidence {
		if !verify.Citation(passages, e.ProvisionID, e.Quote) {
			return nil, "citation_failed"
		}
		if !seen[e.SpanID] {
			citations = append(citations, e.Citation)
			seen[e.SpanID] = true
		}
	}
	claims := []Claim{}
	for _, id := range r.ClaimIDs {
		i := slices.IndexFunc(r.Renderings, func(item Rendering) bool { return item.ClaimID == id && item.Locale == locale })
		if i < 0 || (r.Status == "approved" && r.Renderings[i].ReviewStatus != "approved") {
			return nil, "locale_unsupported"
		}
		item := r.Renderings[i]
		claims = append(claims, Claim{id, item.Text, item.ReviewStatus, citations})
	}
	return claims, ""
}

func pendingReviewAction(id, locale string) *NextAction {
	if id != "pending_review" {
		return nil
	}
	text := map[string]string{"uz_latn": "Ko‘rib chiqish kutilmoqda.", "uz_cyrl": "Кўриб чиқиш кутилмоқда.", "ru": "Проверка ещё не завершена."}[locale]
	if text == "" {
		return nil
	}
	return &NextAction{ID: id, Text: text}
}

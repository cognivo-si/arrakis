package release

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"
)

type factKind string

const (
	materialFact factKind = "material"
	riskCueFact  factKind = "risk_cue"
)

type factSpec struct {
	kind    factKind
	values  []string
	minimum int64
	maximum int64
	date    bool
}

var journeyFacts = map[string]map[string]factSpec{
	"wages": {
		"payment_month":      {kind: materialFact, minimum: 1, maximum: 12},
		"payment_year":       {kind: materialFact, minimum: 1000, maximum: 9999},
		"payment_status":     {kind: materialFact, values: []string{"none", "partial", "full"}},
		"dismissal_reported": {kind: riskCueFact, values: []string{"yes", "no"}},
	},
	"purchase": {
		"defect_reported":     {kind: materialFact, values: []string{"yes", "no"}},
		"days_after_purchase": {kind: materialFact, minimum: 0, maximum: math.MaxInt64},
		"seller_type":         {kind: materialFact, values: []string{"business", "private"}},
	},
}

type predicate struct {
	Field string          `json:"field"`
	Op    string          `json:"op"`
	Value json.RawMessage `json:"value"`
}

func factForRule(journey, field string, legacy bool) (factSpec, bool) {
	// The legacy ML fixture carries a calendar date through its fixture-only adapter.
	if legacy && journey == "purchase" && field == "purchase_date" {
		return factSpec{kind: materialFact, date: true}, true
	}
	spec, ok := journeyFacts[journey][field]
	return spec, ok
}

func validateRuleFacts(r rule, legacy bool) error {
	kind := materialFact
	if r.Risk == "professional_help" {
		kind = riskCueFact
	}
	for _, field := range r.RequiredFacts {
		spec, ok := factForRule(r.Journey, field, legacy)
		if !ok {
			return errors.New("required fact is outside the rule journey's fact dictionary")
		}
		if spec.kind != kind {
			return fmt.Errorf("required fact must have kind %s", kind)
		}
	}
	var predicates []predicate
	if err := json.Unmarshal(r.Predicates, &predicates); err != nil {
		return errors.New("invalid fact predicates")
	}
	if len(predicates) == 0 {
		return fmt.Errorf("%s rule requires at least one predicate", r.Risk)
	}
	for _, p := range predicates {
		spec, ok := factForRule(r.Journey, p.Field, legacy)
		if !ok {
			return errors.New("predicate field is outside the rule journey's fact dictionary")
		}
		if spec.kind != kind {
			return fmt.Errorf("predicate fact must have kind %s", kind)
		}
		if !slices.Contains(r.RequiredFacts, p.Field) {
			return errors.New("predicate field is missing from required_facts")
		}
		if err := validatePredicateValue(p, spec); err != nil {
			return err
		}
	}
	return validateDateBasis(r, legacy)
}

// validatePredicateValue checks the imported predicate shape. Phase 3 will
// evaluate date_in_interval as valid_from <= d < valid_until_exclusive for every
// cited provision, using the rule bundle's bundle_provisions values and the
// fact's calendar date d. A NULL bound fails closed unless validity_reviewed is
// true and the reviewer recorded an open interval.
func validatePredicateValue(p predicate, spec factSpec) error {
	switch p.Op {
	case "known":
		return nil
	case "date_in_interval":
		if !spec.date {
			return errors.New("date_in_interval requires a calendar date fact")
		}
		return nil
	case "eq":
		if spec.accepts(p.Value) {
			return nil
		}
	case "in":
		var values []json.RawMessage
		if json.Unmarshal(p.Value, &values) == nil && len(values) > 0 &&
			!slices.ContainsFunc(values, func(value json.RawMessage) bool { return !spec.accepts(value) }) {
			return nil
		}
	}
	return errors.New("predicate value is outside the fact's type or range")
}

func (f factSpec) accepts(value json.RawMessage) bool {
	if f.date || len(f.values) > 0 {
		var v string
		if json.Unmarshal(value, &v) != nil {
			return false
		}
		if f.date {
			_, err := time.Parse(time.DateOnly, v)
			return err == nil
		}
		return slices.Contains(f.values, v)
	}
	var v int64
	return json.Unmarshal(value, &v) == nil && v >= f.minimum && v <= f.maximum
}

func validateDateBasis(r rule, legacy bool) error {
	if r.DateBasis == nil {
		return nil
	}
	var inputs []string
	switch {
	case r.Journey == "wages" && *r.DateBasis == "payment_period":
		// payment_period is derived from the payment year and month.
		inputs = []string{"payment_year", "payment_month"}
	case legacy && r.Journey == "purchase" && *r.DateBasis == "purchase_date":
		inputs = []string{"purchase_date"}
	default:
		return errors.New("date_basis is outside the rule journey's derivable keys")
	}
	for _, field := range inputs {
		if !slices.Contains(r.RequiredFacts, field) {
			return errors.New("date_basis inputs are missing from required_facts")
		}
	}
	return nil
}

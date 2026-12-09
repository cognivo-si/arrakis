package release

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestDemoDismissalRiskTrigger(t *testing.T) {
	demo := validated(t, newValidator(t), demoDir)
	dismissal := demo.rules[2]
	var trigger []predicate
	mustDecode(t, dismissal.Predicates, &trigger)
	if dismissal.ID != "RISK-DISMISSAL" || dismissal.Risk != "professional_help" ||
		!slices.Equal(dismissal.RequiredFacts, []string{"dismissal_reported"}) || len(trigger) != 1 ||
		trigger[0].Field != "dismissal_reported" || trigger[0].Op != "eq" || string(trigger[0].Value) != `"yes"` {
		t.Fatal("demo dismissal rule must trigger on the dismissal cue")
	}
}

func TestRuleFactDictionary(t *testing.T) {
	v := newValidator(t)
	tests := []struct {
		name string
		row  int
		edit func(*rule)
		want string
	}{
		{"wages rejects purchase required fact", 0, func(r *rule) {
			r.RequiredFacts = append(r.RequiredFacts, "seller_type")
		}, "required fact is outside"},
		{"purchase rejects wages predicate", 1, predicateOnly("payment_month", "eq", "1"), "predicate field is outside"},
		{"predicate field must be required", 0, func(r *rule) {
			r.RequiredFacts = []string{"payment_month", "payment_year"}
		}, "missing from required_facts"},
		{"month must be an integer", 0, predicateOnly("payment_month", "eq", `"6"`), "outside the fact's type or range"},
		{"month below range", 0, predicateOnly("payment_month", "eq", "0"), "outside the fact's type or range"},
		{"month above range", 0, predicateOnly("payment_month", "in", "[11,13]"), "outside the fact's type or range"},
		{"year below range", 0, predicateOnly("payment_year", "eq", "999"), "outside the fact's type or range"},
		{"year above range", 0, predicateOnly("payment_year", "eq", "10000"), "outside the fact's type or range"},
		{"days cannot be negative", 1, predicateOnly("days_after_purchase", "eq", "-1"), "outside the fact's type or range"},
		{"days must be an integer", 1, predicateOnly("days_after_purchase", "eq", "false"), "outside the fact's type or range"},
		{"dismissal value must be yes or no", 2, predicateOnly("dismissal_reported", "eq", `"maybe"`), "outside the fact's type or range"},
		{"defect value must be yes or no", 1, predicateOnly("defect_reported", "eq", "true"), "outside the fact's type or range"},
		{"seller type enum", 1, predicateOnly("seller_type", "eq", `"friend"`), "outside the fact's type or range"},
		{"unknown fact value", 0, predicateOnly("payment_status", "in", `["none","unknown"]`), "outside the fact's type or range"},
		{"payment status enum", 0, predicateOnly("payment_status", "eq", `"half"`), "outside the fact's type or range"},
		{"date basis must be derivable", 1, func(r *rule) {
			basis := "days_after_purchase"
			r.DateBasis = &basis
		}, "outside the rule journey's derivable keys"},
		{"date basis is scoped to journey", 1, func(r *rule) {
			basis := "payment_period"
			r.DateBasis = &basis
		}, "outside the rule journey's derivable keys"},
		{"date basis requires its inputs", 0, func(r *rule) {
			r.RequiredFacts = []string{"payment_month", "payment_status"}
		}, "date_basis inputs are missing"},
		{"calendar operation rejects elapsed days", 1, predicateOnly("days_after_purchase", "date_in_interval", ""), "requires a calendar date fact"},
		{"legacy date fact is unavailable to native rules", 1, func(r *rule) {
			r.RequiredFacts = append(r.RequiredFacts, "purchase_date")
		}, "required fact is outside"},
		{"normal rule needs a predicate", 0, func(r *rule) {
			r.Predicates = json.RawMessage("[]")
		}, "requires at least one predicate"},
		{"normal rule cannot require a risk cue", 0, func(r *rule) {
			r.RequiredFacts = append(r.RequiredFacts, "dismissal_reported")
		}, "required fact must have kind material"},
		{"normal rule cannot predicate on a risk cue", 0,
			predicateOnly("dismissal_reported", "eq", `"no"`), "predicate fact must have kind material"},
		{"risk trigger cannot require a material fact", 2, func(r *rule) {
			r.RequiredFacts = append(r.RequiredFacts, "payment_year")
		}, "required fact must have kind risk_cue"},
		{"risk trigger cannot predicate on a material fact", 2,
			predicateOnly("payment_status", "eq", `"none"`), "predicate fact must have kind risk_cue"},
		{"risk trigger needs a predicate", 2, func(r *rule) {
			r.Predicates = json.RawMessage("[]")
		}, "professional_help rule requires at least one predicate"},
		{"inclusive month endpoints", 0, predicateOnly("payment_month", "in", "[1,12]"), ""},
		{"inclusive year endpoints", 0, predicateOnly("payment_year", "in", "[1000,9999]"), ""},
		{"zero elapsed days", 1, predicateOnly("days_after_purchase", "eq", "0"), ""},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			dir := copyRelease(t, demoDir)
			editRow(t, dir, ruleFile, test.row, test.edit)
			_, err := v.Validate(dir)
			if test.want == "" {
				if err != nil {
					t.Fatal(err)
				}
			} else if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("validation = %v, want error containing %q", err, test.want)
			}
		})
	}
}

func predicateOnly(field, op, value string) func(*rule) {
	row := fmt.Sprintf(`[{"field":%q,"op":%q`, field, op)
	if value != "" {
		row += `,"value":` + value
	}
	return func(r *rule) {
		r.Predicates = json.RawMessage(row + `}]`)
	}
}

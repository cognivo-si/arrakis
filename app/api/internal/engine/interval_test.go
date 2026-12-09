package engine

import (
	"encoding/json"
	"testing"
	"time"
)

func TestValidityAcrossEveryProvision(t *testing.T) {
	from := time.Date(2020, 3, 1, 0, 0, 0, 0, time.UTC)
	end := from.AddDate(0, 1, 0)
	shorter := from.AddDate(0, 0, 10)
	for _, tc := range []struct {
		name          string
		date          time.Time
		end           *time.Time
		reviewed      bool
		open          bool
		draftOverride bool
		want          bool
	}{
		{"inclusive_start", from, &shorter, false, false, false, true},
		{"second_provision_ends_first", shorter, &shorter, false, false, false, false},
		{"before_start", from.AddDate(0, 0, -1), &shorter, false, false, false, false},
		{"unknown_upper_bound", from, nil, true, false, false, false},
		{"open_without_review", from, nil, false, true, false, false},
		{"reviewed_open", from, nil, true, true, false, true},
		{"draft_relaxation", from, nil, false, false, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := Rule{Status: "draft", Evidence: []Evidence{
				{Present: true, ValidFrom: &from, ValidUntil: &end},
				{Present: true, ValidFrom: &from, ValidUntil: tc.end,
					ValidityReviewed: tc.reviewed, OpenUntil: tc.open, ValidityProvenance: "act_entry_into_force"},
			}}
			p := Predicate{Field: "calendar_date", Op: "date_in_interval"}
			value, err := json.Marshal(tc.date.Format(time.DateOnly))
			if err != nil {
				t.Fatal(err)
			}
			if got := match(p, value, r, tc.draftOverride); got != tc.want {
				t.Fatalf("date_in_interval = %t, want %t", got, tc.want)
			}
		})
	}
}

package release

import "encoding/json"

type fixtureRule struct {
	ID            string            `json:"rule_id"`
	Journey       string            `json:"journey"`
	Risk          string            `json:"risk"`
	Conditions    json.RawMessage   `json:"conditions"`
	RequiredFacts []string          `json:"required_fields"`
	DateBasis     *string           `json:"date_basis"`
	ClaimID       string            `json:"claim_id"`
	ClaimText     map[string]string `json:"claim_text"`
	Citations     []struct {
		ProvisionID string `json:"provision_version_id"`
		Start       int    `json:"quote_start"`
		End         int    `json:"quote_end"`
	} `json:"citations"`
}

// The ML fixture predates the Go rule format. Its quote offsets are assumed to
// be Unicode code points (contract issue 5). All fixture citations are required.
func adaptFixture(src fixtureRule) rule {
	locales := []string{"uz_latn", "uz_cyrl", "ru"}
	mapped := rule{
		ID: src.ID, Revision: 1, Journey: src.Journey, Status: "draft", Risk: src.Risk,
		Predicates: src.Conditions, RequiredFacts: src.RequiredFacts, DateBasis: src.DateBasis,
		PermittedClaimIDs: []string{src.ClaimID}, NextActionID: "pending_review", Locales: locales,
		Evidence: make([][]spanRef, 1),
	}
	for _, citation := range src.Citations {
		mapped.Evidence[0] = append(mapped.Evidence[0], spanRef{
			ProvisionID: citation.ProvisionID, Start: citation.Start, End: citation.End,
		})
	}
	for _, locale := range locales {
		mapped.Renderings = append(mapped.Renderings, rendering{
			ClaimID: src.ClaimID, Locale: locale, Text: src.ClaimText[locale], ReviewStatus: "draft",
		})
	}
	return mapped
}

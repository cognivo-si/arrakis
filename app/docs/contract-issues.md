# ML contract issues

Findings are based on the vendored contracts and release fixture from ML commit `965c1c94c12224f7b95abac1a9960a1ae6ed62d6`.

1. **Rules and referral channels lack schemas.** ML checks the hashes of `rules.jsonl` and `channels.jsonl`. Go imports their contents. The example rule has fixture review metadata but lacks the application rule lifecycle (`draft`, `approved`, `withdrawn`), rule revision, evidence groups, next action, and explicit supported locales. Agree on Go-owned import schemas with the ML team.
2. **Analyze v1 cannot represent the six demo turns.** A wage `payment_period` requires `YYYY-MM`, so v1 cannot propose a month such as October without a year. It accepts `purchase_date` and has no `days_after_purchase` field. It also lacks dismissal risk cues, `"unknown"` fact values, pending-question context and answer linkage, and scopes for mentions. A short reply such as `2026.` cannot be linked to a pending question by the v1 contract. Go handles those gaps with its keyword and structured-question paths and requires user confirmation of proposed material facts.
3. **Journey enums differ.** Analyze v1 uses `other`. The v2 proposal distinguishes `unknown` and `mixed`. Keep any translation explicit at the application boundary until a v2 contract is agreed.
4. **The provision fixture is synthetic.** It is English (`en`, allowed by the schema) and points to `example.invalid`. It is suitable for testing release import and unsuitable as LexUZ evidence for the demo.
5. **Rule quote offsets are underspecified.** The fixture contains `quote_start` and `quote_end` without specifying an offset unit, and has no span IDs. The evidence proposal uses Unicode code points. Agree on the convention and verify it with the same fixtures in Go and Python.
6. **The fixture manifest predates the proposed evidence format.** Its `files` list has neither `spans.jsonl` nor `clauses.jsonl`. Agree on the new release shape and version before consuming those artifacts.

Agree on Analyze v2 between Go and ML before any demo with the real ML service. Under v1, most material facts in the scripted turns would come from the Go fallback and structured questions.

The Phase 2 importer compares each payload's raw SHA-256 and row count with the manifest. Its adapter accepts the legacy ML rule shape only in fixture releases, assumes `quote_start` and `quote_end` are Unicode code points, and imports the rule and its renderings as draft.

Native wages rules derive `payment_period` from `payment_year` and `payment_month`. Native purchase rules have no calendar date basis in the current fact dictionary. The legacy fixture adapter preserves its `purchase_date` field for fixture compatibility.

Go evaluates `date_in_interval` as `valid_from <= d < valid_until_exclusive` for the fact's calendar date `d` across every cited provision using that bundle's `bundle_provisions` values. The current schema has no explicit reviewer open-bound marker, so Go treats stored `NULL` bounds as unknown. The draft demo allows an open upper bound when `valid_from` is set and `validity_provenance` is `act_entry_into_force`.

The v1 client splits `payment_period` into year and month, drops `purchase_date` and `payment_due_date`, and maps `other` to an unresolved journey. It checks mention offsets against the original message by Unicode code point and discards retrieval candidates. Its confirmed-facts payload includes only fields representable in v1.

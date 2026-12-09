package release

import (
	"bytes"
	"encoding/json"
)

// DecodeJSON checks UTF-8, surrogate escapes and NUL before exposing decoded data.
func DecodeJSON(raw []byte) (any, error) { return readJSON(raw) }

// GuideFactKind returns material or risk_cue for a field in the native dictionary.
func GuideFactKind(journey, field string) string {
	spec, ok := factForRule(journey, field, false)
	if !ok {
		return ""
	}
	return string(spec.kind)
}

// ValidGuideFact checks a native fact value. The explicit unknown state is handled by Go.
func ValidGuideFact(journey, field string, value json.RawMessage) bool {
	spec, ok := factForRule(journey, field, false)
	return ok && len(value) > 0 && !bytes.Equal(bytes.TrimSpace(value), []byte("null")) && spec.accepts(value)
}

// GuideRows exposes validated release rows for constructing offline guide snapshots.
// Callers must treat the returned rows as read-only.
func (r *Release) GuideRows() (bundleID, releaseID string, provisions []provision, spans []span, rules []rule, channels []channel) {
	return r.digest, r.manifest.ReleaseID, r.provisions, r.spans, r.rules, r.channels
}

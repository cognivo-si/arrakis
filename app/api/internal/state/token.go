package state

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/hkdf"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"time"
	"unicode/utf8"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/sunnakh/huquqim-app/api/internal/engine"
	"github.com/sunnakh/huquqim-app/api/internal/release"
	"github.com/sunnakh/huquqim-app/api/internal/wire"
)

const MaxTokenBytes = 8 * 1024
const additionalData = "huquqim-state-v1"

var ErrReset = errors.New("state_reset_required")
var errSeal = errors.New("state token could not be issued")

// stateKey encrypts tokens and binds them to the browser session; each key does both.
type stateKey struct {
	aead       cipher.AEAD
	bindingKey []byte
}

type Codec struct {
	// keys[0] seals; every key opens, so tokens issued before a key rotation stay valid until they expire.
	keys   []stateKey
	schema *jsonschema.Schema
	ttl    time.Duration
}

func New(key []byte, ttl time.Duration, schema *jsonschema.Schema) (*Codec, error) {
	return NewRotating(key, nil, ttl, schema)
}

// NewRotating seals with current and also opens tokens sealed with previous, the key being rotated out.
func NewRotating(current, previous []byte, ttl time.Duration, schema *jsonschema.Schema) (*Codec, error) {
	if len(current) != 32 || (previous != nil && len(previous) != 32) || ttl < time.Second || schema == nil {
		return nil, errors.New("invalid state codec configuration")
	}
	c := &Codec{schema: schema, ttl: ttl}
	for _, raw := range [][]byte{current, previous} {
		if raw == nil {
			continue
		}
		block, err := aes.NewCipher(raw)
		if err != nil {
			return nil, err
		}
		aead, err := cipher.NewGCM(block)
		if err != nil {
			return nil, err
		}
		binding, err := hkdf.Key(sha256.New, raw, nil, "huquqim-state-v1/session", 32)
		if err != nil {
			return nil, err
		}
		c.keys = append(c.keys, stateKey{aead: aead, bindingKey: binding})
	}
	return c, nil
}

func (k stateKey) sessionHash(session string) string {
	mac := hmac.New(sha256.New, k.bindingKey)
	_, _ = mac.Write([]byte(session))
	return hex.EncodeToString(mac.Sum(nil))
}

func (c *Codec) Seal(s engine.Case, session string, now time.Time) (string, time.Time, error) {
	expiry := time.Unix(now.Add(c.ttl).Unix(), 0).UTC()
	key := c.keys[0]
	s.Version, s.SID, s.IssuedAt, s.Expires = 1, key.sessionHash(session), now.Unix(), expiry.Unix()
	plain, err := json.Marshal(s)
	if err != nil || !c.validWire(plain) || !validCase(s) {
		return "", time.Time{}, errSeal
	}
	nonce := make([]byte, key.aead.NonceSize())
	if _, err := rand.Read(nonce); err != nil {
		return "", time.Time{}, errSeal
	}
	envelope := key.aead.Seal(nonce, nonce, plain, []byte(additionalData))
	token := base64.RawURLEncoding.EncodeToString(envelope)
	if len(token) > MaxTokenBytes {
		return "", time.Time{}, errSeal
	}
	return token, expiry, nil
}

func (c *Codec) Open(token, session string, now time.Time) (engine.Case, error) {
	var s engine.Case
	if len(token) > MaxTokenBytes {
		return s, ErrReset
	}
	raw, err := base64.RawURLEncoding.Strict().DecodeString(token)
	if err != nil {
		return s, ErrReset
	}
	for _, key := range c.keys {
		n := key.aead.NonceSize()
		if len(raw) < n+key.aead.Overhead() {
			return s, ErrReset
		}
		plain, err := key.aead.Open(nil, raw[:n], raw[n:], []byte(additionalData))
		if err != nil {
			continue
		}
		// The key that decrypted the token also bound it to the session.
		if !c.validWire(plain) || json.Unmarshal(plain, &s) != nil || !validCase(s) ||
			s.IssuedAt > now.Unix() || now.Unix() >= s.Expires ||
			!hmac.Equal([]byte(s.SID), []byte(key.sessionHash(session))) {
			return engine.Case{}, ErrReset
		}
		return s, nil
	}
	return engine.Case{}, ErrReset
}

func (c *Codec) validWire(raw []byte) bool {
	value, err := release.DecodeJSON(raw)
	return err == nil && wire.Match(c.schema, value) == nil
}

func validCase(s engine.Case) bool {
	if s.Expires <= s.IssuedAt || s.Last == nil || (s.Last.RuleID == nil) != (s.Last.RuleRevision == nil) {
		return false
	}
	if s.LastGuide != nil && (s.LastGuide.State != engine.Guide || s.LastGuide.RuleID == nil || s.LastGuide.RuleRevision == nil) {
		return false
	}
	scopes := make(map[string]string)
	for _, scope := range s.Scopes {
		if scopes[scope.ID] != "" {
			return false
		}
		if scope.Kind == "pay_period" {
			scopes[scope.ID] = "wages"
		} else {
			scopes[scope.ID] = "purchase"
		}
	}
	journey := engine.Text(s.Journey)
	if s.JourneyUnknownCount < 0 || s.JourneyUnknownCount > engine.MaxJourneyUnknowns ||
		(journey != "" && s.JourneyUnknownCount != 0) ||
		(s.JourneyUnknownCount == engine.MaxJourneyUnknowns && (s.Pending != nil || s.Last.State != engine.Limited)) {
		return false
	}
	if journey == "" && (s.ActiveScope != nil || len(s.Scopes) > 0 || len(s.Facts) > 0) {
		return false
	}
	if !validGeneral(s, journey) {
		return false
	}
	if journey != "" && scopes[engine.Text(s.ActiveScope)] != journey {
		return false
	}
	refs := make(map[string]bool)
	for _, fact := range s.Facts {
		scope := scopes[fact.ScopeID]
		if refs[fact.Ref] || release.GuideFactKind(scope, fact.Field) == "" {
			return false
		}
		refs[fact.Ref] = true
		if fact.Status == "unknown" {
			if string(fact.Value) != `"unknown"` || fact.UnknownCount == 0 {
				return false
			}
		} else if fact.Status == "proposed" && string(fact.Value) == `"unknown"` && fact.UnknownCount == 0 {
			// A bundle change preserves this answer as an unconfirmed placeholder.
			continue
		} else if !release.ValidGuideFact(scope, fact.Field, fact.Value) {
			return false
		}
	}
	if s.Pending != nil {
		switch s.Pending.Field {
		case "journey":
			return journey == "" && s.Pending.ScopeID == nil && s.General == nil && s.Pending.AllowUnknown && s.Pending.Prompt == nil
		case engine.GeneralQuestionField, engine.GeneralFollowUpField:
			return true // checked by validGeneral
		}
		if !s.Pending.AllowUnknown || s.Pending.Prompt != nil {
			return false
		}
		scope := engine.Text(s.Pending.ScopeID)
		if s.Pending.Field == engine.DismissalField {
			return scopes[scope] == "wages"
		}
		if scope != engine.Text(s.ActiveScope) ||
			release.GuideFactKind(journey, s.Pending.Field) != "material" {
			return false
		}
	}
	return true
}

// validGeneral keeps a general case free of guided state and limits the stored history to one turn.
func validGeneral(s engine.Case, journey string) bool {
	field := ""
	if s.Pending != nil {
		field = s.Pending.Field
	}
	general := field == engine.GeneralQuestionField || field == engine.GeneralFollowUpField
	if s.General == nil {
		return !general
	}
	if journey != "" || s.JourneyUnknownCount != 0 || s.LastGuide != nil {
		return false
	}
	switch field {
	case engine.GeneralQuestionField:
		return s.Pending.ScopeID == nil && !s.Pending.AllowUnknown && s.Pending.Prompt == nil && s.General.Question == ""
	case engine.GeneralFollowUpField:
		return s.Pending.ScopeID == nil && s.Pending.AllowUnknown && s.Pending.Prompt != nil && s.General.Question != ""
	case "":
		// After an answer the case keeps what the person said, for context on the next message.
		return utf8.RuneCountInString(s.General.Question) <= engine.MaxStoredQuestion
	}
	return false
}

package httpapi

import (
	"log/slog"
	"net/http"
	"testing"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/guidetest"
	"github.com/sunnakh/huquqim-app/api/internal/state"
)

// restart swaps in a server whose codec has the given keys, as a deploy with new settings would.
func restart(t *testing.T, c *clientTest, repo Repository, current, previous []byte) {
	t.Helper()
	codec, err := state.NewRotating(current, previous, 30*time.Minute, c.schemas.State)
	if err != nil {
		t.Fatal(err)
	}
	c.handler = New(repo, analyze.Chain{}, codec, c.schemas, Options{AllowDraft: true, Origin: origin,
		Now: func() time.Time { return c.now }, Logger: slog.New(slog.NewJSONHandler(c.log, nil))})
}

func TestStateKeyRotationKeepsOpenCases(t *testing.T) {
	repo := &fakeRepository{snap: guidetest.Snapshot(t)}
	c := newTestClient(t, repo, nil, Options{AllowDraft: true})
	message := guidetest.Demos[0].Wages
	first := c.step(t, &message)
	token, cookie := c.token, c.cookie
	newKey := []byte("fedcba9876543210fedcba9876543210")

	// Changing the key without keeping the old one resets every open case.
	restart(t, c, repo, newKey, nil)
	requireError(t, c.guide(t, nil, guidetest.Confirm(first.Facts)...), http.StatusConflict, "state_reset_required")

	// With the old key kept as previous, the same case carries on, and its next token uses the new key.
	c.token, c.cookie = token, cookie
	restart(t, c, repo, newKey, testKey)
	c.step(t, nil, guidetest.Confirm(first.Facts)...)
	current, _ := state.New(newKey, 30*time.Minute, c.schemas.State)
	old, _ := state.New(testKey, 30*time.Minute, c.schemas.State)
	if _, err := current.Open(*c.token, c.cookie.Value, c.now); err != nil {
		t.Fatal("tokens issued after the rotation must be sealed with the new key")
	}
	if _, err := old.Open(*c.token, c.cookie.Value, c.now); err == nil {
		t.Fatal("the old key alone must not open new tokens")
	}

	// A token from the old key is still bound to its own browser session.
	c.token, c.cookie = token, &http.Cookie{Name: cookie.Name, Value: "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"}
	requireError(t, c.guide(t, nil, guidetest.Confirm(first.Facts)...), http.StatusConflict, "state_reset_required")
}

func TestStateCodecKeys(t *testing.T) {
	schemas, err := LoadSchemas()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := state.NewRotating(testKey, []byte("short"), time.Minute, schemas.State); err == nil {
		t.Fatal("a previous key of the wrong length must be rejected")
	}
}

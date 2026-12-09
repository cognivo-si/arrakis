package store

import (
	"context"
	"crypto/rand"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
	"github.com/jackc/pgx/v5/stdlib"
	"github.com/pressly/goose/v3"

	"github.com/sunnakh/huquqim-app/api/internal/auth"
)

// isolatedStore migrates a fresh schema of TEST_DATABASE_URL and drops it after the test.
func isolatedStore(t *testing.T) (*Store, *goose.Provider) {
	t.Helper()
	dsn := os.Getenv("TEST_DATABASE_URL")
	if dsn == "" {
		t.Skip("TEST_DATABASE_URL is unset")
	}
	ctx := t.Context()
	admin, err := pgx.Connect(ctx, dsn)
	if err != nil {
		t.Fatal("TEST_DATABASE_URL connection failed")
	}
	t.Cleanup(func() { _ = admin.Close(context.Background()) })
	name := "users_test_" + strings.ToLower(rand.Text())
	if _, err := admin.Exec(ctx, "CREATE SCHEMA "+pgx.Identifier{name}.Sanitize()); err != nil {
		t.Fatal("could not create an isolated schema")
	}
	t.Cleanup(func() {
		_, _ = admin.Exec(context.Background(), "DROP SCHEMA "+pgx.Identifier{name}.Sanitize()+" CASCADE")
	})
	settings, err := pgxpool.ParseConfig(dsn)
	if err != nil {
		t.Fatal("invalid test database configuration")
	}
	settings.ConnConfig.RuntimeParams["search_path"] = name
	sqlDB := stdlib.OpenDB(*settings.ConnConfig)
	t.Cleanup(func() { _ = sqlDB.Close() })
	provider, err := goose.NewProvider(goose.DialectPostgres, sqlDB, os.DirFS("../../../db/migrations"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := provider.Up(ctx); err != nil {
		t.Fatal(err)
	}
	pool, err := pgxpool.NewWithConfig(ctx, settings)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(pool.Close)
	return New(pool), provider
}

func TestPostgresAccounts(t *testing.T) {
	s, provider := isolatedStore(t)
	ctx := t.Context()

	emailID, err := s.CreateEmailUser(ctx, "person@example.invalid", "Email Name", "$argon2id$first")
	if err != nil {
		t.Fatal(err)
	}
	if id, hash, found, err := s.FindByEmail(ctx, "person@example.invalid"); err != nil || !found || id != emailID || hash != "$argon2id$first" {
		t.Fatal("FindByEmail must return the password account")
	}
	if _, _, found, err := s.FindByEmail(ctx, "nobody@example.invalid"); err != nil || found {
		t.Fatal("an unknown address is not an error")
	}
	// Google reports the address with different case: still the same person.
	googleID, err := s.UpsertGoogleUser(ctx, "google-1", "Person@Example.invalid", "Google Name")
	if err != nil || googleID != emailID {
		t.Fatalf("first Google sign-in must join the email account, got %v", err)
	}
	if user, _, _ := s.LoadUser(ctx, emailID); user.Name != "Email Name" || strings.Join(user.Methods, ",") != "google,email" {
		t.Fatal("joining must keep the chosen name and offer both ways in")
	}
	if again, err := s.UpsertGoogleUser(ctx, "google-1", "person@example.invalid", "Google Name"); err != nil || again != emailID {
		t.Fatal("later Google sign-ins must reach the same account")
	}

	// A Google-only account gains a password through an email sign-up, keeping its ID.
	otherID, err := s.UpsertGoogleUser(ctx, "google-2", "other@example.invalid", "Other")
	if err != nil {
		t.Fatal(err)
	}
	if _, hash, _, _ := s.FindByEmail(ctx, "other@example.invalid"); hash != "" {
		t.Fatal("a Google-only account has no password")
	}
	if user, _, _ := s.LoadUser(ctx, otherID); len(user.Methods) != 1 || user.Methods[0] != "google" {
		t.Fatal("a Google-only account signs in only with Google")
	}
	if id, err := s.CreateEmailUser(ctx, "other@example.invalid", "Ignored", "$argon2id$other"); err != nil || id != otherID {
		t.Fatal("an email sign-up must join the Google account with the same address")
	}
	if err := s.SetPassword(ctx, otherID, "$argon2id$changed"); err != nil {
		t.Fatal(err)
	}
	if _, hash, _, _ := s.FindByEmail(ctx, "other@example.invalid"); hash != "$argon2id$changed" {
		t.Fatal("SetPassword must replace the hash")
	}
	// A second Google account cannot take an address another account already holds.
	if _, err := s.UpsertGoogleUser(ctx, "google-1", "other@example.invalid", "Google Name"); err != nil {
		t.Fatal(err)
	}
	if user, _, _ := s.LoadUser(ctx, emailID); user.Email != "person@example.invalid" {
		t.Fatal("a Google address change must not collide with another account")
	}

	// Rolling back to before email sign-in keeps Google accounts and drops password-only ones.
	if _, err := s.CreateEmailUser(ctx, "only-password@example.invalid", "P", "$argon2id$p"); err != nil {
		t.Fatal(err)
	}
	if _, err := provider.DownTo(ctx, 4); err != nil {
		t.Fatalf("migration 5 must roll back: %v", err)
	}
	if _, err := provider.Up(ctx); err != nil {
		t.Fatalf("migration 5 must apply again: %v", err)
	}
	if _, _, found, _ := s.FindByEmail(ctx, "only-password@example.invalid"); found {
		t.Fatal("rollback removes accounts that only had a password")
	}
	if _, _, found, _ := s.FindByEmail(ctx, "person@example.invalid"); !found {
		t.Fatal("rollback must keep Google accounts")
	}
}

func TestPostgresCodes(t *testing.T) {
	s, _ := isolatedStore(t)
	ctx := t.Context()
	now := time.Date(2026, 12, 3, 9, 0, 0, 0, time.UTC)
	code := auth.Code{Email: "person@example.invalid", Purpose: auth.PurposeSignUp, Hash: make([]byte, 32), Name: "Name",
		PasswordHash: "$argon2id$x", Created: now, Expires: now.Add(10 * time.Minute)}
	if saved, err := s.SaveCode(ctx, code, now.Add(-time.Minute)); err != nil || !saved {
		t.Fatalf("SaveCode = %v", err)
	}
	if saved, err := s.SaveCode(ctx, code, now.Add(-time.Minute)); err != nil || saved {
		t.Fatal("a second code within the cooldown must not replace the first")
	}
	reset := code
	reset.Purpose, reset.PasswordHash = auth.PurposeReset, ""
	if saved, err := s.SaveCode(ctx, reset, now.Add(-time.Minute)); err != nil || !saved {
		t.Fatal("a reset code is kept apart from a sign-up code")
	}

	for attempt := 1; attempt <= 3; attempt++ {
		got, ok, err := s.UseCode(ctx, code.Email, code.Purpose, now, 3)
		if err != nil || !ok || got.Attempts != attempt || got.Name != "Name" || got.PasswordHash != "$argon2id$x" || len(got.Hash) != 32 {
			t.Fatalf("attempt %d: ok=%v attempts=%d err=%v", attempt, ok, got.Attempts, err)
		}
	}
	if _, ok, err := s.UseCode(ctx, code.Email, code.Purpose, now, 3); err != nil || ok {
		t.Fatal("a code with no attempts left must not be returned")
	}
	if _, ok, _ := s.UseCode(ctx, code.Email, auth.PurposeReset, now.Add(10*time.Minute), 3); ok {
		t.Fatal("an expired code must not be returned")
	}

	later := code
	later.Created, later.Expires = now.Add(2*time.Minute), now.Add(12*time.Minute)
	if saved, err := s.SaveCode(ctx, later, now.Add(time.Minute)); err != nil || !saved {
		t.Fatal("after the cooldown a new code replaces the old one")
	}
	if got, ok, _ := s.UseCode(ctx, code.Email, code.Purpose, now.Add(3*time.Minute), 3); !ok || got.Attempts != 1 {
		t.Fatal("a replaced code starts with fresh attempts")
	}
	if err := s.DeleteCode(ctx, code.Email, code.Purpose); err != nil {
		t.Fatal(err)
	}
	if _, ok, _ := s.UseCode(ctx, code.Email, code.Purpose, now.Add(3*time.Minute), 3); ok {
		t.Fatal("a deleted code must be gone")
	}
}

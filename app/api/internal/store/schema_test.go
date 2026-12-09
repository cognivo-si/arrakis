package store

import (
	"errors"
	"os"
	"regexp"
	"strconv"
	"testing"
)

// A new migration must move SchemaVersion with it, or /readyz would pass on a database without it.
func TestSchemaVersionMatchesNewestMigration(t *testing.T) {
	entries, err := os.ReadDir("../../../db/migrations")
	if err != nil {
		t.Fatal(err)
	}
	name := regexp.MustCompile(`^(\d+)_[a-z0-9_]+\.sql$`)
	newest := 0
	for _, entry := range entries {
		if match := name.FindStringSubmatch(entry.Name()); match != nil {
			version, _ := strconv.Atoi(match[1])
			newest = max(newest, version)
		}
	}
	if newest != SchemaVersion {
		t.Fatalf("SchemaVersion = %d, newest migration = %d", SchemaVersion, newest)
	}
}

func TestPostgresSchemaCheck(t *testing.T) {
	s, provider := isolatedStore(t)
	ctx := t.Context()
	if err := s.CheckSchema(ctx); err != nil {
		t.Fatalf("a fully migrated database must pass: %v", err)
	}
	if _, err := provider.DownTo(ctx, SchemaVersion-1); err != nil {
		t.Fatal(err)
	}
	if err := s.CheckSchema(ctx); !errors.Is(err, ErrSchemaBehind) {
		t.Fatalf("one migration behind = %v, want ErrSchemaBehind", err)
	}
	if err := s.Ready(ctx); !errors.Is(err, ErrSchemaBehind) {
		t.Fatal("/readyz must fail while the schema is behind")
	}
	if _, err := provider.Up(ctx); err != nil {
		t.Fatal(err)
	}
	if err := s.CheckSchema(ctx); err != nil {
		t.Fatalf("migrating again must pass: %v", err)
	}
	if _, err := s.pool.Exec(ctx, "DROP TABLE goose_db_version"); err != nil {
		t.Fatal(err)
	}
	if err := s.CheckSchema(ctx); !errors.Is(err, ErrSchemaBehind) {
		t.Fatalf("a database never migrated = %v, want ErrSchemaBehind", err)
	}
}

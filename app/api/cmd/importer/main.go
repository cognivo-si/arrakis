package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/jackc/pgx/v5"

	"github.com/sunnakh/huquqim-app/api/internal/release"
)

func main() {
	if err := run(context.Background(), os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "importer:", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string) error {
	if len(args) != 2 {
		return usage()
	}
	command, input := args[0], args[1]
	switch command {
	case "validate", "import":
		validator, err := release.NewValidator(contractsDir())
		if err != nil {
			return err
		}
		data, err := validator.Validate(input)
		if err != nil {
			return err
		}
		if command == "validate" {
			provisions, spans, rules, channels := data.Counts()
			fmt.Printf("valid: provisions=%d spans=%d rules=%d channels=%d\n", provisions, spans, rules, channels)
			return nil
		}
		conn, err := connect(ctx)
		if err != nil {
			return err
		}
		defer func() { _ = conn.Close(ctx) }()
		added, err := release.Import(ctx, conn, data)
		if err != nil {
			return err
		}
		if added {
			fmt.Println("imported release")
		} else {
			fmt.Println("release already imported")
		}
		return nil
	case "activate":
		conn, err := connect(ctx)
		if err != nil {
			return err
		}
		defer func() { _ = conn.Close(ctx) }()
		if err := release.Activate(ctx, conn, input); err != nil {
			return err
		}
		fmt.Println("activated release")
		return nil
	default:
		return usage()
	}
}

func usage() error {
	return errors.New("usage: importer validate <dir> | import <dir> | activate <release_id>")
}

func contractsDir() string {
	if dir := os.Getenv("CONTRACTS_DIR"); dir != "" {
		return dir
	}
	if _, err := os.Stat(filepath.Join("contracts", "release_manifest.schema.json")); err == nil {
		return "contracts"
	}
	return "../contracts"
}

func connect(ctx context.Context) (*pgx.Conn, error) {
	dsn := os.Getenv("DATABASE_URL")
	if dsn == "" {
		return nil, errors.New("DATABASE_URL is required")
	}
	conn, err := pgx.Connect(ctx, dsn)
	if err != nil {
		return nil, errors.New("database connection failed")
	}
	return conn, nil
}

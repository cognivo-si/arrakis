package main

import (
	"errors"
	"flag"
	"io"
	"log/slog"
	"net/http"
	"os"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/analyzestub"
)

func main() {
	if code := run(); code != "" {
		slog.Error("Analyze stub failed", "code", code)
		os.Exit(1)
	}
}

func run() string {
	flags := flag.NewFlagSet("analyzestub", flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	addr := flags.String("addr", "127.0.0.1:8081", "stub listen address")
	delay := flags.Duration("delay", 0, "response delay")
	failure := flags.String("fail", "", "failure mode: refuse, 500 or invalid-json")
	corpus := flags.String("corpus", "", "related_corpus.jsonl for demo retrieval candidates")
	general := flags.Bool("generate", false, "also serve the demo Generate endpoint")
	if err := flags.Parse(os.Args[1:]); errors.Is(err, flag.ErrHelp) {
		flags.SetOutput(os.Stdout)
		flags.PrintDefaults()
		return ""
	} else if err != nil || flags.NArg() != 0 {
		return "invalid_flags"
	}
	switch *failure {
	case "refuse":
		return ""
	case "", "500", "invalid-json":
	default:
		return "invalid_failure_mode"
	}
	if *delay < 0 {
		return "invalid_delay"
	}
	options := analyzestub.Options{Token: os.Getenv("ANALYZE_TOKEN"), Delay: *delay, Failure: *failure}
	if *general {
		options.GenerateSchema = contractPath("generate.schema.json")
	}
	if *corpus != "" {
		entries, err := analyzestub.LoadCorpus(*corpus)
		if err != nil {
			return "stub_corpus_load_failed"
		}
		options.Corpus = entries
	}
	handler, err := analyzestub.New(contractPath("analyze.schema.json"), options)
	if err != nil {
		return "stub_schema_load_failed"
	}
	server := &http.Server{Addr: *addr, Handler: handler, ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout: 10 * time.Second, WriteTimeout: 15 * time.Second, IdleTimeout: 60 * time.Second}
	if err := server.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		return "stub_listen_failed"
	}
	return ""
}

func contractPath(name string) string {
	if _, err := os.Stat("contracts/" + name); err == nil {
		return "contracts/" + name
	}
	return "../contracts/" + name
}

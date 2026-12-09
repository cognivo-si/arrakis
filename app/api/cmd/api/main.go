package main

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/sunnakh/huquqim-app/api/internal/analyze"
	"github.com/sunnakh/huquqim-app/api/internal/auth"
	"github.com/sunnakh/huquqim-app/api/internal/config"
	"github.com/sunnakh/huquqim-app/api/internal/generate"
	"github.com/sunnakh/huquqim-app/api/internal/httpapi"
	"github.com/sunnakh/huquqim-app/api/internal/mail"
	"github.com/sunnakh/huquqim-app/api/internal/state"
	"github.com/sunnakh/huquqim-app/api/internal/store"
)

func main() {
	if code := run(); code != "" {
		slog.Error("startup or shutdown failed", "code", code)
		os.Exit(1)
	}
}

func run() string {
	settings, err := config.Load()
	if err != nil {
		// Config errors name the variable and never include its value.
		slog.Error("configuration rejected", "detail", err.Error())
		return "invalid_config"
	}
	schemas, err := httpapi.LoadSchemas()
	if err != nil {
		return "guide_schema_load_failed"
	}
	codec, err := state.NewRotating(settings.StateTokenKey, settings.StateTokenKeyPrevious, settings.StateTokenTTL, schemas.State)
	if err != nil {
		return "state_codec_failed"
	}

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	pool, err := pgxpool.New(ctx, settings.DatabaseURL)
	if err != nil {
		return "database_pool_failed"
	}
	defer pool.Close()
	var remote analyze.Analyzer
	if settings.AnalyzeURL != "" {
		remote, err = analyze.NewV1(settings.AnalyzeURL, settings.AnalyzeToken, contractPath("analyze.schema.json"), nil)
		if err != nil {
			return "analyze_schema_load_failed"
		}
	}
	var generator generate.Generator
	if settings.GeneralAnswers {
		client, err := generate.New(settings.GenerateURL, settings.AnalyzeToken, contractPath("generate.schema.json"),
			settings.GenerateTimeout, nil)
		if err != nil {
			return "generate_schema_load_failed"
		}
		generator = client
	}
	repo := store.New(pool)
	// Refuse to serve against a database that is missing migrations: every signed-in request would fail.
	// An unreachable database is left to /readyz, as before.
	check, stopCheck := context.WithTimeout(ctx, 10*time.Second)
	schemaErr := repo.CheckSchema(check)
	stopCheck()
	if errors.Is(schemaErr, store.ErrSchemaBehind) {
		return "schema_behind"
	}
	var signIn *auth.Service
	if settings.GoogleClientID != "" || settings.EmailSignIn {
		config := auth.Config{ClientID: settings.GoogleClientID, ClientSecret: settings.GoogleClientSecret,
			RedirectURL: settings.GoogleRedirectURL, Required: settings.RequireSignIn, CookieSecure: settings.CookieSecure,
			PreviousSecret: settings.StateTokenKeyPrevious}
		if settings.EmailSignIn {
			mailer := mail.SMTP{Addr: settings.SMTPAddr, Username: settings.SMTPUsername, Password: settings.SMTPPassword,
				From: settings.MailFrom}
			config.Email = &auth.EmailConfig{Accounts: repo, Mailer: mailer,
				// The error can name the recipient, so only a code is logged.
				OnDeliveryError: func(error) { slog.Error("sign-in email not sent", "code", "mail_send_failed") }}
			// Codes are mailed after the reply, so a broken mail setup is invisible on the page. Say so at startup;
			// keep serving, because Google sign-in and the guide still work without mail.
			go func() {
				check, cancel := context.WithTimeout(ctx, 20*time.Second)
				defer cancel()
				if mailer.Check(check) != nil {
					slog.Error("mail server check failed; sign-in codes cannot be sent", "code", "mail_check_failed")
				}
			}()
		}
		signIn, err = auth.New(settings.StateTokenKey, repo, config)
		if err != nil {
			return "sign_in_setup_failed"
		}
	}
	handler := httpapi.New(repo, analyze.Chain{Remote: remote, Timeout: settings.AnalyzeTimeout}, codec, schemas, httpapi.Options{
		Generator: generator, GeneralOnly: !settings.GuidedAnswers, Auth: signIn, Origin: settings.AllowedOrigin, CookieSecure: settings.CookieSecure,
		AllowDraft: settings.AllowDraftRules, SessionPerMinute: settings.SessionPerMinute, IPPerMinute: settings.IPPerMinute,
	})
	// The write deadline must outlast Analyze plus the Generate call.
	server := &http.Server{Addr: settings.ListenAddr, Handler: handler, ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout: 10 * time.Second, WriteTimeout: max(15*time.Second, settings.GenerateTimeout+10*time.Second),
		IdleTimeout: 60 * time.Second}
	listen := make(chan error, 1)
	go func() { listen <- server.ListenAndServe() }()
	select {
	case err := <-listen:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			return "listen_failed"
		}
		return ""
	case <-ctx.Done():
		shutdown, stop := context.WithTimeout(context.Background(), 10*time.Second)
		defer stop()
		if err := server.Shutdown(shutdown); err != nil {
			return "shutdown_failed"
		}
		return ""
	}
}

// contractPath finds a vendored contract from the repository root or the api directory.
func contractPath(name string) string {
	if _, err := os.Stat("contracts/" + name); err == nil {
		return "contracts/" + name
	}
	return "../contracts/" + name
}

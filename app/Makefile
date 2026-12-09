GOLANGCI_LINT_VERSION := v2.15.0
NEXT_PUBLIC_API_BASE_URL ?= http://localhost:8080

.PHONY: check go-check web-check compose-check contracts-verify

check: go-check web-check compose-check

go-check:
	cd api && go build ./...
	cd api && go vet ./...
	cd api && go run github.com/golangci/golangci-lint/v2/cmd/golangci-lint@$(GOLANGCI_LINT_VERSION) run ./...
	cd api && go test -race -count=1 -v ./...

web-check:
	npm --prefix web run lint
	NEXT_PUBLIC_API_BASE_URL="$(NEXT_PUBLIC_API_BASE_URL)" npm --prefix web run typecheck
	npm --prefix web test
	NEXT_PUBLIC_API_BASE_URL="$(NEXT_PUBLIC_API_BASE_URL)" npm --prefix web run build

compose-check:
	docker compose --env-file .env.example -f db/docker-compose.yml config --quiet

contracts-verify:
	cd api && go test -count=1 -v ./internal/contracts -run '^TestVendoredSource$$'

package httpapi

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"mime"
	"net"
	"net/http"

	"github.com/sunnakh/huquqim-app/api/internal/auth"
)

const maxAuthBody = 4096

// emailRequest is every email sign-in body; each route reads the fields it needs and rejects any other key.
type emailRequest struct {
	Email    string `json:"email"`
	Name     string `json:"name"`
	Password string `json:"password"`
	Code     string `json:"code"`
	Locale   string `json:"locale"`
}

type signedInResponse struct {
	User auth.User `json:"user"`
}

// emailBody checks origin, media type and the per-address and per-IP budget, then decodes the body.
func (s *Server) emailBody(w http.ResponseWriter, r *http.Request, id string) (emailRequest, bool) {
	var input emailRequest
	if !s.origin(w, r, id) {
		return input, false
	}
	mimeType, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mimeType != "application/json" {
		fail(w, id, http.StatusUnsupportedMediaType, "unsupported_media_type")
		return input, false
	}
	raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxAuthBody))
	if _, tooLarge := errors.AsType[*http.MaxBytesError](err); tooLarge {
		fail(w, id, http.StatusRequestEntityTooLarge, "body_too_large")
		return input, false
	}
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err != nil || decoder.Decode(&input) != nil || decoder.More() {
		fail(w, id, http.StatusUnprocessableEntity, "invalid_request")
		return input, false
	}
	ip, _, _ := net.SplitHostPort(r.RemoteAddr)
	if ip == "" {
		ip = r.RemoteAddr
	}
	// Budget by address as well as IP, so one address cannot be guessed at from many IPs.
	address, _ := auth.NormalizeEmail(input.Email)
	if !s.authLimit.allow("email:"+address, ip, s.options.Now()) {
		// Five tries a minute per address: one more is allowed every 12 seconds.
		w.Header().Set("Retry-After", "12")
		fail(w, id, http.StatusTooManyRequests, "rate_limited")
		return input, false
	}
	return input, true
}

// emailResult maps a sign-in outcome to a response. Nothing about the address, code or password is logged.
func (s *Server) emailResult(w http.ResponseWriter, id string, user auth.User, err error) {
	switch {
	case err == nil:
		writeJSON(w, http.StatusOK, signedInResponse{User: user})
	case errors.Is(err, auth.ErrInvalidInput):
		fail(w, id, http.StatusUnprocessableEntity, "invalid_request")
	case errors.Is(err, auth.ErrBadCredentials):
		fail(w, id, http.StatusUnauthorized, "invalid_credentials")
	case errors.Is(err, auth.ErrWrongCode):
		fail(w, id, http.StatusUnauthorized, "invalid_code")
	case errors.Is(err, auth.ErrCodeExpired):
		fail(w, id, http.StatusGone, "code_expired")
	default:
		s.options.Logger.Error("email sign-in failed", "code", "email_sign_in_failed")
		fail(w, id, http.StatusServiceUnavailable, "unavailable")
	}
}

// codeSent answers a request that may have mailed a code. It is the same whether or not the address has an account.
func (s *Server) codeSent(w http.ResponseWriter, id string, err error) {
	if err != nil {
		s.emailResult(w, id, auth.User{}, err)
		return
	}
	w.WriteHeader(http.StatusAccepted)
}

func (s *Server) emailSignUp(w http.ResponseWriter, r *http.Request, id string) {
	if input, ok := s.emailBody(w, r, id); ok {
		s.codeSent(w, id, s.options.Auth.SignUp(r.Context(), input.Email, input.Name, input.Password, input.Locale))
	}
}

func (s *Server) emailVerify(w http.ResponseWriter, r *http.Request, id string) {
	if input, ok := s.emailBody(w, r, id); ok {
		user, err := s.options.Auth.ConfirmSignUp(r.Context(), w, input.Email, input.Code)
		s.emailResult(w, id, user, err)
	}
}

func (s *Server) emailSignIn(w http.ResponseWriter, r *http.Request, id string) {
	if input, ok := s.emailBody(w, r, id); ok {
		user, err := s.options.Auth.PasswordSignIn(r.Context(), w, input.Email, input.Password)
		s.emailResult(w, id, user, err)
	}
}

func (s *Server) emailReset(w http.ResponseWriter, r *http.Request, id string) {
	if input, ok := s.emailBody(w, r, id); ok {
		s.codeSent(w, id, s.options.Auth.RequestReset(r.Context(), input.Email, input.Locale))
	}
}

func (s *Server) emailResetConfirm(w http.ResponseWriter, r *http.Request, id string) {
	if input, ok := s.emailBody(w, r, id); ok {
		user, err := s.options.Auth.ConfirmReset(r.Context(), w, input.Email, input.Code, input.Password)
		s.emailResult(w, id, user, err)
	}
}

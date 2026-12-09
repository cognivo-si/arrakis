package httpapi

import (
	"net/http"

	"github.com/sunnakh/huquqim-app/api/internal/auth"
)

// meResponse tells the web app whether sign-in is needed, which ways are offered and who is signed in.
type meResponse struct {
	SignIn  string     `json:"sign_in"`
	Methods []string   `json:"methods"`
	User    *auth.User `json:"user"`
}

func (s *Server) me(w http.ResponseWriter, r *http.Request, id string) {
	if !s.origin(w, r, id) {
		return
	}
	body := meResponse{SignIn: "off", Methods: []string{}}
	if s.options.Auth != nil {
		body.SignIn = "optional"
		if s.options.Auth.GoogleEnabled() {
			body.Methods = append(body.Methods, "google")
		}
		if s.options.Auth.EmailEnabled() {
			body.Methods = append(body.Methods, "email")
		}
		if s.options.Auth.Required() {
			body.SignIn = "required"
		}
		user, signedIn, err := s.options.Auth.User(r)
		if err != nil {
			fail(w, id, http.StatusServiceUnavailable, "unavailable")
			return
		}
		if signedIn {
			body.User = &user
		}
	}
	writeJSON(w, http.StatusOK, body)
}

// signInStart is a top-level navigation from the web app, so it has no Origin to check;
// the state cookie it sets is what binds the callback to this browser.
func (s *Server) signInStart(w http.ResponseWriter, r *http.Request, _ string) {
	s.options.Auth.Start(w, r)
}

func (s *Server) signInCallback(w http.ResponseWriter, r *http.Request, _ string) {
	// The marker lets the web gate stop instead of looping when the browser drops the session cookie.
	target := s.options.Origin + "/guide?sign_in=ok"
	if err := s.options.Auth.Callback(w, r); err != nil {
		// The reason stays private: Google's error text and the code never reach logs or the URL.
		s.options.Logger.Warn("sign-in failed", "code", "sign_in_failed")
		target = s.options.Origin + "/guide?sign_in=failed"
	}
	http.Redirect(w, r, target, http.StatusSeeOther)
}

func (s *Server) signOut(w http.ResponseWriter, r *http.Request, id string) {
	if !s.origin(w, r, id) {
		return
	}
	s.options.Auth.SignOut(w)
	w.WriteHeader(http.StatusNoContent)
}

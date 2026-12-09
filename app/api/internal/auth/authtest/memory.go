// Package authtest holds in-memory account storage and a recording mailer for sign-in tests.
package authtest

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/sunnakh/huquqim-app/api/internal/auth"
)

type account struct {
	user                auth.User
	googleSub, password string
}

// Memory mirrors the Postgres store's account and code rules.
type Memory struct {
	mu       sync.Mutex
	accounts []*account
	codes    map[string]auth.Code
}

func NewMemory() *Memory { return &Memory{codes: map[string]auth.Code{}} }

func (m *Memory) byEmail(email string) *account {
	for _, a := range m.accounts {
		if strings.EqualFold(a.user.Email, email) {
			return a
		}
	}
	return nil
}

func (m *Memory) add(email, name string) *account {
	a := &account{user: auth.User{ID: fmt.Sprintf("user-%d", len(m.accounts)+1), Email: email, Name: name}}
	m.accounts = append(m.accounts, a)
	return a
}

func (m *Memory) UpsertGoogleUser(_ context.Context, subject, email, name string) (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, a := range m.accounts {
		if a.googleSub == subject {
			a.user.Name = name
			return a.user.ID, nil
		}
	}
	if a := m.byEmail(email); a != nil && a.googleSub == "" {
		a.googleSub = subject
		return a.user.ID, nil
	}
	a := m.add(email, name)
	a.googleSub = subject
	return a.user.ID, nil
}

func (m *Memory) LoadUser(_ context.Context, id string) (auth.User, bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, a := range m.accounts {
		if a.user.ID == id {
			user := a.user
			user.Methods = []string{}
			if a.googleSub != "" {
				user.Methods = append(user.Methods, "google")
			}
			if a.password != "" {
				user.Methods = append(user.Methods, "email")
			}
			return user, true, nil
		}
	}
	return auth.User{}, false, nil
}

func (m *Memory) FindByEmail(_ context.Context, email string) (string, string, bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if a := m.byEmail(email); a != nil {
		return a.user.ID, a.password, true, nil
	}
	return "", "", false, nil
}

func (m *Memory) SaveCode(_ context.Context, c auth.Code, notBefore time.Time) (bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	key := c.Email + "/" + c.Purpose
	if old, ok := m.codes[key]; ok && old.Created.After(notBefore) {
		return false, nil
	}
	c.Attempts = 0
	m.codes[key] = c
	return true, nil
}

func (m *Memory) UseCode(_ context.Context, email, purpose string, now time.Time, maxAttempts int) (auth.Code, bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	key := email + "/" + purpose
	c, ok := m.codes[key]
	if !ok || !c.Expires.After(now) || c.Attempts >= maxAttempts {
		return auth.Code{}, false, nil
	}
	c.Attempts++
	m.codes[key] = c
	return c, true, nil
}

func (m *Memory) DeleteCode(_ context.Context, email, purpose string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.codes, email+"/"+purpose)
	return nil
}

func (m *Memory) CreateEmailUser(_ context.Context, email, name, hash string) (string, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	a := m.byEmail(email)
	if a == nil {
		a = m.add(email, name)
	}
	a.password = hash
	return a.user.ID, nil
}

func (m *Memory) SetPassword(_ context.Context, id, hash string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, a := range m.accounts {
		if a.user.ID == id {
			a.password = hash
		}
	}
	return nil
}

// Mail is one message the Mailer accepted.
type Mail struct{ To, Subject, Body string }

// Mailer records messages instead of sending them.
type Mailer struct {
	mu   sync.Mutex
	Sent []Mail
}

func (m *Mailer) Send(_ context.Context, to, subject, body string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.Sent = append(m.Sent, Mail{to, subject, body})
	return nil
}

func (m *Mailer) Count() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.Sent)
}

var codePattern = regexp.MustCompile(`\b\d{6}\b`)

// LastCode returns the six-digit code in the newest message.
func (m *Mailer) LastCode() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.Sent) == 0 {
		return ""
	}
	return codePattern.FindString(m.Sent[len(m.Sent)-1].Body)
}

// Inline runs deliveries before the call returns, so tests can read the mail at once.
func Inline(send func()) { send() }

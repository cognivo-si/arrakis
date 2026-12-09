package httpapi

import (
	"sync"
	"time"
)

type bucket struct {
	tokens float64
	at     time.Time
}

type limiter struct {
	mu                    sync.Mutex
	sessions, addresses   map[string]bucket
	sessionLimit, ipLimit int
	lastClean             time.Time
}

func newLimiter(session, ip int) *limiter {
	return &limiter{sessions: make(map[string]bucket), addresses: make(map[string]bucket), sessionLimit: session, ipLimit: ip}
}

func (l *limiter) allow(session, address string, now time.Time) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	if now.Sub(l.lastClean) >= time.Minute {
		for _, table := range []map[string]bucket{l.sessions, l.addresses} {
			for key, value := range table {
				if now.Sub(value.at) >= 2*time.Minute {
					delete(table, key)
				}
			}
		}
		l.lastClean = now
	}
	// Charge the IP first so fresh session cookies cannot bypass its budget.
	return use(l.addresses, address, l.ipLimit, now) && use(l.sessions, session, l.sessionLimit, now)
}

func use(table map[string]bucket, id string, limit int, now time.Time) bool {
	const maxEntries = 65536
	b, exists := table[id]
	if !exists {
		if len(table) >= maxEntries {
			return false
		}
		b.tokens = float64(limit)
	} else {
		b.tokens = min(float64(limit), b.tokens+max(0, now.Sub(b.at).Minutes())*float64(limit))
	}
	b.at = now
	ok := b.tokens >= 1
	if ok {
		b.tokens--
	}
	table[id] = b
	return ok
}

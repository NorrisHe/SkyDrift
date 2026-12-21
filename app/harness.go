// Package app owns the local commit point. The init target is an in-memory editor.
package app

import (
	"strings"
	"sync"

	p "skydrift/protocol"
)

type Harness struct {
	mu                  sync.Mutex
	epoch, version, seq uint64
	frozen              bool
	doc                 strings.Builder
	last                p.Event
	lastAction          p.Event
}

func New() *Harness { return &Harness{epoch: 1, version: 1} }

func (h *Harness) Snapshot() (string, uint64) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.doc.String(), h.version
}

func (h *Harness) Observe(text string, pts int64) p.Event {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.seq++
	return p.Event{Kind: p.Observe, Epoch: h.epoch, Seq: h.seq, Version: h.version, PTS: pts, Text: text}
}

func (h *Harness) Freeze() { h.mu.Lock(); h.frozen = true; h.mu.Unlock() }

func (h *Harness) Flush() p.Event {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.frozen = true
	h.epoch++
	return p.Event{Kind: p.Flush, Epoch: h.epoch, Version: h.version}
}

func (h *Harness) Resume(epoch uint64) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	if epoch != h.epoch {
		return false
	}
	h.frozen = false
	return true
}

// Commit and Freeze share a lock. At most one observation may be outstanding.
// Replaying the last identical request returns its receipt without writing twice.
func (h *Harness) Commit(a p.Event) p.Event {
	h.mu.Lock()
	defer h.mu.Unlock()
	r := a
	r.Kind = p.Result
	r.Text = "rejected"
	if a.Kind != p.Action || a.Epoch != h.epoch || a.Seq == 0 {
		return r
	}
	if a == h.lastAction {
		return h.last
	}
	if h.frozen || a.Seq != h.seq || a.Version != h.version || a.Seq <= h.last.Seq {
		return r
	}
	h.doc.WriteString(a.Text)
	h.version++
	r.Version = h.version
	r.Text = "applied"
	h.lastAction = a
	h.last = r
	return r
}

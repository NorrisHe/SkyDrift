package app

import (
	"testing"

	p "skydrift/protocol"
)

func TestBarrier(t *testing.T) {
	h := New()
	a := h.Observe("a", 0)
	a.Kind = p.Action
	if h.Commit(a).Text != "applied" || h.Commit(a).Text != "applied" {
		t.Fatal("receipt")
	}
	b := h.Observe("b", 1)
	b.Kind = p.Action
	h.Freeze()
	if h.Commit(b).Text != "rejected" {
		t.Fatal("freeze")
	}
	f := h.Flush()
	if h.Resume(1) || !h.Resume(f.Epoch) || h.Commit(b).Text != "rejected" {
		t.Fatal("epoch")
	}
	c := h.Observe("c", 2)
	c.Kind = p.Action
	c.Version--
	if h.Commit(c).Text != "rejected" {
		t.Fatal("version")
	}
	if doc, _ := h.Snapshot(); doc != "a" {
		t.Fatal(doc)
	}
}

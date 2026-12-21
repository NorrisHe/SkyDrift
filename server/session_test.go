package server

import (
	"testing"

	p "skydrift/protocol"
)

func TestInvalidTransition(t *testing.T) {
	s := State{Epoch: 1}
	for _, e := range []p.Event{{Kind: p.Flush, Epoch: 3}, {Kind: p.Result, Epoch: 1}, {Kind: p.Observe, Epoch: 1, Seq: 1}} {
		if s.Accept(e) {
			t.Fatal(e)
		}
	}
}

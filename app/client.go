package app

import (
	"errors"
	"time"

	"skydrift/internal/clock"
	p "skydrift/protocol"
)

type Sample struct{ FirstDelta, Commit, Complete time.Duration }

// Run measures a full request including the receipt round trip with a single local clock.
func Run(l p.Link, h *Harness, text string, origin time.Duration) (Sample, error) {
	var s Sample
	t := clock.Now()
	req := h.Observe(text, (t - origin).Microseconds())
	if err := l.Send(req); err != nil {
		return s, err
	}
	var committed bool
	for {
		e, err := l.Receive()
		if err != nil {
			return s, err
		}
		if e.Epoch != req.Epoch || e.Seq != req.Seq || e.PTS != req.PTS {
			return s, errors.New("unexpected event identity")
		}
		switch e.Kind {
		case p.Delta:
			if s.FirstDelta == 0 {
				s.FirstDelta = clock.Now() - t
			}
		case p.Action:
			r := h.Commit(e)
			s.Commit = clock.Now() - t
			if r.Text != "applied" {
				return s, errors.New("commit rejected")
			}
			committed = true
			if err := l.Send(r); err != nil {
				return s, err
			}
		case p.Done:
			if !committed || e.Text != "applied" {
				return s, errors.New("missing receipt")
			}
			s.Complete = clock.Now() - t
			return s, nil
		default:
			return s, errors.New("unexpected event: " + string(e.Kind))
		}
	}
}

// Package inference defines a cancellable stream per observation.
// Engines must stop on context cancellation, call emit serially and never retain it.
package inference

import (
	"context"
	"strings"
	"time"
)

type Engine interface {
	Stream(context.Context, string, func(string) error) error
}

// Replay is deterministic and never calls a model.
type Replay struct{ Delay time.Duration }

func (r Replay) Stream(ctx context.Context, s string, emit func(string) error) error {
	for _, part := range strings.SplitAfter(s, " ") {
		if r.Delay > 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(r.Delay):
			}
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := emit(part); err != nil {
			return err
		}
	}
	return nil
}

// Package server serializes transitions per connection. Never execute device actions here.
package server

import (
	"context"
	"errors"
	"strings"

	"skydrift/inference"
	p "skydrift/protocol"
)

var ErrProtocol = errors.New("invalid session transition")

type State struct {
	Epoch, Seq uint64
	phase      p.Kind
}

func (s *State) Accept(e p.Event) bool {
	switch e.Kind {
	case p.Flush:
		if e.Epoch != s.Epoch+1 {
			return false
		}
		s.Epoch = e.Epoch
		s.phase = ""
		return true
	case p.Observe:
		if e.Epoch != s.Epoch || s.phase != "" || e.Seq <= s.Seq || e.Version == 0 {
			return false
		}
		s.Seq = e.Seq
		s.phase = p.Observe
		return true
	case p.Result:
		if s.phase != p.Action || e.Seq != s.Seq || e.Epoch != s.Epoch {
			return false
		}
		s.phase = ""
		return true
	}
	return false
}

func Serve(parent context.Context, l p.Link, engine inference.Engine) error {
	ctx, stop := context.WithCancel(parent)
	defer stop()
	defer l.Close()
	in := make(chan p.Event)
	out := make(chan p.Event, 8)
	go func() {
		defer close(in)
		for {
			e, err := l.Receive()
			if err != nil {
				return
			}
			select {
			case in <- e:
			case <-ctx.Done():
				return
			}
		}
	}()
	state := State{Epoch: 1}
	if err := l.Send(p.Event{Kind: p.Hello, Epoch: 1}); err != nil {
		return err
	}
	var cancel context.CancelFunc
	defer func() {
		if cancel != nil {
			cancel()
		}
	}()
	for {
		var send p.Event
		select {
		case <-ctx.Done():
			return ctx.Err()
		case e, ok := <-in:
			if !ok {
				return nil
			}
			if e.Epoch < state.Epoch {
				continue
			}
			if !state.Accept(e) {
				return ErrProtocol
			}
			switch e.Kind {
			case p.Observe:
				cancel = startStream(ctx, engine, e, out)
				continue
			case p.Flush:
				if cancel != nil {
					cancel()
				}
				send = e
				send.Kind = p.Ack
			case p.Result:
				send = e
				send.Kind = p.Done
			}
		case e := <-out:
			if e.Epoch != state.Epoch || e.Seq != state.Seq || state.phase != p.Observe {
				continue
			}
			if e.Kind == p.Action || e.Kind == p.Fault {
				cancel()
				state.phase = e.Kind
			}
			send = e
		}
		if err := l.Send(send); err != nil {
			return err
		}
		if send.Kind == p.Fault {
			return errors.New("stream failed")
		}
	}
}

func generate(ctx context.Context, engine inference.Engine, e p.Event, out chan<- p.Event) {
	push := func(k p.Kind, s string) error {
		v := e
		v.Kind = k
		v.Text = s
		select {
		case out <- v:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	var b strings.Builder
	err := engine.Stream(ctx, e.Text, func(part string) error {
		if b.Len()+len(part) > 32768 {
			return errors.New("output limit")
		}
		b.WriteString(part)
		return push(p.Delta, part)
	})
	if err != nil {
		if ctx.Err() == nil {
			push(p.Fault, "inference failed")
		}
		return
	}
	push(p.Action, b.String())
}

func startStream(parent context.Context, engine inference.Engine, e p.Event, out chan<- p.Event) context.CancelFunc {
	ctx, cancel := context.WithCancel(parent)
	go func() {
		defer cancel()
		generate(ctx, engine, e, out)
	}()
	return cancel
}

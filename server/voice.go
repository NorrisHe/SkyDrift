package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"time"

	"skydrift/inference"
	p "skydrift/protocol"
)

type Speech interface {
	Transcribe(context.Context, func(string) error) (string, error)
}

// A single speech turn, with one outstanding tool at a time. Only the device
// may confirm success. Disconnect and Flush cancel both model requests.
func Voice(parent context.Context, l p.Link, asr Speech, planner inference.Planner) (failure error) {
	ctx, cancel := context.WithTimeout(parent, 90*time.Second)
	defer cancel()
	defer l.Close()
	req, err := l.Receive()
	if err != nil {
		return err
	}
	if req.Kind != p.Observe || req.Epoch != 1 || req.Seq != 1 || req.Version != 1 {
		return ErrProtocol
	}
	var obs p.Observation
	if json.Unmarshal([]byte(req.Text), &obs.Notes) != nil || obs.Notes == nil {
		return ErrProtocol
	}
	in := make(chan p.Event)
	go func() {
		defer cancel()
		for {
			e, err := l.Receive()
			if err != nil {
				return
			}
			if e.Kind == p.Flush && e.Epoch == req.Epoch+1 {
				return
			}
			select {
			case in <- e:
			case <-ctx.Done():
				return
			}
		}
	}()
	e := req
	send := func(k p.Kind, text string) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		e.Kind = k
		e.Text = text
		return l.Send(e)
	}
	// KCP transmits asynchronously. Keep the session alive until the terminal
	// event has reached the app, including on planner failure.
	terminal := func(k p.Kind, text string) error {
		if err := send(k, text); err != nil {
			return err
		}
		select {
		case ack := <-in:
			if ack.Kind != p.Ack || ack.Epoch != e.Epoch || ack.Seq != e.Seq {
				return ErrProtocol
			}
			return nil
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(2 * time.Second):
			return errors.New("terminal ack timeout")
		}
	}
	stage := "transcription"
	defer func() {
		if failure != nil && ctx.Err() == nil {
			_ = terminal(p.Fault, stage+" failed")
		}
	}()
	goal, err := asr.Transcribe(ctx, func(s string) error { return send(p.Preview, s) })
	if err != nil {
		return fmt.Errorf("transcription: %w", err)
	}
	if err = send(p.Transcript, goal); err != nil {
		return err
	}
	stage = "planning"
	obs.Goal = goal
	for i := 0; i < 12; i++ {
		stepCtx, stop := context.WithTimeout(ctx, 20*time.Second)
		op, err := planner.Next(stepCtx, obs)
		stop()
		if err != nil {
			return err
		}
		switch op.Tool {
		case "done":
			if len(obs.History) == 0 {
				return errors.New("no operation confirmed")
			}
			return terminal(p.Done, "completed")
		case "create", "append":
		default:
			stage = "unsupported operation"
			return errors.New("unsupported operation")
		}
		if len(obs.History) > 0 && op == obs.History[len(obs.History)-1] {
			return errors.New("planner repeated last action")
		}
		data, _ := json.Marshal(op)
		if err = send(p.Step, string(data)); err != nil {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case r := <-in:
			if r.Kind != p.Receipt || r.Seq != e.Seq || r.Version != e.Version+1 || r.Epoch != e.Epoch || r.PTS != e.PTS {
				return ErrProtocol
			}
			var actual p.Notes
			if json.Unmarshal([]byte(r.Text), &actual) != nil {
				return ErrProtocol
			}
			_, exists := obs.Notes[op.Name]
			if op.Tool == "create" && !exists {
				obs.Notes[op.Name] = []string{}
			} else if op.Tool == "append" && exists {
				obs.Notes[op.Name] = append(obs.Notes[op.Name], op.Text)
			} else {
				return ErrProtocol
			}
			if !reflect.DeepEqual(actual, obs.Notes) {
				return errors.New("device readback differs from requested operation")
			}
			obs.Notes = actual
			obs.History = append(obs.History, op)
			e.Seq++
			e.Version = r.Version
		}
	}
	return errors.New("step budget exhausted")
}

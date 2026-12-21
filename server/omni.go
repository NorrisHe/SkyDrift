package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"time"

	p "skydrift/protocol"
	"skydrift/transport/media"
)

// One session owns one slot through audio, planning and device receipts.
// The GPU admits one request at a time. A second session can wait or cancel.
var omniSessions = make(chan struct{}, 2)
var gpu = make(chan struct{}, 1)

func Omni(ctx context.Context, l p.Link, pcm <-chan []byte, url string) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	defer l.Close()
	stop := context.AfterFunc(ctx, func() { l.Close() })
	defer stop()
	in := make(chan p.Event, 1)
	go func() {
		for {
			e, err := l.Receive()
			if err != nil {
				cancel()
				return
			}
			select {
			case in <- e:
			case <-ctx.Done():
				return
			}
			if e.Kind == p.Ack {
				return
			}
		}
	}()
	var first p.Event
	select {
	case first = <-in:
	case <-ctx.Done():
		return ctx.Err()
	}
	if first.Kind != p.Observe || first.Epoch != 1 || first.Seq != 1 || first.Version != 1 || first.Text != "" {
		return ErrProtocol
	}
	fail := func(e p.Event, err error) error {
		e.Kind, e.Text = p.Fault, err.Error()
		if sendErr := l.Send(e); sendErr != nil {
			return sendErr
		}
		select {
		case ack := <-in:
			if ack.Kind != p.Ack || !p.SameObservation(ack, e) {
				return ErrProtocol
			}
		case <-ctx.Done():
		case <-time.After(2 * time.Second):
		}
		return err
	}
	select {
	case omniSessions <- struct{}{}:
		defer func() { <-omniSessions }()
	default:
		return fail(first, errors.New("Omni busy"))
	}
	var audio []byte
read:
	for {
		select {
		case e := <-in:
			if e.Kind == p.Flush && e.Epoch == first.Epoch+1 {
				return context.Canceled
			}
			return ErrProtocol
		case <-ctx.Done():
			return ctx.Err()
		case b, ok := <-pcm:
			if !ok {
				return fail(first, errors.New("incomplete audio"))
			}
			if b == nil {
				break read
			}
			if len(b) != media.FrameBytes || len(audio) >= media.MaxFrames*media.FrameBytes {
				return ErrProtocol
			}
			audio = append(audio, b...)
		}
	}
	if len(audio) == 0 {
		return ErrProtocol
	}

	// Only the session loop changes state. A new snapshot replaces pending
	// work and invalidates the result of an already running request.
	type result struct {
		base   p.Event
		action string
		err    error
	}
	ready := make(chan result, 1)
	current := first
	pending, issued, frozen := true, false, false
	var running context.CancelFunc
	defer func() {
		if running != nil {
			running()
		}
	}()
	for {
		if pending && running == nil {
			job, stopJob := context.WithTimeout(ctx, 12*time.Second)
			running = stopJob
			pending = false
			go func(e p.Event) {
				action, err := decide(job, url, audio, e.Text)
				ready <- result{e, action, err}
			}(current)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case e := <-in:
			if e.Epoch < current.Epoch {
				continue
			}
			switch e.Kind {
			case p.Flush:
				if e.Epoch != current.Epoch+1 {
					return ErrProtocol
				}
				return context.Canceled
			case p.Ack:
				if !issued || current.Seq != 3 || !p.SameObservation(e, current) {
					return ErrProtocol
				}
				return nil
			case p.Freeze:
				if frozen || current.Seq < 2 || e.Seq != current.Seq || e.Epoch != current.Epoch+1 || e.Version != current.Version {
					return ErrProtocol
				}
				current = e
				frozen, pending, issued = true, false, false
			case p.Observe:
				next := e.Seq == current.Seq+1 && issued && !frozen
				if e.Epoch != current.Epoch || e.Seq < 2 || e.Seq > 3 || (!next && e.Seq != current.Seq) || e.Version <= current.Version || e.PTS < current.PTS || e.Text == "" {
					return ErrProtocol
				}
				current = e
				frozen, pending, issued = false, true, false
			default:
				return ErrProtocol
			}
			if running != nil {
				running()
			}
		case r := <-ready:
			running()
			running = nil
			if frozen || !p.SameObservation(r.base, current) {
				continue
			}
			if r.err != nil {
				return fail(current, errors.New("Omni inference failed"))
			}
			if r.action != []string{"OPEN", "STAR", "DONE"}[current.Seq-1] {
				return fail(current, errors.New("unexpected Omni action: "+r.action))
			}
			reply := current
			reply.Kind, reply.Text = p.Step, r.action
			if err := l.Send(reply); err != nil {
				return err
			}
			issued = true
		}
	}
}

func decide(ctx context.Context, url string, pcm []byte, frame string) (string, error) {
	select {
	case gpu <- struct{}{}:
		defer func() { <-gpu }()
	case <-ctx.Done():
		return "", ctx.Err()
	}
	instruction := "Listen to the audio. Reply OPEN only if the speaker wants to draw a five-pointed star in Paint. For any other request or silence reply REJECT."
	if frame != "" {
		instruction = "Paint is already open. This image is its current canvas. Inspect the pixels. If the requested five-pointed star is already drawn, reply DONE. If the canvas is blank white and the user wants a star, reply STAR to draw it. Otherwise reply REJECT."
	}
	body, _ := json.Marshal(map[string]any{"pcm": pcm, "frame": frame, "instruction": instruction})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	// A cancelled request may still be finishing its last CUDA kernel.
	for err == nil && resp.StatusCode == http.StatusTooManyRequests {
		resp.Body.Close()
		select {
		case <-ctx.Done():
			return "", ctx.Err()
		case <-time.After(50 * time.Millisecond):
		}
		req = req.Clone(ctx)
		req.Body, err = req.GetBody()
		if err != nil {
			return "", err
		}
		resp, err = http.DefaultClient.Do(req)
	}
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return "", errors.New(resp.Status)
	}
	var action string
	b, err := io.ReadAll(io.LimitReader(resp.Body, 128))
	if err != nil {
		return "", err
	}
	err = json.Unmarshal(b, &action)
	return action, err
}

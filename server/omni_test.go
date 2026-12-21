package server

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	p "skydrift/protocol"
	"skydrift/transport"
	"skydrift/transport/media"
)

func TestOmni(t *testing.T) {
	for _, cancel := range []bool{false, true} {
		started := make(chan struct{}, 1)
		actions := []string{"OPEN", "STAR", "DONE"}
		backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var input struct {
				PCM   []byte
				Frame string
			}
			if err := json.NewDecoder(r.Body).Decode(&input); err != nil || len(input.PCM) != media.FrameBytes || input.PCM[1] != 42 {
				t.Error("missing original audio")
				http.Error(w, "media", 400)
				return
			}
			if cancel {
				started <- struct{}{}
				select {
				case <-r.Context().Done():
				case <-time.After(2 * time.Second):
					t.Error("request not cancelled")
				}
				return
			}
			json.NewEncoder(w).Encode(map[string]string{"": "OPEN", "blank": "STAR", "star": "DONE"}[input.Frame])
		}))
		a, b := net.Pipe()
		client := transport.Wrap(a)
		pcm := make(chan []byte, 2)
		frame := make([]byte, media.FrameBytes)
		frame[1] = 42
		pcm <- frame
		pcm <- nil
		done := make(chan error, 1)
		ctx, stop := context.WithTimeout(t.Context(), 4*time.Second)
		go func() { done <- Omni(ctx, transport.Wrap(b), pcm, backend.URL) }()
		for i, frame := range []string{"", "blank", "star"} {
			e := p.Event{Kind: p.Observe, Epoch: 1, Seq: uint64(i + 1), Version: uint64(i + 1), Text: frame}
			if err := client.Send(e); err != nil {
				t.Fatal(err)
			}
			if cancel {
				select {
				case <-started:
				case <-ctx.Done():
					t.Fatal(ctx.Err())
				}
				if err := client.Send(p.Event{Kind: p.Flush, Epoch: 2}); err != nil {
					t.Fatal(err)
				}
				break
			}
			got, err := client.Receive()
			if err != nil || got.Kind != p.Step || got.Seq != e.Seq || got.Text != actions[i] {
				t.Fatal(got, err)
			}
		}
		if !cancel {
			if err := client.Send(p.Event{Kind: p.Ack, Epoch: 1, Seq: 3, Version: 3}); err != nil {
				t.Fatal(err)
			}
		}
		if err := <-done; (err != nil) != cancel {
			t.Fatal(err)
		}
		stop()
		client.Close()
		backend.Close()
	}
}

func TestOmniLatestFrame(t *testing.T) {
	started := make(chan struct{})
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var obs struct{ Frame string }
		if err := json.NewDecoder(r.Body).Decode(&obs); err != nil {
			t.Error(err)
			return
		}
		switch obs.Frame {
		case "":
			json.NewEncoder(w).Encode("OPEN")
		case "obsolete":
			close(started)
			select {
			case <-r.Context().Done():
			case <-time.After(2 * time.Second):
				t.Error("stale inference still running")
			}
		case "fresh":
			json.NewEncoder(w).Encode("STAR")
		default:
			t.Error(obs.Frame)
		}
	}))
	defer backend.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
	defer cancel()
	a, b := net.Pipe()
	client := transport.Wrap(a)
	defer client.Close()
	audio := make(chan []byte, 2)
	audio <- make([]byte, media.FrameBytes)
	audio <- nil
	done := make(chan error, 1)
	go func() { done <- Omni(ctx, transport.Wrap(b), audio, backend.URL) }()
	send := func(e p.Event) {
		if err := client.Send(e); err != nil {
			t.Fatal(err)
		}
	}
	send(p.Event{Kind: p.Observe, Epoch: 1, Seq: 1, Version: 1})
	if e, err := client.Receive(); err != nil || e.Text != "OPEN" {
		t.Fatal(e, err)
	}
	send(p.Event{Kind: p.Observe, Epoch: 1, Seq: 2, Version: 2, Text: "obsolete"})
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	send(p.Event{Kind: p.Freeze, Epoch: 2, Seq: 2, Version: 2})
	send(p.Event{Kind: p.Observe, Epoch: 2, Seq: 2, Version: 3, Text: "fresh"})
	got, err := client.Receive()
	if err != nil || got.Text != "STAR" || got.Epoch != 2 || got.Version != 3 {
		t.Fatal(got, err)
	}
	send(p.Event{Kind: p.Flush, Epoch: 3})
	if err = <-done; err != context.Canceled {
		t.Fatal(err)
	}
}

func TestOmniOverload(t *testing.T) {
	for i := 0; i < cap(omniSessions); i++ {
		omniSessions <- struct{}{}
		defer func() { <-omniSessions }()
	}
	a, b := net.Pipe()
	client := transport.Wrap(a)
	defer client.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- Omni(ctx, transport.Wrap(b), nil, "") }()
	if err := client.Send(p.Event{Kind: p.Observe, Epoch: 1, Seq: 1, Version: 1}); err != nil {
		t.Fatal(err)
	}
	got, err := client.Receive()
	if err != nil || got.Kind != p.Fault || got.Text != "Omni busy" {
		t.Fatal(got, err)
	}
	got.Kind = p.Ack
	if err = client.Send(got); err != nil {
		t.Fatal(err)
	}
	if err = <-done; err == nil || ctx.Err() != nil {
		t.Fatal(err)
	}
}

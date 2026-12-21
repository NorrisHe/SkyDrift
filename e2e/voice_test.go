package e2e

import (
	"context"
	"errors"
	"net"
	"os"
	"path/filepath"
	"testing"

	"skydrift/app"
	p "skydrift/protocol"
	"skydrift/server"
	"skydrift/transport"
)

type speech struct{}

func (speech) Transcribe(ctx context.Context, emit func(string) error) (string, error) {
	return "create list", emit("draft")
}

type next func(p.Observation) (p.Operation, error)

func (f next) Next(_ context.Context, o p.Observation) (p.Operation, error) { return f(o) }

func TestVoice(t *testing.T) {
	for _, fail := range []bool{false, true} {
		a, b := net.Pipe()
		client := transport.Wrap(a)
		planner := next(func(o p.Observation) (p.Operation, error) {
			if fail {
				return p.Operation{}, errors.New("offline")
			}
			if o.Goal != "create list" {
				return p.Operation{}, errors.New("partial used as goal")
			}
			if _, ok := o.Notes["list"]; !ok {
				return p.Operation{Tool: "create", Name: "list"}, nil
			}
			if len(o.Notes["list"]) == 0 {
				return p.Operation{Tool: "append", Name: "list", Text: "milk"}, nil
			}
			return p.Operation{Tool: "done"}, nil
		})
		done := make(chan error, 1)
		go func() { done <- server.Voice(t.Context(), transport.Wrap(b), speech{}, planner) }()
		n, err := app.NewNotes(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		err = n.Run(t.Context(), client)
		client.Close()
		if (err != nil) != fail || (<-done != nil) != fail {
			t.Fatal(err)
		}
		if fail {
			if len(n.State) != 0 {
				t.Fatal("unexpected write")
			}
			continue
		}
		data, err := os.ReadFile(filepath.Join(n.Root, "list.txt"))
		if err != nil || string(data) != "milk\n" {
			t.Fatal(err, string(data))
		}
	}
}

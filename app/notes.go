package app

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"unicode"

	"skydrift/internal/clock"
	p "skydrift/protocol"
)

type Notes struct {
	Root  string
	State p.Notes
}

func NewNotes(parent string) (*Notes, error) {
	dir, err := os.MkdirTemp(parent, "voice-")
	if err != nil {
		return nil, err
	}
	return &Notes{Root: dir, State: p.Notes{}}, nil
}

func (n *Notes) read() (p.Notes, error) {
	entries, err := os.ReadDir(n.Root)
	if err != nil {
		return nil, err
	}
	state := p.Notes{}
	for _, entry := range entries {
		if !entry.Type().IsRegular() || !strings.HasSuffix(entry.Name(), ".txt") {
			return nil, errors.New("unexpected workspace entry")
		}
		b, err := os.ReadFile(filepath.Join(n.Root, entry.Name()))
		if err != nil {
			return nil, err
		}
		lines := []string{}
		if len(b) > 0 {
			lines = strings.Split(strings.TrimSuffix(string(b), "\n"), "\n")
		}
		state[strings.TrimSuffix(entry.Name(), ".txt")] = lines
	}
	return state, nil
}

func (n *Notes) Apply(ctx context.Context, op p.Operation) error {
	if len(op.Name) > 120 || strings.TrimSpace(op.Name) == "" || !filepath.IsLocal(op.Name+".txt") {
		return errors.New("invalid title")
	}
	for _, r := range op.Name {
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) && !strings.ContainsRune(" _-", r) {
			return errors.New("invalid title character")
		}
	}
	before, err := n.read()
	if err != nil {
		return err
	}
	if !reflect.DeepEqual(before, n.State) {
		return errors.New("stale device state")
	}
	_, exists := before[op.Name]
	flags := os.O_WRONLY
	switch {
	case op.Tool == "create" && !exists && op.Text == "":
		flags |= os.O_CREATE | os.O_EXCL
	case op.Tool == "append" && exists && strings.TrimSpace(op.Text) != "" && len(op.Text) <= 1024 && !strings.ContainsAny(op.Text, "\r\n\x00"):
		flags |= os.O_APPEND
	default:
		return errors.New("invalid operation")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	f, err := os.OpenFile(filepath.Join(n.Root, op.Name+".txt"), flags, 0600)
	if err != nil {
		return err
	}
	if op.Tool == "append" {
		_, err = f.WriteString(op.Text + "\n")
	}
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	n.State, err = n.read()
	return err
}

func (n *Notes) Run(ctx context.Context, l p.Link) error {
	start := clock.Now()
	raw, _ := json.Marshal(n.State)
	req := p.Event{Kind: p.Observe, Epoch: 1, Seq: 1, Version: 1, Text: string(raw)}
	if err := l.Send(req); err != nil {
		return err
	}
	final := false
	for {
		e, err := l.Receive()
		if err != nil {
			return err
		}
		if e.Seq != req.Seq || e.Epoch != req.Epoch || e.Version != req.Version || e.PTS != req.PTS {
			return errors.New("stale action")
		}
		fmt.Printf("%8.1f ms  %-12s %s\n", float64(clock.Now()-start)/1e6, e.Kind, e.Text)
		if e.Kind == p.Done || e.Kind == p.Fault {
			ack := req
			ack.Kind = p.Ack
			ack.Text = ""
			if err = l.Send(ack); err != nil {
				return err
			}
		}
		switch e.Kind {
		case p.Fault:
			return errors.New(e.Text)
		case p.Preview:
			if final {
				return errors.New("late partial")
			}
		case p.Transcript:
			final = true
		case p.Step:
			if !final {
				return errors.New("unconfirmed transcript")
			}
			var op p.Operation
			if err = json.Unmarshal([]byte(e.Text), &op); err != nil {
				return err
			}
			if err = n.Apply(ctx, op); err != nil {
				return err
			}
			e.Kind = p.Receipt
			e.Version++
			b, _ := json.Marshal(n.State)
			e.Text = string(b)
			fmt.Printf("%8.1f ms  readback     %s\n", float64(clock.Now()-start)/1e6, b)
			if err = l.Send(e); err != nil {
				return err
			}
			req.Seq++
			req.Version++
		case p.Done:
			if req.Seq == 1 {
				return errors.New("no action")
			}
			return nil
		default:
			return errors.New("unexpected event")
		}
	}
}

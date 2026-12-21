package app

import (
	"context"
	"encoding/base64"
	"image"
	"image/draw"
	"net"
	"os"
	"testing"
	"time"

	p "skydrift/protocol"
	"skydrift/transport"
)

func TestStar(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 900, 540))
	draw.Draw(img, img.Bounds(), image.White, image.Point{}, draw.Src)
	path, err := star(img)
	if err != nil || len(path) != 11 || path[0] != path[10] || drawn(img, path) {
		t.Fatal(path, err)
	}
	for i, b := range path[1:] {
		for k := 0; k <= 200; k++ {
			q := path[i].Mul(200 - k).Add(b.Mul(k)).Div(200)
			img.Set(q.X, q.Y, image.Black)
		}
	}
	if !drawn(img, path) {
		t.Fatal("missed star")
	}
	if _, err = star(img); err == nil {
		t.Fatal("occupied canvas")
	}
}

type focusWindow struct {
	img        *image.RGBA
	background bool
}

func (w *focusWindow) check() error {
	if w.background {
		w.background = false
		return errBackground
	}
	return nil
}
func (w *focusWindow) capture() (*image.RGBA, error)               { return w.img, nil }
func (w *focusWindow) stroke(context.Context, []image.Point) error { panic("unexpected stroke") }

func TestPaintResume(t *testing.T) {
	for _, changed := range []bool{false, true} {
		img := image.NewRGBA(image.Rect(0, 0, 100, 100))
		raw, _ := cropPNG(img, img.Bounds())
		if changed {
			img.Set(1, 1, image.White)
		}
		w := &focusWindow{img, true}
		a, b := net.Pipe()
		client, remote := transport.Wrap(a), transport.Wrap(b)
		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		stop := context.AfterFunc(ctx, func() { client.Close() })
		result := make(chan error, 1)
		go func() {
			req := p.Event{Kind: p.Observe, Seq: 2, Epoch: 1, Version: 2, Text: base64.StdEncoding.EncodeToString(raw)}
			result <- awaitPaint(ctx, client, w, &req, img.Bounds(), "STAR", time.Now())
		}()
		old, err := remote.Receive()
		if err != nil {
			t.Fatal(err)
		}
		freeze, err := remote.Receive()
		if err != nil || freeze.Kind != p.Freeze || freeze.Epoch != 2 {
			t.Fatal(freeze, err)
		}
		old.Kind, old.Text = p.Step, "STAR"
		if err = remote.Send(old); err != nil {
			t.Fatal(err)
		}
		if !changed {
			fresh, err := remote.Receive()
			if err != nil || fresh.Epoch != 2 || fresh.Version != 3 || fresh.Seq != 2 || fresh.Text == "" {
				t.Fatal(fresh, err)
			}
			fresh.Kind, fresh.Text = p.Step, "STAR"
			if err = remote.Send(fresh); err != nil {
				t.Fatal(err)
			}
		}
		if err = <-result; (err != nil) != changed || ctx.Err() != nil {
			t.Fatal(err)
		}
		stop()
		client.Close()
		remote.Close()
		cancel()
	}
}

type paintScript struct{ p.Event }

func (l *paintScript) Send(e p.Event) error { l.Event = e; return nil }
func (l *paintScript) Receive() (p.Event, error) {
	e := l.Event
	e.Kind, e.Text = p.Step, []string{"OPEN", "STAR", "DONE"}[l.Seq-1]
	return e, nil
}
func (*paintScript) Close() error { return nil }

// Explicit device-only smoke test. Never drive a desktop in ordinary go test.
func TestPaintDevice(t *testing.T) {
	dir := os.Getenv("SKYDRIFT_PAINT_TEST_DIR")
	if dir == "" {
		t.Skip("requires an interactive Windows desktop")
	}
	if err := Paint(context.Background(), &paintScript{}, dir, ""); err != nil {
		t.Fatal(err)
	}
}

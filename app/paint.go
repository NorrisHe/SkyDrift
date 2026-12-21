package app

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	"image/draw"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"time"

	p "skydrift/protocol"
)

type paintWindow interface {
	check() error
	capture() (*image.RGBA, error)
	stroke(context.Context, []image.Point) error
}

var openPaint func(context.Context, string) (paintWindow, error)
var reserveDesktop func() (func(), error)
var errBackground = errors.New("Paint in background")

type replayWindow struct{ dir, file string }

func (*replayWindow) check() error { return nil }

func (w *replayWindow) capture() (*image.RGBA, error) {
	f, err := os.Open(filepath.Join(w.dir, w.file))
	if err != nil {
		return nil, err
	}
	defer f.Close()
	cfg, err := png.DecodeConfig(f)
	if err != nil || cfg.Width > 8192 || cfg.Height > 4320 {
		return nil, errors.New("invalid Paint fixture")
	}
	if _, err = f.Seek(0, 0); err != nil {
		return nil, err
	}
	src, err := png.Decode(f)
	if err != nil {
		return nil, err
	}
	img := image.NewRGBA(src.Bounds())
	draw.Draw(img, img.Bounds(), src, image.Point{}, draw.Src)
	return img, nil
}
func (w *replayWindow) stroke(context.Context, []image.Point) error { w.file = "after.png"; return nil }

func Paint(ctx context.Context, l p.Link, parent, replay string) error {
	open := openPaint
	if replay != "" {
		fmt.Println("Replay only:", replay)
		open = func(context.Context, string) (paintWindow, error) { return &replayWindow{replay, "before.png"}, nil }
	}
	if open == nil {
		return errors.New("Paint requires Windows")
	}
	if replay == "" {
		release, err := reserveDesktop()
		if err != nil {
			return err
		}
		defer release()
	}
	dir, err := os.MkdirTemp(parent, "paint-")
	if err != nil {
		return err
	}
	fmt.Println("Paint evidence:", dir)
	return runPaint(ctx, l, dir, open)
}

func runPaint(ctx context.Context, l p.Link, dir string, open func(context.Context, string) (paintWindow, error)) (failure error) {
	var win paintWindow
	var path []image.Point
	var canvas image.Rectangle
	start := time.Now()
	req := p.Event{Kind: p.Observe, Epoch: 1, Version: 1, Seq: 1}
	var saving chan error
	defer func() {
		if failure != nil {
			l.Send(p.Event{Kind: p.Flush, Epoch: req.Epoch + 1})
		}
		if saving != nil {
			<-saving
		}
	}()
	for i, want := range []string{"OPEN", "STAR", "DONE"} {
		if err := awaitPaint(ctx, l, win, &req, canvas, want, start); err != nil {
			return err
		}
		fmt.Println("Omni:", want, time.Since(start))
		if saving != nil {
			err := <-saving
			saving = nil
			if err != nil {
				return err
			}
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		switch want {
		case "OPEN":
			var err error
			win, err = open(ctx, dir)
			if err != nil {
				return err
			}
		case "STAR":
			if err := win.stroke(ctx, path); err != nil {
				return err
			}
		case "DONE":
			req.Kind, req.Text = p.Ack, ""
			return l.Send(req)
		}
		img, err := win.capture()
		if err != nil {
			return err
		}
		req.Seq++
		req.Version++
		req.PTS = time.Since(start).Microseconds()
		if i == 0 {
			path, err = star(img)
			if err != nil {
				return err
			}
			center := image.Pt(img.Bounds().Dx()/2, (path[0].Y+path[4].Y)/2)
			margin := (path[4].Y - path[0].Y) * 2 / 3
			canvas = image.Rectangle{Min: center, Max: center}.Inset(-margin).Intersect(img.Bounds())
		} else if !drawn(img, path) {
			return errors.New("stroke missing in Paint readback")
		}
		// One immutable evidence write overlaps inference. Join before the next action.
		saving = make(chan error, 1)
		go func(done chan<- error) {
			var b bytes.Buffer
			err := png.Encode(&b, img)
			if err == nil {
				err = os.WriteFile(filepath.Join(dir, []string{"before.png", "after.png"}[i]), b.Bytes(), 0600)
			}
			done <- err
		}(saving)
		data, err := cropPNG(img, canvas)
		if err != nil {
			return err
		}
		if i == 1 {
			if err = os.WriteFile(filepath.Join(dir, "star.png"), data, 0600); err != nil {
				return err
			}
		}
		req.Text = base64.StdEncoding.EncodeToString(data)
	}
	return errors.New("missing confirmation")
}

func cropPNG(img *image.RGBA, canvas image.Rectangle) ([]byte, error) {
	var b bytes.Buffer
	err := png.Encode(&b, img.SubImage(canvas))
	return b.Bytes(), err
}

// Local focus and pixels are authoritative, even if the gateway already sent a step.
func awaitPaint(ctx context.Context, l p.Link, win paintWindow, req *p.Event, canvas image.Rectangle, want string, start time.Time) error {
	if err := l.Send(*req); err != nil {
		return err
	}
	type reply struct {
		e   p.Event
		err error
	}
	answers := make(chan reply, 1)
	read := func() { e, err := l.Receive(); answers <- reply{e, err} }
	go read()
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	frozen := false
	limit := 20 * time.Second
	if win == nil {
		limit += 30 * time.Second
	} // The first decision includes paced audio.
	deadline := time.NewTimer(limit)
	defer deadline.Stop()
	for {
		var e p.Event
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-deadline.C:
			return errors.New("Paint observation expired")
		case <-tick.C:
		case r := <-answers:
			if r.err != nil {
				return r.err
			}
			e = r.e
			if e.Epoch < req.Epoch || (e.Epoch == req.Epoch && e.Version < req.Version) {
				go read()
				continue
			}
			if !p.SameObservation(e, *req) {
				return errors.New("stale Paint action")
			}
			if e.Kind == p.Fault {
				e.Kind, e.Text = p.Ack, ""
				l.Send(e)
				return errors.New(r.e.Text)
			}
			if e.Kind != p.Step || e.Text != want {
				return fmt.Errorf("unexpected Paint response %q", e.Text)
			}
		}
		if win == nil {
			if e.Kind == p.Step {
				return nil
			}
			continue
		}
		err := win.check()
		if errors.Is(err, errBackground) {
			if !frozen {
				frozen = true
				req.Epoch++
				freeze := *req
				freeze.Kind, freeze.Text = p.Freeze, ""
				if err = l.Send(freeze); err != nil {
					return err
				}
				fmt.Println("Paint frozen", req.Epoch)
			}
			if e.Kind == p.Step {
				go read()
			}
			continue
		}
		if err != nil {
			return err
		}
		if !frozen && e.Kind != p.Step {
			continue
		}
		img, err := win.capture()
		if err != nil {
			return err
		}
		data, err := cropPNG(img, canvas)
		if err != nil {
			return err
		}
		current := base64.StdEncoding.EncodeToString(data)
		if current != req.Text {
			return errors.New("local canvas changed")
		}
		if !frozen {
			return nil
		}
		frozen = false
		req.Version++
		req.PTS = time.Since(start).Microseconds()
		req.Text = current
		fmt.Println("Paint resumed", req.Epoch)
		if err = l.Send(*req); err != nil {
			return err
		}
	}
}

// Find a white drawing area around the window center, below the ribbon.
func star(img *image.RGBA) ([]image.Point, error) {
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	x, y := w/2, h*62/100
	white := func(x, y int) bool {
		c := img.RGBAAt(x, y)
		return c.R >= 250 && c.G >= 250 && c.B >= 250
	}
	top, bottom := y, y
	for top > h/5 && white(x, top-1) {
		top--
	}
	for bottom < h-1 && white(x, bottom+1) {
		bottom++
	}
	y = (top + bottom) / 2
	r := min((bottom-top)*2/5, w/4)
	if r < 60 {
		return nil, errors.New("no blank canvas")
	}
	for j := y - r; j <= y+r; j++ {
		for i := x - r; i <= x+r; i++ {
			if !white(i, j) {
				return nil, errors.New("drawing area occupied")
			}
		}
	}
	path := make([]image.Point, 11)
	for i := range path {
		a := float64(i) * math.Pi / 5
		radius := float64(r)
		if i%2 != 0 {
			radius *= 0.382
		}
		path[i] = image.Pt(x+int(math.Round(radius*math.Sin(a))), y-int(math.Round(radius*math.Cos(a))))
	}
	return path, nil
}

func drawn(img *image.RGBA, path []image.Point) bool {
	for i, b := range path[1:] {
		a := path[i]
		for k := 1; k <= 3; k++ {
			q := a.Mul(4 - k).Add(b.Mul(k)).Div(4)
			hit := false
			for y := q.Y - 5; y <= q.Y+5; y++ {
				for x := q.X - 5; x <= q.X+5; x++ {
					c := img.RGBAAt(x, y)
					if c.A != 0 && min(c.R, c.G, c.B) < 160 {
						hit = true
					}
				}
			}
			if !hit {
				return false
			}
		}
	}
	return true
}

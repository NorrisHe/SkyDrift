package desktop

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"image"
	"runtime"
	"sync/atomic"
	"time"

	w "github.com/zzl/go-win32api/v2/win32"
)

type videoSource struct {
	id     string
	start  time.Time
	screen image.Rectangle
	size   image.Point
	last   atomic.Int64
	ready  chan struct{}
	fail   chan error
}

func (v *videoSource) now() int64 { return time.Since(v.start).Nanoseconds() }
func (v *videoSource) check() error {
	if v.now()-v.last.Load() > int64(time.Second) || v.screen != bounds() {
		return errors.New("video stalled or display changed")
	}
	return nil
}

func startVideo(ctx context.Context, n Network) (*videoSource, error) {
	var id [16]byte
	rand.Read(id[:])
	v := &videoSource{id: hex.EncodeToString(id[:]), start: time.Now(), ready: make(chan struct{}), fail: make(chan error, 1)}
	go func() {
		err := v.stream(ctx, n)
		v.last.Store(-int64(time.Second))
		v.fail <- err
	}()
	select {
	case <-v.ready:
		return v, nil
	case err := <-v.fail:
		return nil, err
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-time.After(15 * time.Second):
		return nil, errors.New("video startup timeout")
	}
}

func (v *videoSource) stream(ctx context.Context, n Network) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if w.CoInitializeEx(nil, 0) < 0 {
		return errors.New("video COM unavailable")
	}
	defer w.CoUninitialize()
	old := w.SetThreadDpiAwarenessContext(w.DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
	defer w.SetThreadDpiAwarenessContext(old)
	if w.GetSystemMetrics(80) != 1 {
		return errors.New("video requires one display")
	}
	v.screen = bounds()
	c, err := n.Connect(ctx)
	if err != nil {
		return err
	}
	defer c.Close()
	stop := context.AfterFunc(ctx, func() { c.Close() })
	defer stop()
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	var enc *encoder
	defer func() {
		if enc != nil {
			enc.close()
		}
	}()
	var stamps [20]int64
	total := 0
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-tick.C:
		}
		timestamp := v.now()
		img, err := grab(v.screen, true)
		if err != nil {
			return err
		}
		if enc == nil {
			if total == 0 {
				v.size = img.Rect.Size()
			}
			enc, err = newEncoder(v.size)
			if err != nil {
				return err
			}
		}
		stamps[enc.index] = timestamp
		unit, idx, err := enc.encode(img)
		if err != nil {
			return err
		}
		// Bound the independently decodable prefix retained at the gateway.
		if enc.index == len(stamps) {
			enc.close()
			enc = nil
		}
		if unit == nil {
			continue
		}
		if idx < 0 || idx >= len(stamps) {
			return errors.New("invalid H.264 timestamp")
		}
		stamp := stamps[idx]
		if err = c.Send(Turn{Stream: v.id, Stamp: stamp, Key: idx == 0, Frame: unit}); err != nil {
			return err
		}
		var ack int64
		if err = c.Receive(&ack); err != nil {
			return err
		}
		if ack != stamp || v.now()-stamp > int64(700*time.Millisecond) {
			return errors.New("stale video acknowledgment")
		}
		v.last.Store(stamp)
		total++
		if total == 2 {
			close(v.ready)
		}
	}
}

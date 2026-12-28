package desktop

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"image"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	w "github.com/zzl/go-win32api/v2/win32"
)

type videoSource struct {
	id             string
	start          time.Time
	screen         image.Rectangle
	size           image.Point
	last           atomic.Int64
	directUntil    atomic.Int64
	burst          chan struct{}
	ready          chan struct{}
	fail           chan error
	mu             sync.Mutex
	latestImg      *image.RGBA
	latestStamp    int64
	speechStartImg *image.RGBA
	speechStartAt  int64
}

func (v *videoSource) pinSpeechStart() {
	v.mu.Lock()
	v.speechStartImg = v.latestImg
	v.speechStartAt = v.latestStamp
	v.mu.Unlock()
}

func (v *videoSource) clearSpeechPin() {
	v.mu.Lock()
	v.speechStartImg = nil
	v.speechStartAt = 0
	v.mu.Unlock()
}

// reusableSpeechStartStamp checks every spatial block between the screenshot
// pinned at speech_started and the latest screen using multi-block SSIM (>= 0.99).
// When every block is >= 0.99 similar, Step 1 can directly reuse the pre-encoded
// ViT / Vision-KV prefix captured at speech start.
func (v *videoSource) reusableSpeechStartStamp() (int64, bool) {
	v.mu.Lock()
	startImg, startStamp := v.speechStartImg, v.speechStartAt
	curImg := v.latestImg
	v.mu.Unlock()
	if startImg == nil || curImg == nil || startStamp <= 0 {
		return 0, false
	}
	if startImg == curImg || BlocksSimilar(startImg, curImg, DefaultSSIMGridX, DefaultSSIMGridY, DefaultBlockSSIMThreshold) {
		return startStamp, true
	}
	return 0, false
}

func (v *videoSource) now() int64 { return time.Since(v.start).Nanoseconds() }

func (v *videoSource) acknowledge(stamp, ack int64) error {
	if ack != stamp {
		return errors.New("mismatched video acknowledgment")
	}
	// A late frame invalidates desktop input, but the ordered stream can recover.
	if v.now()-stamp > int64(700*time.Millisecond) {
		stamp = -int64(time.Second)
	}
	v.last.Store(stamp)
	return nil
}

func (v *videoSource) check() error {
	if v.now()-v.last.Load() > int64(time.Second) || v.screen != bounds() {
		return errors.New("video stalled or display changed")
	}
	return nil
}

func startVideo(ctx context.Context, n Network) (*videoSource, error) {
	var id [16]byte
	rand.Read(id[:])
	v := &videoSource{burst: make(chan struct{}, 1), id: hex.EncodeToString(id[:]), start: time.Now(), ready: make(chan struct{}), fail: make(chan error, 1)}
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
	fast := false
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-v.burst:
			fast = true
			tick.Reset(25 * time.Millisecond)
		case <-tick.C:
		}
		timestamp := v.now()
		if fast && timestamp > v.directUntil.Load() {
			fast = false
			tick.Reset(100 * time.Millisecond)
		}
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
		v.mu.Lock()
		pin := v.speechStartAt
		v.mu.Unlock()
		if err = c.Send(Turn{Direct: pin == 0 && stamp < v.directUntil.Load(), Pin: pin, Stream: v.id, Stamp: stamp, Key: idx == 0, Frame: unit}); err != nil {
			return err
		}
		var ack int64
		if err = c.Receive(&ack); err != nil {
			return err
		}
		if err = v.acknowledge(stamp, ack); err != nil {
			return err
		}
		if v.last.Load() != stamp {
			if total < 2 {
				total = 0
			}
			continue
		}
		v.mu.Lock()
		v.latestImg = img
		v.latestStamp = stamp
		v.mu.Unlock()
		total++
		if total == 2 {
			close(v.ready)
		}
	}
}

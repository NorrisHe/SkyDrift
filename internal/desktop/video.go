package desktop

import (
	"context"
	"errors"
	"sync"
	"time"

	"skydrift/transport/media"
)

type videoWindow struct {
	mu            sync.Mutex
	units         [][]byte
	first, second int64
	received      time.Time
	bytes         int
}

var streams sync.Map

func (v *videoWindow) push(t Turn) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if t.Stamp <= v.second || len(t.Frame) == 0 || len(t.Frame) > 4_000_000 {
		return errors.New("invalid video packet")
	}
	if t.Key {
		v.units = nil
		v.bytes = 0
		v.first = 0
	}
	if len(v.units) == 0 && !t.Key || len(v.units) >= 32 || v.bytes+len(t.Frame) > 8_000_000 {
		return errors.New("invalid video group")
	}
	v.units = append(v.units, t.Frame)
	v.bytes += len(t.Frame)
	v.first, v.second = v.second, t.Stamp
	v.received = time.Now()
	return nil
}

func (v *videoWindow) recent(after int64) ([][]byte, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if len(v.units) < 2 || v.first <= after || time.Since(v.received) > 700*time.Millisecond {
		return nil, errors.New("waiting for fresh frames")
	}
	return append([][]byte(nil), v.units...), nil
}

func receiveStream(ch *media.Channel, t Turn) {
	id := t.Stream
	if len(id) != 32 {
		return
	}
	v := new(videoWindow)
	if _, taken := streams.LoadOrStore(id, v); taken {
		return
	}
	defer streams.Delete(id)
	for {
		if t.Stream != id || v.push(t) != nil || ch.Send(t.Stamp) != nil {
			return
		}
		t = Turn{}
		if ch.Receive(&t) != nil {
			return
		}
	}
}

func attachVideo(ctx context.Context, t *Turn) error {
	entry, ok := streams.Load(t.Stream)
	if !ok {
		return errors.New("video disconnected")
	}
	deadline := time.Now().Add(2 * time.Second)
	for {
		frames, err := entry.(*videoWindow).recent(t.After)
		if err == nil {
			t.Units = frames
			return nil
		}
		if time.Now().After(deadline) {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(20 * time.Millisecond):
		}
	}
}

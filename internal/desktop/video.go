package desktop

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"
	"time"

	"skydrift/internal/rtc"
)

type videoWindow struct {
	audio         []byte
	audioRef      string
	pinned        [][]byte
	pinStamp      int64
	mu            sync.Mutex
	units         [][]byte
	first, second int64
	received      time.Time
	bytes         int
	notify        chan struct{}
}

type preencodeJob struct {
	Stream  string   `json:"stream_id"`
	Stamp   int64    `json:"stamp"`
	Units   [][]byte `json:"units"`
	VitOnly bool     `json:"vit_only,omitempty"`
}

var streams sync.Map

func newVideoWindow() *videoWindow {
	return &videoWindow{notify: make(chan struct{})}
}

func (v *videoWindow) push(t Turn) ([][]byte, int64, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if t.Stamp <= v.second || len(t.Frame) == 0 || len(t.Frame) > 4_000_000 {
		return nil, 0, errors.New("invalid video packet")
	}
	// The first packet after speech starts identifies the previous ACKed frame.
	if t.Pin > 0 && t.Pin == v.second && len(v.units) >= 2 {
		v.pinned = append([][]byte(nil), v.units...)
		v.pinStamp = t.Pin
	}
	if t.Key {
		v.units = nil
		v.bytes = 0
		v.first = 0
	}
	if len(v.units) == 0 && !t.Key || len(v.units) >= 32 || v.bytes+len(t.Frame) > 8_000_000 {
		return nil, 0, errors.New("invalid video group")
	}
	v.units = append(v.units, t.Frame)
	v.bytes += len(t.Frame)
	v.first, v.second = v.second, t.Stamp
	v.received = time.Now()
	// Broadcast wakeup to any turn waiting for a fresh frame pair.
	close(v.notify)
	v.notify = make(chan struct{})
	if len(v.units) < 2 {
		return nil, v.second, nil
	}
	return append([][]byte(nil), v.units...), v.second, nil
}

func (v *videoWindow) recentWait(after int64) ([][]byte, int64, <-chan struct{}, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if len(v.units) < 2 || v.first <= after || time.Since(v.received) > 700*time.Millisecond {
		return nil, 0, v.notify, errors.New("waiting for fresh frames")
	}
	return append([][]byte(nil), v.units...), v.second, nil, nil
}

func runPreencoder(ctx context.Context, url string, jobs <-chan preencodeJob) {
	endpoint := url + "/preencode"
	for {
		select {
		case <-ctx.Done():
			return
		case job, ok := <-jobs:
			if !ok {
				return
			}
			data, err := json.Marshal(job)
			if err != nil {
				continue
			}
			call, cancel := context.WithTimeout(ctx, 2*time.Second)
			req, err := http.NewRequestWithContext(call, http.MethodPost, endpoint, bytes.NewReader(data))
			if err == nil {
				req.Header.Set("Content-Type", "application/json")
				if res, doErr := workerClient.Do(req); doErr == nil {
					_, _ = io.Copy(io.Discard, io.LimitReader(res.Body, 1024))
					res.Body.Close()
				}
			}
			cancel()
		}
	}
}

func submitPreencode(jobs chan preencodeJob, job preencodeJob) {
	// Keep only the newest frame pair; drop superseded ones without blocking ACK.
	select {
	case jobs <- job:
	default:
		select {
		case <-jobs:
		default:
		}
		select {
		case jobs <- job:
		default:
		}
	}
}

func receiveStream(ctx context.Context, ch *rtc.Channel, t Turn, url string, touch func()) {
	id := t.Stream
	if len(id) != 32 {
		return
	}
	v := newVideoWindow()
	if _, taken := streams.LoadOrStore(id, v); taken {
		return
	}
	defer streams.Delete(id)

	var jobs chan preencodeJob
	preCtx, stopPre := context.WithCancel(ctx)
	defer stopPre()
	if url != "" {
		jobs = make(chan preencodeJob, 1)
		go runPreencoder(preCtx, url, jobs)
	}
	var previousPin int64
	for {
		if t.Stream != id {
			return
		}
		units, stamp, err := v.push(t)
		if err != nil || ch.Send(t.Stamp) != nil {
			return
		}
		if jobs != nil && t.Pin > 0 && t.Pin != previousPin && v.pinStamp == t.Pin {
			submitPreencode(jobs, preencodeJob{Stream: id, Stamp: t.Pin, Units: v.pinned})
		} else if jobs != nil && (t.Pin == 0 || t.Pin != v.pinStamp) && len(units) >= 2 {
			// During active task settle (t.Direct == true), trigger ViT-only pre-warming so
			// basalt-vision runs in parallel with client settle + UIA without touching basalt-moe.
			submitPreencode(jobs, preencodeJob{Stream: id, Stamp: stamp, Units: units, VitOnly: t.Direct})
		}
		previousPin = t.Pin
		if touch != nil {
			touch()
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
	w := entry.(*videoWindow)
	if t.StepID == "" && len(t.PCM) > 0 {
		key := fmt.Sprintf("%x", sha256.Sum256(t.PCM))
		w.mu.Lock()
		w.audioRef, w.audio = key, t.PCM
		w.mu.Unlock()
	}
	timer := time.NewTimer(2 * time.Second)
	defer timer.Stop()
	for {
		frames, stamp, wait, err := w.recentWait(t.After)
		if err == nil {
			// Only use the pinned GOP after checking the live stream is fresh.
			w.mu.Lock()
			if t.Pin > 0 && t.Pin == w.pinStamp {
				frames, stamp = w.pinned, w.pinStamp
			}
			w.mu.Unlock()
			t.Units = frames
			t.Stamp = stamp
			return nil
		}
		select {
		case <-wait:
		case <-ctx.Done():
			return ctx.Err()
		case <-timer.C:
			return err
		}
	}
}

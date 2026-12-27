// Package desktop connects the Windows agent to a loopback inference worker.
package desktop

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"sync"
	"sync/atomic"
	"time"

	"github.com/xtaci/kcp-go/v5"

	"skydrift/internal/rtc"
)

type Network struct {
	Local, Peer string
	Port        int
}

func (n Network) address(host string) string { return net.JoinHostPort(host, fmt.Sprint(n.Port)) }
func (n Network) check() error {
	for _, host := range []string{n.Local, n.Peer} {
		a, e := netip.ParseAddr(host)
		if e != nil || !a.Is4() || (!a.IsLoopback() && !netip.MustParsePrefix("100.64.0.0/10").Contains(a)) {
			return errors.New("use loopback or trusted Tailscale IPv4 addresses")
		}
	}
	if n.Port < 1 || n.Port > 65535 {
		return errors.New("invalid port")
	}
	return nil
}

type Turn struct {
	AudioRef      string   `json:"audio_ref,omitempty"`
	Ahead         bool     `json:"ahead,omitempty"`
	Direct        bool     `json:"direct,omitempty"`
	StepID        string   `json:"step_id,omitempty"`
	Adaptive      bool     `json:"adaptive,omitempty"`
	Preview       string   `json:"preview,omitempty"`
	PreviewStream string   `json:"preview_stream,omitempty"`
	Pin           int64    `json:"pin_ns,omitempty"`
	Speech        string   `json:"speech_id,omitempty"`
	Partial       bool     `json:"partial,omitempty"`
	Offset        int      `json:"offset,omitempty"`
	Goal          string   `json:"goal,omitempty"`
	Instruction   string   `json:"instruction,omitempty"`
	PCM           []byte   `json:"pcm,omitempty"`
	Frame         []byte   `json:"frame,omitempty"`
	Stream        string   `json:"stream_id,omitempty"`
	Stamp         int64    `json:"stamp,omitempty"`
	After         int64    `json:"after_ns,omitempty"`
	Key           bool     `json:"key,omitempty"`
	Units         [][]byte `json:"units,omitempty"`
	Single        bool     `json:"single_action"`
	Active        bool     `json:"active,omitempty"`
}

type reply struct{ Action, Error string }

func (n Network) Connect(ctx context.Context) (*rtc.Channel, error) {
	if err := n.check(); err != nil {
		return nil, err
	}
	link, err := rtc.Dial(n.address(n.Peer))
	if err != nil {
		return nil, err
	}
	defer link.Close()
	stop := context.AfterFunc(ctx, func() { link.Close() })
	defer stop()
	return rtc.OpenChannel(ctx, net.ParseIP(n.Local), link, true)
}

// controlPool keeps pre-established WebRTC/KCP control channels so /intent and
// turn requests avoid repeated handshakes on the speech-to-action critical path.
type controlPool struct {
	net    Network
	mu     sync.Mutex
	idle   []*rtc.Channel
	closed bool
}

func newControlPool(n Network) *controlPool {
	return &controlPool{net: n}
}

func (p *controlPool) warm(ctx context.Context) {
	p.mu.Lock()
	full := p.closed || len(p.idle) >= 2
	p.mu.Unlock()
	if full {
		return
	}
	c, err := p.net.Connect(ctx)
	if err != nil {
		return
	}
	p.put(c)
}

func (p *controlPool) get(ctx context.Context) (*rtc.Channel, bool, error) {
	p.mu.Lock()
	if n := len(p.idle); n > 0 && !p.closed {
		c := p.idle[n-1]
		p.idle = p.idle[:n-1]
		p.mu.Unlock()
		return c, true, nil
	}
	p.mu.Unlock()
	c, err := p.net.Connect(ctx)
	return c, false, err
}

func (p *controlPool) put(c *rtc.Channel) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || len(p.idle) >= 2 {
		c.Close()
		return
	}
	p.idle = append(p.idle, c)
}

func (p *controlPool) close() {
	p.mu.Lock()
	p.closed = true
	idle := p.idle
	p.idle = nil
	p.mu.Unlock()
	for _, c := range idle {
		c.Close()
	}
}

func (p *controlPool) ask(ctx context.Context, turn Turn) (string, error) {
	c, reused, err := p.get(ctx)
	if err != nil {
		return "", err
	}
	action, err := Ask(ctx, c, turn)
	if err != nil {
		c.Close()
		if !reused || ctx.Err() != nil {
			return "", err
		}
		// Transparent one-shot redial if the pooled channel went stale.
		c, err = p.net.Connect(ctx)
		if err != nil {
			return "", err
		}
		action, err = Ask(ctx, c, turn)
		if err != nil {
			c.Close()
			return "", err
		}
	}
	p.put(c)
	return action, nil
}

func Ask(ctx context.Context, c *rtc.Channel, turn Turn) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	stop := context.AfterFunc(ctx, func() { c.Close() })
	defer stop()
	// Subsequent steps use the same immutable audio as the first video turn.
	// A miss (e.g. another task replaced it) retries with the complete PCM.
	pcm := turn.PCM
	if turn.StepID != "" && turn.Stream != "" && len(pcm) > 0 && len(pcm) <= 960000 && len(pcm)%2 == 0 {
		turn.AudioRef = fmt.Sprintf("%x", sha256.Sum256(pcm))
		turn.PCM = nil
	}
	if err := c.Send(turn); err != nil {
		return "", err
	}
	var r reply
	if err := c.Receive(&r); err != nil {
		return "", err
	}
	if r.Error == "audio cache miss" && turn.AudioRef != "" {
		turn.AudioRef = ""
		turn.PCM = pcm
		if err := c.Send(turn); err != nil {
			return "", err
		}
		r = reply{}
		if err := c.Receive(&r); err != nil {
			return "", err
		}
	}
	if r.Error != "" {
		return "", errors.New(r.Error)
	}
	return r.Action, ctx.Err()
}

// Never forward desktop media to a redirect target.
var workerClient = http.Client{
	Transport: &http.Transport{
		MaxIdleConns:        16,
		MaxIdleConnsPerHost: 8,
		IdleConnTimeout:     90 * time.Second,
	},
	CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
}

var errAudioMiss = errors.New("audio cache miss")

func infer(ctx context.Context, url string, t Turn) (string, error) {
	if t.AudioRef != "" {
		entry, ok := streams.Load(t.Stream)
		if !ok || t.Partial || len(t.PCM) > 0 || t.StepID == "" || len(t.AudioRef) != 64 {
			return "", errAudioMiss
		}
		w := entry.(*videoWindow)
		w.mu.Lock()
		if t.AudioRef == w.audioRef {
			t.PCM = w.audio
		}
		w.mu.Unlock()
		if len(t.PCM) == 0 {
			return "", errAudioMiss
		}
		t.AudioRef = ""
	}
	hasAudio := len(t.PCM) > 0
	hasGoal := t.Goal != ""
	if hasAudio && (len(t.PCM)%2 != 0 || len(t.PCM) > 960000) {
		return "", errors.New("invalid observation")
	}
	if (!hasAudio && !hasGoal) || len(t.Goal) > 4000 || len(t.Instruction) > 48000 || len(t.Frame) > 3000000 || len(t.Units) != 0 {
		return "", errors.New("invalid observation")
	}
	switch {
	case t.Partial:
		if !hasAudio || len(t.Preview) > 48000 || len(t.PreviewStream) > 32 || t.Speech == "" || len(t.Speech) > 64 || t.Offset < 0 || t.Offset%2 != 0 || t.Offset > 960000-len(t.PCM) || t.Stream != "" || len(t.Frame) != 0 || t.Instruction != "" {
			return "", errors.New("invalid audio chunk")
		}
		url += "/audio"
	case t.Stream != "":
		if t.Instruction == "" || t.After <= 0 || len(t.Frame) != 0 {
			return "", errors.New("invalid video request")
		}
		if err := attachVideo(ctx, &t); err != nil {
			return "", err
		}
		url += "/video"
	case len(t.Frame) == 0 && t.Instruction == "":
		if !hasAudio {
			return "", errors.New("invalid observation")
		}
		url += "/intent"
	case len(t.Frame) == 0 || t.Instruction == "":
		return "", errors.New("incomplete observation")

	default:
		url += "/visual"
	}
	t.Single = true
	data, err := json.Marshal(t)
	if err != nil {
		return "", err
	}
	deadline := time.Now().Add(20 * time.Second)
	backoff := 30 * time.Millisecond
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(data))
		if err != nil {
			return "", err
		}
		req.Header.Set("Content-Type", "application/json")
		res, err := workerClient.Do(req)
		if err != nil {
			return "", err
		}
		if res.StatusCode == 429 && time.Now().Before(deadline) {
			res.Body.Close()
			select {
			case <-ctx.Done():
				return "", ctx.Err()
			case <-time.After(backoff):
				if backoff < 100*time.Millisecond {
					backoff += 20 * time.Millisecond
				}
				continue
			}
		}
		defer res.Body.Close()
		if res.StatusCode != 200 {
			return "", fmt.Errorf("inference returned %d", res.StatusCode)
		}
		var action string
		err = json.NewDecoder(io.LimitReader(res.Body, 65536)).Decode(&action)
		return action, err
	}
}

type trackedConn struct {
	id         uint64
	lastActive atomic.Int64
	cancel     context.CancelFunc
}

// connTracker bounds concurrent gateway sessions and evicts the
// least-recently-used connection when capacity is reached, so abruptly
// disconnected clients cannot exhaust gateway slots.
type connTracker struct {
	limit   int
	mu      sync.Mutex
	nextID  uint64
	entries map[uint64]*trackedConn
}

func newConnTracker(limit int) *connTracker {
	return &connTracker{limit: limit, entries: make(map[uint64]*trackedConn, limit)}
}

func (t *connTracker) admit(cancel context.CancelFunc) (id uint64, touch func(), release func()) {
	now := time.Now().UnixNano()
	t.mu.Lock()
	var victim *trackedConn
	if len(t.entries) >= t.limit {
		for _, e := range t.entries {
			if victim == nil || e.lastActive.Load() < victim.lastActive.Load() {
				victim = e
			}
		}
		if victim != nil {
			delete(t.entries, victim.id)
		}
	}
	t.nextID++
	entry := &trackedConn{id: t.nextID, cancel: cancel}
	entry.lastActive.Store(now)
	t.entries[entry.id] = entry
	t.mu.Unlock()

	if victim != nil && victim.cancel != nil {
		victim.cancel()
	}

	touch = func() { entry.lastActive.Store(time.Now().UnixNano()) }
	release = func() {
		t.mu.Lock()
		delete(t.entries, entry.id)
		t.mu.Unlock()
	}
	return entry.id, touch, release
}

func serve(ctx context.Context, ip net.IP, link *rtc.Link, url string) {
	serveTracked(ctx, ip, link, url, nil)
}

func serveTracked(ctx context.Context, ip net.IP, link *rtc.Link, url string, touch func()) {
	defer link.Close()
	stop := context.AfterFunc(ctx, func() { link.Close() })
	defer stop()
	e, err := link.Receive()
	if err != nil || e.Kind != rtc.Hello || e.Epoch != 1 {
		return
	}
	ch, err := rtc.OpenChannel(ctx, ip, link, false)
	if err != nil {
		return
	}
	defer ch.Close()
	link.Close()
	shutdown := context.AfterFunc(ctx, func() { ch.Close() })
	defer shutdown()
	for {
		var turn Turn
		if ch.Receive(&turn) != nil {
			return
		}
		if touch != nil {
			touch()
		}
		if turn.Stamp != 0 {
			receiveStream(ctx, ch, turn, url, touch)
			return
		}
		call, cancel := context.WithTimeout(ctx, 90*time.Second)
		action, err := infer(call, url, turn)
		cancel()
		r := reply{Action: action}
		if err != nil {
			r.Error = "model request failed"
			if errors.Is(err, errAudioMiss) {
				r.Error = errAudioMiss.Error()
			}
			if ctx.Err() != nil {
				return
			}
		}
		if ch.Send(r) != nil {
			return
		}
	}
}

func (n Network) Serve(ctx context.Context) error {
	if err := n.check(); err != nil {
		return err
	}
	listener, err := kcp.ListenWithOptions(n.address(n.Local), nil, 0, 0)
	if err != nil {
		return err
	}
	defer listener.Close()
	stop := context.AfterFunc(ctx, func() { listener.Close() })
	defer stop()
	tracker := newConnTracker(8)
	for {
		conn, err := listener.Accept()
		if err != nil {
			return err
		}
		host, _, err := net.SplitHostPort(conn.RemoteAddr().String())
		if err != nil || host != n.Peer {
			conn.Close()
			continue
		}
		connCtx, connCancel := context.WithCancel(ctx)
		_, touch, release := tracker.admit(connCancel)
		go func(c net.Conn) {
			defer connCancel()
			defer release()
			serveTracked(connCtx, net.ParseIP(n.Local), rtc.Wrap(c), "http://127.0.0.1:18934", touch)
		}(conn)
	}
}

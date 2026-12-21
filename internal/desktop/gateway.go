// Package desktop connects the Windows agent to a loopback inference worker.
package desktop

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"time"

	"github.com/xtaci/kcp-go/v5"

	"skydrift/protocol"
	"skydrift/transport"
	"skydrift/transport/media"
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
	Instruction string   `json:"instruction,omitempty"`
	PCM         []byte   `json:"pcm"`
	Frame       []byte   `json:"frame,omitempty"`
	Stream      string   `json:"stream_id,omitempty"`
	Stamp       int64    `json:"stamp,omitempty"`
	After       int64    `json:"after_ns,omitempty"`
	Key         bool     `json:"key,omitempty"`
	Units       [][]byte `json:"units,omitempty"`
	Single      bool     `json:"single_action"`
	Active      bool     `json:"active,omitempty"`
}

type reply struct{ Action, Error string }

func (n Network) Connect(ctx context.Context) (*media.Channel, error) {
	if err := n.check(); err != nil {
		return nil, err
	}
	link, err := transport.Dial("kcp", n.address(n.Peer))
	if err != nil {
		return nil, err
	}
	defer link.Close()
	stop := context.AfterFunc(ctx, func() { link.Close() })
	defer stop()
	return media.OpenChannel(ctx, net.ParseIP(n.Local), link, true)
}

func Ask(ctx context.Context, c *media.Channel, turn Turn) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	stop := context.AfterFunc(ctx, func() { c.Close() })
	defer stop()
	if err := c.Send(turn); err != nil {
		return "", err
	}
	var r reply
	if err := c.Receive(&r); err != nil {
		return "", err
	}
	if r.Error != "" {
		return "", errors.New(r.Error)
	}
	return r.Action, ctx.Err()
}

// Never forward desktop media to a redirect target.
var workerClient = http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}

func infer(ctx context.Context, url string, t Turn) (string, error) {
	if len(t.PCM) == 0 || len(t.PCM)%2 != 0 || len(t.PCM) > 960000 || len(t.Instruction) > 48000 || len(t.Frame) > 3000000 || len(t.Units) != 0 {
		return "", errors.New("invalid observation")
	}
	switch {
	case t.Stream != "":
		if t.Instruction == "" || t.After <= 0 || len(t.Frame) != 0 {
			return "", errors.New("invalid video request")
		}
		if err := attachVideo(ctx, &t); err != nil {
			return "", err
		}
		url += "/video"
	case len(t.Frame) == 0 && t.Instruction == "":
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
			case <-time.After(500 * time.Millisecond):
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

func serve(ctx context.Context, ip net.IP, link *transport.Link, url string) {
	defer link.Close()
	stop := context.AfterFunc(ctx, func() { link.Close() })
	defer stop()
	e, err := link.Receive()
	if err != nil || e.Kind != protocol.Hello || e.Epoch != 1 {
		return
	}
	ch, err := media.OpenChannel(ctx, ip, link, false)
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
		if turn.Stamp != 0 {
			receiveStream(ch, turn)
			return
		}
		call, cancel := context.WithTimeout(ctx, 90*time.Second)
		action, err := infer(call, url, turn)
		cancel()
		r := reply{Action: action}
		if err != nil {
			r.Error = "model request failed"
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
	slots := make(chan struct{}, 8)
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
		select {
		case slots <- struct{}{}:
			go func() {
				defer func() { <-slots }()
				serve(ctx, net.ParseIP(n.Local), transport.Wrap(conn), "http://127.0.0.1:18934")
			}()
		default:
			conn.Close()
		}
	}
}

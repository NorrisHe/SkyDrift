// Package rtc handles KCP signaling and Pion WebRTC data channels.
package rtc

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"time"

	"github.com/xtaci/kcp-go/v5"
)

type Kind string

const Hello Kind = "hello.v1"

type Event struct {
	Kind  Kind
	Epoch uint64
	Text  string
}

const MaxFrame = 256 << 10

var ErrSize = errors.New("invalid frame length")

type Link struct{ net.Conn }

func Wrap(c net.Conn) *Link {
	if u, ok := c.(*kcp.UDPSession); ok {
		u.SetStreamMode(true)
		// 5 ms polling interval with congestion backoff disabled for low-jitter Tailscale/LAN signaling.
		u.SetNoDelay(1, 5, 2, 1)
		u.SetWindowSize(128, 128)
		u.SetACKNoDelay(true)
	}
	return &Link{c}
}

func (l *Link) Send(e Event) error {
	b, err := json.Marshal(e)
	if err != nil {
		return err
	}
	if len(b) > MaxFrame {
		return ErrSize
	}
	frame := binary.BigEndian.AppendUint32(nil, uint32(len(b)))
	frame = append(frame, b...)
	l.SetWriteDeadline(time.Now().Add(5 * time.Second))
	for len(frame) > 0 {
		n, err := l.Write(frame)
		if err != nil {
			return err
		}
		if n == 0 {
			return io.ErrShortWrite
		}
		frame = frame[n:]
	}
	return nil
}

func (l *Link) Receive() (Event, error) {
	var head [4]byte
	var e Event
	l.SetReadDeadline(time.Now().Add(30 * time.Second))
	if _, err := io.ReadFull(l, head[:]); err != nil {
		return e, err
	}
	n := binary.BigEndian.Uint32(head[:])
	if n == 0 || n > MaxFrame {
		return e, ErrSize
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(l, b); err != nil {
		return e, err
	}
	err := json.Unmarshal(b, &e)
	return e, err
}

func Dial(addr string) (*Link, error) {
	c, err := kcp.DialWithOptions(addr, nil, 0, 0)
	if err != nil {
		return nil, err
	}
	l := Wrap(c)
	if err = l.Send(Event{Kind: Hello, Epoch: 1}); err != nil {
		l.Close()
		return nil, err
	}
	return l, nil
}

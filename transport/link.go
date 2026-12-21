// Package transport exchanges length-prefixed events over local connections.
package transport

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"time"

	"github.com/xtaci/kcp-go/v5"

	p "skydrift/protocol"
)

const MaxFrame = 256 << 10

var ErrSize = errors.New("invalid frame length")

type Link struct{ net.Conn }

func Wrap(c net.Conn) *Link {
	if u, ok := c.(*kcp.UDPSession); ok {
		u.SetStreamMode(true)
		u.SetNoDelay(1, 10, 2, 0)
		u.SetACKNoDelay(true)
	}
	return &Link{c}
}

func (l *Link) Send(e p.Event) error {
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

func (l *Link) Receive() (p.Event, error) {
	var head [4]byte
	var e p.Event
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

func Listen(mode, addr string) (net.Listener, error) {
	host, _, err := net.SplitHostPort(addr)
	if err != nil || !net.ParseIP(host).IsLoopback() {
		return nil, errors.New("use loopback IP and port")
	}
	switch mode {
	case "kcp":
		return kcp.ListenWithOptions(addr, nil, 0, 0)
	case "tcp":
		return net.Listen("tcp", addr)
	}
	return nil, errors.New("unknown transport")
}

func Dial(mode, addr string) (*Link, error) {
	var c net.Conn
	var err error
	switch mode {
	case "kcp":
		c, err = kcp.DialWithOptions(addr, nil, 0, 0)
	case "tcp":
		c, err = net.DialTimeout("tcp", addr, 5*time.Second)
	default:
		return nil, errors.New("unknown transport")
	}
	if err != nil {
		return nil, err
	}
	l := Wrap(c)
	if err = l.Send(p.Event{Kind: p.Hello, Epoch: 1}); err != nil {
		l.Close()
		return nil, err
	}
	return l, nil
}

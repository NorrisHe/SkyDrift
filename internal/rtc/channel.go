package rtc

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"sync"
	"time"

	"github.com/pion/ice/v4"
	"github.com/pion/webrtc/v4"
)

// Channel carries ordered desktop turns. Only SDP travels over the signaling link.
type Channel struct {
	pc     *webrtc.PeerConnection
	stream io.ReadWriteCloser
}

func (c *Channel) Close() error { return c.pc.Close() }

func sendLocalSDP(pc *webrtc.PeerConnection, d webrtc.SessionDescription, l *Link, k Kind) error {
	ready := webrtc.GatheringCompletePromise(pc)
	if err := pc.SetLocalDescription(d); err != nil {
		return err
	}
	select {
	case <-ready:
	case <-time.After(5 * time.Second):
		return errors.New("ICE gathering timeout")
	}
	return l.Send(Event{Kind: k, Text: pc.LocalDescription().SDP})
}

func OpenChannel(ctx context.Context, ip net.IP, link *Link, client bool) (*Channel, error) {
	var s webrtc.SettingEngine
	s.SetICEMulticastDNSMode(ice.MulticastDNSModeDisabled)
	s.SetNetworkTypes([]webrtc.NetworkType{webrtc.NetworkTypeUDP4})
	s.SetIncludeLoopbackCandidate(true)
	s.SetIPFilter(ip.Equal)
	s.SetSCTPMaxReceiveBufferSize(4 << 20)
	s.DetachDataChannels()
	pc, err := webrtc.NewAPI(webrtc.WithSettingEngine(s)).NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		return nil, err
	}
	success := false
	defer func() {
		if !success {
			pc.Close()
		}
	}()
	ready := make(chan io.ReadWriteCloser, 1)
	failed := make(chan error, 1)
	attach := func(d *webrtc.DataChannel) {
		if d.Label() != "desktop.v1" {
			d.Close()
			return
		}
		d.OnOpen(func() {
			rw, err := d.Detach()
			if err != nil {
				select {
				case failed <- err:
				default:
				}
				return
			}
			select {
			case ready <- rw:
			default:
				rw.Close()
			}
		})
	}
	if client {
		d, err := pc.CreateDataChannel("desktop.v1", nil)
		if err != nil {
			return nil, err
		}
		attach(d)
	} else {
		pc.OnDataChannel(attach)
	}
	remote := func(kind webrtc.SDPType) error {
		e, err := link.Receive()
		if err != nil {
			return err
		}
		if e.Kind != Kind("desktop."+kind.String()) {
			return errors.New("invalid desktop signaling")
		}
		return pc.SetRemoteDescription(webrtc.SessionDescription{Type: kind, SDP: e.Text})
	}
	if !client {
		if err = remote(webrtc.SDPTypeOffer); err != nil {
			return nil, err
		}
	}
	var desc webrtc.SessionDescription
	if client {
		desc, err = pc.CreateOffer(nil)
	} else {
		desc, err = pc.CreateAnswer(nil)
	}
	if err != nil {
		return nil, err
	}
	if err = sendLocalSDP(pc, desc, link, Kind("desktop."+desc.Type.String())); err != nil {
		return nil, err
	}
	if client {
		if err = remote(webrtc.SDPTypeAnswer); err != nil {
			return nil, err
		}
	}
	select {
	case rw := <-ready:
		success = true
		return &Channel{pc, rw}, nil
	case err := <-failed:
		return nil, err
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-time.After(12 * time.Second):
		return nil, errors.New("WebRTC channel timeout")
	}
}

const maxTurn = 10 << 20
const chunk = 64 << 10

var chunkPool = sync.Pool{
	New: func() any { return new([chunk]byte) },
}

func (c *Channel) Send(v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if len(data) > maxTurn {
		return errors.New("turn too large")
	}
	buf := chunkPool.Get().(*[chunk]byte)
	defer chunkPool.Put(buf)
	binary.BigEndian.PutUint32(buf[:4], uint32(len(data)))
	first := min(len(data), chunk-4)
	copy(buf[4:4+first], data[:first])
	sent, err := c.stream.Write(buf[:4+first])
	if err != nil {
		return err
	}
	if sent != 4+first {
		return io.ErrShortWrite
	}
	rem := data[first:]
	for len(rem) > 0 {
		n := min(len(rem), chunk)
		sent, err := c.stream.Write(rem[:n])
		if err != nil {
			return err
		}
		if sent != n {
			return io.ErrShortWrite
		}
		rem = rem[n:]
	}
	return nil
}
func (c *Channel) Receive(v any) error {
	part := chunkPool.Get().(*[chunk]byte)
	defer chunkPool.Put(part)
	n, err := c.stream.Read(part[:])
	if err != nil {
		return err
	}
	if n < 4 {
		return io.ErrUnexpectedEOF
	}
	size := int(binary.BigEndian.Uint32(part[:4]))
	if size <= 0 || size > maxTurn || n-4 > size {
		return errors.New("invalid turn size")
	}
	if n-4 == size {
		return json.Unmarshal(part[4:n], v)
	}
	b := make([]byte, size)
	off := copy(b, part[4:n])
	for off < size {
		n, err = c.stream.Read(part[:])
		if err != nil {
			return err
		}
		if n == 0 || off+n > size {
			return io.ErrUnexpectedEOF
		}
		off += copy(b[off:], part[:n])
	}
	return json.Unmarshal(b, v)
}

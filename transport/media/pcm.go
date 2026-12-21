package media

import (
	"context"
	"errors"
	"fmt"
	"net"
	"time"

	"github.com/pion/ice/v4"
	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"

	p "skydrift/protocol"
)

const FrameBytes = 640 // 20 ms, 16 kHz, mono
const MaxFrames = 1500
const offer p.Kind = "pcm.offer"
const answer p.Kind = "pcm.answer"

type Peer struct {
	*webrtc.PeerConnection
	track *webrtc.TrackLocalStaticRTP
	ready chan struct{}
	PCM   chan []byte
}

func NewPeer(ip net.IP, send bool) (*Peer, error) {
	var settings webrtc.SettingEngine
	settings.SetICEMulticastDNSMode(ice.MulticastDNSModeDisabled)
	settings.SetNetworkTypes([]webrtc.NetworkType{webrtc.NetworkTypeUDP4})
	settings.SetIncludeLoopbackCandidate(true)
	settings.SetIPFilter(ip.Equal)
	m := &webrtc.MediaEngine{}
	codec := webrtc.RTPCodecCapability{MimeType: "audio/L16", ClockRate: 16000, Channels: 1}
	if err := m.RegisterCodec(webrtc.RTPCodecParameters{RTPCodecCapability: codec, PayloadType: 96}, webrtc.RTPCodecTypeAudio); err != nil {
		return nil, err
	}
	pc, err := webrtc.NewAPI(webrtc.WithMediaEngine(m), webrtc.WithSettingEngine(settings)).NewPeerConnection(webrtc.Configuration{})
	if err != nil {
		return nil, err
	}
	peer := &Peer{PeerConnection: pc, ready: make(chan struct{}, 1), PCM: make(chan []byte, 100)}
	pc.OnConnectionStateChange(func(s webrtc.PeerConnectionState) {
		if s == webrtc.PeerConnectionStateConnected {
			select {
			case peer.ready <- struct{}{}:
			default:
			}
		}
	})
	if send {
		peer.track, err = webrtc.NewTrackLocalStaticRTP(codec, "speech", "device")
		if err != nil {
			pc.Close()
			return nil, err
		}
		sender, err := pc.AddTrack(peer.track)
		if err != nil {
			pc.Close()
			return nil, err
		}
		go func() {
			for {
				if _, _, err := sender.ReadRTCP(); err != nil {
					return
				}
			}
		}()
	}
	return peer, nil
}

func (pc *Peer) local(d webrtc.SessionDescription, l p.Link, k p.Kind, n uint64) error {
	ready := webrtc.GatheringCompletePromise(pc.PeerConnection)
	if err := pc.SetLocalDescription(d); err != nil {
		return err
	}
	select {
	case <-ready:
	case <-time.After(5 * time.Second):
		return errors.New("ICE gathering timeout")
	}
	return l.Send(p.Event{Kind: k, Seq: n, Text: pc.LocalDescription().SDP})
}

func (pc *Peer) Negotiate(ctx context.Context, l p.Link, n int) error {
	if pc.track != nil {
		d, err := pc.CreateOffer(nil)
		if err != nil {
			return err
		}
		if err = pc.local(d, l, offer, uint64(n)); err != nil {
			return err
		}
		e, err := l.Receive()
		if err != nil {
			return err
		}
		if e.Kind != answer {
			return errors.New("invalid answer")
		}
		if err = pc.SetRemoteDescription(webrtc.SessionDescription{Type: webrtc.SDPTypeAnswer, SDP: e.Text}); err != nil {
			return err
		}
	} else {
		e, err := l.Receive()
		if err != nil {
			return err
		}
		if e.Kind != offer || e.Seq < 1 || e.Seq > MaxFrames {
			return errors.New("invalid offer")
		}
		pc.OnTrack(func(track *webrtc.TrackRemote, _ *webrtc.RTPReceiver) { pc.receive(ctx, track, int(e.Seq)) })
		if err = pc.SetRemoteDescription(webrtc.SessionDescription{Type: webrtc.SDPTypeOffer, SDP: e.Text}); err != nil {
			return err
		}
		d, err := pc.CreateAnswer(nil)
		if err != nil {
			return err
		}
		if err = pc.local(d, l, answer, e.Seq); err != nil {
			return err
		}
	}
	select {
	case <-pc.ready:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(10 * time.Second):
		return errors.New("ICE connect timeout")
	}
}

func swap(b []byte) {
	for i := 0; i < len(b); i += 2 {
		b[i], b[i+1] = b[i+1], b[i]
	}
}

func (pc *Peer) SendPCM(ctx context.Context, b []byte) error {
	t := time.Now()
	for i := 0; len(b) > 0; i++ {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(time.Until(t.Add(time.Duration(i) * 20 * time.Millisecond))):
		}
		data := make([]byte, FrameBytes)
		b = b[copy(data, b):]
		swap(data)
		if err := pc.track.WriteRTP(&rtp.Packet{Header: rtp.Header{Version: 2, SequenceNumber: uint16(i + 1), Timestamp: uint32(i * 320)}, Payload: data}); err != nil {
			return fmt.Errorf("PCM: %w", err)
		}
	}
	return nil
}

// One bounded utterance. Reorder small bursts and fail closed on missing audio.
func (pc *Peer) receive(ctx context.Context, track *webrtc.TrackRemote, n int) {
	defer close(pc.PCM)
	pending := map[int][]byte{}
	for next := 1; next <= n; {
		track.SetReadDeadline(time.Now().Add(2 * time.Second))
		packet, _, err := track.ReadRTP()
		if err != nil {
			return
		}
		i := int(packet.SequenceNumber)
		if i < next {
			continue
		}
		if i > n || i-next > 50 || len(packet.Payload) != FrameBytes {
			return
		}
		pending[i] = packet.Payload
		for pending[next] != nil {
			b := pending[next]
			delete(pending, next)
			next++
			swap(b)
			select {
			case pc.PCM <- b:
			case <-ctx.Done():
				return
			}
		}
	}
	select {
	case pc.PCM <- nil:
	case <-ctx.Done():
	}
}

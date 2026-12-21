package media

import (
	"bytes"
	"net"
	"testing"
	"time"

	"github.com/pion/ice/v4"
	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"

	"skydrift/internal/clock"
)

func audioPair(t testing.TB) func() {
	t.Helper()
	var settings webrtc.SettingEngine
	settings.SetICEMulticastDNSMode(ice.MulticastDNSModeDisabled)
	settings.SetIncludeLoopbackCandidate(true)
	settings.SetIPFilter(func(ip net.IP) bool { return ip.Equal(net.IPv4(127, 0, 0, 1)) })
	api := webrtc.NewAPI(webrtc.WithSettingEngine(settings))
	check := func(err error) {
		if err != nil {
			t.Fatal(err)
		}
	}
	peer := func() *webrtc.PeerConnection {
		pc, err := api.NewPeerConnection(webrtc.Configuration{})
		check(err)
		t.Cleanup(func() { pc.Close() })
		return pc
	}
	a, b := peer(), peer()
	track, err := AudioSender(a)
	check(err)
	packets := make(chan *rtp.Packet, 1)
	b.OnTrack(func(remote *webrtc.TrackRemote, _ *webrtc.RTPReceiver) {
		for {
			p, _, err := remote.ReadRTP()
			if err != nil {
				return
			}
			select {
			case packets <- p:
			default:
			}
		}
	})
	ready := make(chan struct{}, 1)
	a.OnConnectionStateChange(func(s webrtc.PeerConnectionState) {
		if s == webrtc.PeerConnectionStateConnected {
			select {
			case ready <- struct{}{}:
			default:
			}
		}
	})
	exchange := func(src, dst *webrtc.PeerConnection, d webrtc.SessionDescription) {
		gathered := webrtc.GatheringCompletePromise(src)
		check(src.SetLocalDescription(d))
		select {
		case <-gathered:
		case <-time.After(5 * time.Second):
			t.Fatal("ICE gathering timeout")
		}
		check(dst.SetRemoteDescription(*src.LocalDescription()))
	}
	offer, err := a.CreateOffer(nil)
	check(err)
	exchange(a, b, offer)
	answer, err := b.CreateAnswer(nil)
	check(err)
	exchange(b, a, answer)
	select {
	case <-ready:
	case <-time.After(5 * time.Second):
		t.Fatal("connect timeout")
	}
	var seq uint16
	var pts uint32
	silence := []byte{0xf8, 0xff, 0xfe}
	return func() {
		seq++
		pts += 960
		check(SendOpus(track, seq, pts, silence))
		select {
		case p := <-packets:
			if p.SequenceNumber != seq || p.Timestamp != pts || !bytes.Equal(p.Payload, silence) {
				t.Fatal("bad RTP packet")
			}
		case <-time.After(2 * time.Second):
			t.Fatal("RTP timeout")
		}
	}
}

func TestAudio(t *testing.T) {
	start := clock.Now()
	send := audioPair(t)
	send()
	t.Log("setup to first Opus packet", clock.Now()-start)
	send()
}

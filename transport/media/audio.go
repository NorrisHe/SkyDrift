package media

import (
	"github.com/pion/rtp"
	"github.com/pion/webrtc/v4"
)

// AudioSender sends pre-encoded Opus packets. Signaling belongs to the session owner.
func AudioSender(pc *webrtc.PeerConnection) (*webrtc.TrackLocalStaticRTP, error) {
	track, err := webrtc.NewTrackLocalStaticRTP(webrtc.RTPCodecCapability{MimeType: webrtc.MimeTypeOpus, ClockRate: 48000, Channels: 2}, "audio", "device")
	if err != nil {
		return nil, err
	}
	sender, err := pc.AddTrack(track)
	if err != nil {
		return nil, err
	}
	go func() {
		for {
			if _, _, err := sender.ReadRTCP(); err != nil {
				return
			}
		}
	}()
	return track, nil
}

func SendOpus(track *webrtc.TrackLocalStaticRTP, seq uint16, pts uint32, data []byte) error {
	return track.WriteRTP(&rtp.Packet{Header: rtp.Header{Version: 2, SequenceNumber: seq, Timestamp: pts}, Payload: data})
}

package desktop

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
	"time"
)

func TestEmbeddedGTCRNNeuralDenoise(t *testing.T) {
	dn, err := newGTCRNDenoiser()
	if err != nil {
		t.Fatalf("newGTCRNDenoiser failed: %v", err)
	}
	defer dn.close()

	var in, out [audioHop]float64
	var inPower, outPower float64
	t0 := time.Now()
	const totalBlocks = 50 // 500 ms
	for b := range totalBlocks {
		for i := range audioHop {
			n := b*audioHop + i
			// Deterministic broadband noise without speech harmonics.
			h := uint32(n*2654435761) ^ uint32(n>>3)
			noise := (float64(h%20001)/10000.0 - 1.0) * 3500.0
			in[i] = noise
		}
		if !dn.processBlock(in[:], out[:]) {
			t.Fatalf("GTCRN processBlock returned false at block %d", b)
		}
		if b >= 15 {
			for i := range audioHop {
				if math.IsNaN(out[i]) || math.IsInf(out[i], 0) {
					t.Fatalf("invalid GTCRN output at block %d sample %d: %v", b, i, out[i])
				}
				inPower += in[i] * in[i]
				outPower += out[i] * out[i]
			}
		}
	}
	elapsed := time.Since(t0)
	t.Logf("GTCRN %d blocks (500ms audio) processed in %v (%.2f ms/block), noise ratio=%.3f",
		totalBlocks, elapsed, float64(elapsed.Microseconds())/1000.0/totalBlocks, outPower/inPower)
	if outPower >= inPower*0.75 {
		t.Fatalf("expected GTCRN to suppress broadband noise, inPower=%.1f outPower=%.1f", inPower, outPower)
	}
}

func TestEmbeddedCAMPPlusVoiceprintAndDiscrimination(t *testing.T) {
	t.Setenv("LOCALAPPDATA", t.TempDir())

	// Synthesize two distinct utterances from the same local SAPI voice in memory (silent).
	utt1, err := synth("Hello SkyDrift, open the web browser and check the weather today.")
	if err != nil {
		t.Skipf("SAPI unavailable in test environment: %v", err)
	}
	utt2, err := synth("Please open Notepad and write a short summary for the meeting.")
	if err != nil {
		t.Skipf("SAPI unavailable in test environment: %v", err)
	}

	// Build a synthetic musical chord (non-speech external speaker proxy, 2 seconds).
	music := make([]byte, 16000*2*2)
	for i := range 16000 * 2 {
		sec := float64(i) / 16000.0
		v := 0.35*math.Sin(2*math.Pi*261.63*sec) + 0.35*math.Sin(2*math.Pi*329.63*sec) + 0.30*math.Sin(2*math.Pi*392.00*sec)
		binary.LittleEndian.PutUint16(music[2*i:], uint16(int16(v*18000)))
	}

	t0 := time.Now()
	prof, err := enrollVoiceprintFromPCM([][]byte{utt1})
	if err != nil {
		t.Fatalf("enrollVoiceprintFromPCM failed: %v", err)
	}
	enrollDur := time.Since(t0)
	if len(prof.Embedding) != voiceprintDim || prof.Samples != 1 {
		t.Fatalf("unexpected voiceprint profile: dim=%d samples=%d", len(prof.Embedding), prof.Samples)
	}

	v, err := newVoiceprintVerifier(defaultVPThresh)
	if err != nil {
		t.Fatalf("newVoiceprintVerifier failed: %v", err)
	}

	t1 := time.Now()
	sameOK, sameScore, err := v.verify(utt2)
	verifyDur := time.Since(t1)
	if err != nil {
		t.Fatalf("verify same speaker failed: %v", err)
	}
	musicOK, musicScore, err := v.verify(music)
	if err != nil {
		t.Fatalf("verify music failed: %v", err)
	}
	t.Logf("CAM++ enroll=%v verify=%v | sameSpeaker=%.3f (ok=%v) | music=%.3f (ok=%v)",
		enrollDur, verifyDur, sameScore, sameOK, musicScore, musicOK)
	if !sameOK || sameScore < 0.55 {
		t.Fatalf("expected same speaker match >= 0.55, got %.3f", sameScore)
	}
	if musicOK || musicScore >= sameScore-0.25 {
		t.Fatalf("expected music rejected with wide margin below same speaker (same=%.3f music=%.3f)", sameScore, musicScore)
	}
}

func TestLockedMicrophoneFailsClosed(t *testing.T) {
	t.Setenv("LOCALAPPDATA", t.TempDir())
	opt := Options{Live: true, Session: "test", Voiceprint: true}
	for _, corrupt := range []bool{false, true} {
		if corrupt {
			if err := saveVoiceprint(&voiceprintProfile{Embedding: make([]float32, voiceprintDim)}); err != nil {
				t.Fatal(err)
			}
		}
		err := opt.Realtime(t.Context(), true, false, false, strings.NewReader(""), nil)
		if err == nil || !strings.Contains(err.Error(), "声纹锁") {
			t.Fatalf("startup: %v", err)
		}
	}
}

func TestVerificationErrorDiscardsUtterance(t *testing.T) {
	rejected := make(chan message, 1)
	s := session{ctx: t.Context(), blocks: make(chan []byte, 160), done: make(chan result, 1),
		emit: func(kind string, m message) {
			if kind == "input_audio_buffer.rejected" {
				rejected <- m
			}
		}}
	for i := range 150 {
		b := make([]byte, 320)
		if i < 40 {
			for j := 0; j < len(b); j += 2 {
				binary.LittleEndian.PutUint16(b[j:], 1000)
			}
		}
		s.blocks <- b
	}
	go s.listen(&voiceprintVerifier{})
	select {
	case m := <-rejected:
		if m["verification_error"] != true || s.frozen.Load() {
			t.Fatal(m)
		}
	case <-time.After(time.Second):
		t.Fatal("utterance not rejected")
	}
}

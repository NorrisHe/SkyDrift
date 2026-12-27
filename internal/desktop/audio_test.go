package desktop

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"testing"
)

func TestDelayedEchoAndNearSpeech(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 9))
	render := make([]int16, 500*160)
	var p processor
	var falseStarts, heard int
	for b := 0; b < 500; b++ {
		var mic [160]int16
		for i := range mic {
			j := 160*b + i
			if b >= 140 {
				render[j] = int16(rng.IntN(12000) - 6000)
			}
			if j >= 960 {
				mic[i] = render[j-960] / 2
			}
			if b >= 410 {
				mic[i] += int16(rng.IntN(9000) - 4500)
			}
		}
		data, voice := p.block(mic[:], render[b*160:(b+1)*160], false)
		if len(data) != 320 {
			t.Fatal("block size")
		}
		if voice && b >= 350 && b < 410 {
			falseStarts++
		}
		if voice && b >= 410 {
			heard++
		}
	}
	if falseStarts != 0 || heard < 75 {
		t.Fatalf("echo %d, near speech %d", falseStarts, heard)
	}
}

func TestQuietSyllable(t *testing.T) {
	var mic, silence [160]int16
	for i := range mic {
		mic[i] = 150
	}
	p := processor{blocks: 150, noise: 20, gain: 3}
	_, start := p.block(mic[:], silence[:], false)
	_, keep := p.block(mic[:], silence[:], true)
	if start || !keep {
		t.Fatal("quiet audio should only sustain an existing turn")
	}
}

func TestSpeechBoundary(t *testing.T) {
	var d detector
	for i := 0; i < 240; i++ {
		start, pcm, bad := d.feed(make([]byte, 320), i >= 40 && i < 100 || i >= 150 && i < 175, 65)
		if start != (i == 47) || bad || (pcm != nil) != (i == 239) {
			t.Fatal(i)
		}
	}
}

func TestPCMSentencePause(t *testing.T) {
	var d detector
	for i := range 290 {
		start, pcm, bad := d.feed(make([]byte, 320), i < 50 || i >= 140 && i < 190, 100)
		if start != (i == 7) || bad || (pcm != nil) != (i == 289) {
			t.Fatal(i)
		}
	}
}

func TestPCMEndsAfterHalfSecondSilence(t *testing.T) {
	var d detector
	for i := range 100 {
		d.feed(make([]byte, 320), i < 50, 100)
	}
	if _, pcm, bad := d.feed(nil, false, 100); bad || len(pcm) != 32000 {
		t.Fatal("lost final PCM turn")
	}
}

func TestDetectorSpeculateTriggersOnceAndResetsOnSpeech(t *testing.T) {
	var d detector
	var snaps int
	for i := range 190 {
		// Speech during [0..60), pause [60..95), speech resumes [95..115), final silence [115..190).
		speech := i < 60 || (i >= 95 && i < 115)
		_, pcm, _ := d.feed(make([]byte, 320), speech, 65)
		if pcm != nil {
			if i != 179 {
				t.Fatalf("unexpected utterance end at %d", i)
			}
			break
		}
		if snap := d.speculate(25); snap != nil {
			snaps++
			// First speculation fires at block 84 (25th quiet block after block 59).
			// Second speculation fires after resumed speech at block 139 (25th quiet block after block 114).
			if snaps == 1 && i != 84 {
				t.Fatalf("first speculate at %d, want 84", i)
			}
			if snaps == 2 && i != 139 {
				t.Fatalf("second speculate at %d, want 139", i)
			}
		}
	}
	if snaps != 2 {
		t.Fatalf("got %d speculative triggers, want 2", snaps)
	}
}

func TestMicEarlyIntentAndConfirmedEnd(t *testing.T) {
	var d detector
	for i := 0; i < 110; i++ {
		_, pcm, bad := d.feed(make([]byte, 320), i < 70, micQuietBlocks)
		if bad || (pcm != nil) != (i == 109) {
			t.Fatalf("boundary at %d", i)
		}
		if (d.speculate(speculateBlocks) != nil) != (i == 77) {
			t.Fatalf("speculation at %d", i)
		}
	}
}

func TestMicPauseInvalidatesEarlyIntent(t *testing.T) {
	var d detector
	for i := 0; i < 160; i++ {
		_, pcm, bad := d.feed(make([]byte, 320), i < 60 || i >= 95 && i < 120, micQuietBlocks)
		if bad || (pcm != nil) != (i == 159) {
			t.Fatal(i)
		}
		if (d.speculate(speculateBlocks) != nil) != (i == 67 || i == 127) {
			t.Fatal(i)
		}
	}
}

func TestEndpointHints(t *testing.T) {
	for hint, want := range map[int]int{18: 18, 26: 26, 40: 40, 65: 65, -65: 65, 0: 40, 1: 40} {
		if got := endpointBlocks(micQuietBlocks, hint); got != want {
			t.Fatal(hint, got)
		}
		if endpointBlocks(100, hint) != 100 {
			t.Fatal("PCM boundary changed")
		}
	}
}

func pcmEnergy(b []byte) float64 {
	var sum float64
	for i := 0; i+1 < len(b); i += 2 {
		v := float64(int16(binary.LittleEndian.Uint16(b[i:])))
		sum += v * v
	}
	return sum / float64(len(b)/2)
}

func Test3A_ANSAndAGCSilenceStability(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 13))
	var p processor
	var silence [160]int16
	var rawNoiseE, cleanNoiseE float64
	// 200 blocks (2s) of steady room/fan noise (~350 RMS)
	for b := range 200 {
		var mic [160]int16
		for i := range mic {
			mic[i] = int16(rng.IntN(1200) - 600)
		}
		out, voiced := p.block(mic[:], silence[:], false)
		if b >= 140 {
			if voiced {
				t.Fatalf("steady background noise triggered false speech at block %d", b)
			}
			var r float64
			for _, v := range mic {
				r += float64(v) * float64(v)
			}
			rawNoiseE += r / 160
			cleanNoiseE += pcmEnergy(out)
		}
	}
	attenDB := 10 * math.Log10(rawNoiseE/(cleanNoiseE+1e-9))
	t.Logf("NS noise attenuation: %.1f dB (gain=%.2f)", attenDB, p.gain)
	if attenDB < 6.0 {
		t.Fatalf("expected >= 6 dB NS attenuation on steady noise, got %.1f dB", attenDB)
	}
	if p.gain > 1.2 {
		t.Fatalf("AGC must not boost gain during silent noise, got %.2f", p.gain)
	}
	// Now inject voiced speech (400 Hz tone, amplitude ~1600, SNR ~10 dB over noise) and verify AGC boosts it cleanly.
	var speechRMS float64
	for b := range 80 {
		var mic [160]int16
		for i := range mic {
			tSec := float64(b*160+i) / 16000.0
			mic[i] = int16(1600 * math.Sin(2*math.Pi*400*tSec))
		}
		out, _ := p.block(mic[:], silence[:], true)
		if b >= 60 {
			speechRMS += math.Sqrt(pcmEnergy(out))
		}
	}
	speechRMS /= 20
	t.Logf("AGC boosted speech RMS: %.0f (gain=%.2f)", speechRMS, p.gain)
	if p.gain < 1.5 || speechRMS < 1800 {
		t.Fatalf("expected AGC to boost quiet speech, rms=%.0f gain=%.2f", speechRMS, p.gain)
	}
}

func Test3A_AEC_ERLE(t *testing.T) {
	rng := rand.New(rand.NewPCG(21, 99))
	render := make([]int16, 400*160)
	var p processor
	var micEchoE, outEchoE float64
	for b := range 400 {
		var mic [160]int16
		for i := range mic {
			j := b*160 + i
			render[j] = int16(rng.IntN(16000) - 8000)
			if j >= 652 {
				// Simulated multi-tap external speaker room echo
				mic[i] = int16(0.45*float64(render[j-640]) + 0.18*float64(render[j-652]))
			}
		}
		out, voiced := p.block(mic[:], render[b*160:(b+1)*160], false)
		if b >= 300 {
			if voiced {
				t.Fatalf("pure external speaker echo triggered VAD at block %d", b)
			}
			var r float64
			for _, v := range mic {
				r += float64(v) * float64(v)
			}
			micEchoE += r / 160
			outEchoE += pcmEnergy(out)
		}
	}
	erleDB := 10 * math.Log10(micEchoE/(outEchoE+1e-9))
	t.Logf("AEC ERLE: %.1f dB", erleDB)
	if erleDB < 15.0 {
		t.Fatalf("expected >= 15 dB AEC ERLE, got %.1f dB", erleDB)
	}
}

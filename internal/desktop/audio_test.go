package desktop

import (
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

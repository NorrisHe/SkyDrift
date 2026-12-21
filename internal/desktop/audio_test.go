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
		data, voice := p.block(mic[:], render[b*160:(b+1)*160])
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

func TestSpeechBoundary(t *testing.T) {
	var d detector
	for i := 0; i < 150; i++ {
		start, pcm, bad := d.feed(make([]byte, 320), i >= 40 && i < 100)
		if start != (i == 47) || bad || (pcm != nil) != (i == 149) {
			t.Fatal(i)
		}
	}
}

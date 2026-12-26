package desktop

import (
	"image"
	"image/color"
	"testing"
)

func makeTestFrame(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetRGBA(x, y, color.RGBA{
				R: uint8((x*3 + y) & 255),
				G: uint8((x + y*2) & 255),
				B: uint8((x ^ y) & 255),
				A: 255,
			})
		}
	}
	return img
}

func TestBlockSSIMIdenticalAndNoise(t *testing.T) {
	a := makeTestFrame(640, 400)
	b := makeTestFrame(640, 400)
	minS, changed := BlockSSIM(a, b, DefaultSSIMGridX, DefaultSSIMGridY, DefaultBlockSSIMThreshold)
	if minS < 0.999999 || changed != 0 {
		t.Fatalf("identical frames: minSSIM=%f changed=%d", minS, changed)
	}
	if !BlocksSimilar(a, b, DefaultSSIMGridX, DefaultSSIMGridY, DefaultBlockSSIMThreshold) {
		t.Fatal("identical frames should be similar")
	}

	// Small +/-1 compression jitter should remain >= 0.99 across all blocks.
	for i := 0; i < len(b.Pix); i += 4 {
		if b.Pix[i] < 254 {
			b.Pix[i]++
		}
	}
	minS, changed = BlockSSIM(a, b, DefaultSSIMGridX, DefaultSSIMGridY, DefaultBlockSSIMThreshold)
	if minS < DefaultBlockSSIMThreshold || changed != 0 {
		t.Fatalf("tiny jitter failed threshold: minSSIM=%f changed=%d", minS, changed)
	}
}

func TestBlockSSIMDetectsLocalizedUIChange(t *testing.T) {
	a := makeTestFrame(1280, 800)
	b := makeTestFrame(1280, 800)
	// Paint a small 40x24 button/badge change inside a single block.
	for y := 100; y < 124; y++ {
		for x := 200; x < 240; x++ {
			b.SetRGBA(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
		}
	}
	minS, changed := BlockSSIM(a, b, DefaultSSIMGridX, DefaultSSIMGridY, DefaultBlockSSIMThreshold)
	if minS >= DefaultBlockSSIMThreshold || changed != 1 {
		t.Fatalf("expected 1 changed block below 0.99, got minSSIM=%f changed=%d", minS, changed)
	}
	if BlocksSimilar(a, b, DefaultSSIMGridX, DefaultSSIMGridY, DefaultBlockSSIMThreshold) {
		t.Fatal("localized UI change must fail BlocksSimilar(0.99)")
	}
}

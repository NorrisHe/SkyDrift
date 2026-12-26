package desktop

import (
	"image"
	"math"
)

// DefaultBlockSSIMThreshold matches the harness policy: every spatial block
// must have SSIM >= 0.99 to safely reuse pre-encoded ViT / pre-prefilled Vision-KV.
const (
	DefaultBlockSSIMThreshold = 0.99
	DefaultSSIMGridX          = 8
	DefaultSSIMGridY          = 5
)

// BlockSSIM divides two same-sized RGBA/BGRA images into gridX x gridY spatial
// blocks and computes the exact luminance SSIM of every block.
// It returns (minSSIM, changedBlocks) where changedBlocks counts blocks with
// SSIM < threshold. Zero heap allocations; runs in ~1-2 ms on 1280x800.
func BlockSSIM(a, b *image.RGBA, gridX, gridY int, threshold float64) (minSSIM float64, changedBlocks int) {
	if a == nil || b == nil || a.Rect.Size() != b.Rect.Size() {
		return 0, gridX * gridY
	}
	w, h := a.Rect.Dx(), a.Rect.Dy()
	if w <= 0 || h <= 0 || gridX <= 0 || gridY <= 0 {
		return 0, 1
	}

	// Standard 8-bit SSIM stability constants: C1=(0.01*255)^2, C2=(0.03*255)^2
	const c1 = 6.5025
	const c2 = 58.5225

	minSSIM = 1.0
	for by := range gridY {
		y0 := by * h / gridY
		y1 := (by + 1) * h / gridY
		for bx := range gridX {
			x0 := bx * w / gridX
			x1 := (bx + 1) * w / gridX
			n := float64((x1 - x0) * (y1 - y0))
			if n <= 0 {
				continue
			}

			var sx, sy, sxx, syy, sxy float64
			for y := y0; y < y1; y++ {
				rowA := a.Pix[y*a.Stride:]
				rowB := b.Pix[y*b.Stride:]
				for x := x0; x < x1; x++ {
					off := x * 4
					// Rec.601 integer luma approximation in [0..255]
					lx := float64((77*uint32(rowA[off]) + 150*uint32(rowA[off+1]) + 29*uint32(rowA[off+2])) >> 8)
					ly := float64((77*uint32(rowB[off]) + 150*uint32(rowB[off+1]) + 29*uint32(rowB[off+2])) >> 8)
					sx += lx
					sy += ly
					sxx += lx * lx
					syy += ly * ly
					sxy += lx * ly
				}
			}

			mx := sx / n
			my := sy / n
			vx := math.Max(0, sxx/n-mx*mx)
			vy := math.Max(0, syy/n-my*my)
			cov := sxy/n - mx*my

			num := (2*mx*my + c1) * (2*cov + c2)
			den := (mx*mx + my*my + c1) * (vx + vy + c2)
			ssim := num / den
			if ssim < minSSIM {
				minSSIM = ssim
			}
			if ssim < threshold {
				changedBlocks++
			}
		}
	}
	return minSSIM, changedBlocks
}

// BlocksSimilar returns true iff EVERY spatial block in the grid has SSIM >= threshold.
// Short-circuits on the first block below threshold for sub-millisecond rejection.
func BlocksSimilar(a, b *image.RGBA, gridX, gridY int, threshold float64) bool {
	if a == nil || b == nil || a.Rect.Size() != b.Rect.Size() {
		return false
	}
	w, h := a.Rect.Dx(), a.Rect.Dy()
	if w <= 0 || h <= 0 || gridX <= 0 || gridY <= 0 {
		return false
	}
	const c1 = 6.5025
	const c2 = 58.5225

	for by := range gridY {
		y0 := by * h / gridY
		y1 := (by + 1) * h / gridY
		for bx := range gridX {
			x0 := bx * w / gridX
			x1 := (bx + 1) * w / gridX
			n := float64((x1 - x0) * (y1 - y0))
			if n <= 0 {
				continue
			}

			var sx, sy, sxx, syy, sxy float64
			for y := y0; y < y1; y++ {
				rowA := a.Pix[y*a.Stride:]
				rowB := b.Pix[y*b.Stride:]
				for x := x0; x < x1; x++ {
					off := x * 4
					lx := float64((77*uint32(rowA[off]) + 150*uint32(rowA[off+1]) + 29*uint32(rowA[off+2])) >> 8)
					ly := float64((77*uint32(rowB[off]) + 150*uint32(rowB[off+1]) + 29*uint32(rowB[off+2])) >> 8)
					sx += lx
					sy += ly
					sxx += lx * lx
					syy += ly * ly
					sxy += lx * ly
				}
			}

			mx := sx / n
			my := sy / n
			vx := math.Max(0, sxx/n-mx*mx)
			vy := math.Max(0, syy/n-my*my)
			cov := sxy/n - mx*my

			ssim := ((2*mx*my + c1) * (2*cov + c2)) / ((mx*mx + my*my + c1) * (vx + vy + c2))
			if ssim < threshold {
				return false
			}
		}
	}
	return true
}

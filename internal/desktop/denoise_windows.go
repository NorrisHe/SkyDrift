package desktop

import (
	"math"
	"math/cmplx"
	"sync"
)

const (
	gtcrnFFT        = 512
	gtcrnHop        = 256
	gtcrnBins       = gtcrnFFT/2 + 1 // 257
	gtcrnConvCount  = 2 * 1 * 16 * 16 * 33
	gtcrnTraCount   = 2 * 3 * 1 * 1 * 16
	gtcrnInterCount = 2 * 1 * 33 * 16
)

var (
	gtcrnSqrtHann [gtcrnFFT]float64
	gtcrnInNames  = []string{"mix", "conv_cache", "tra_cache", "inter_cache"}
	gtcrnOutNames = []string{"enh", "conv_cache_out", "tra_cache_out", "inter_cache_out"}
	gtcrnShapes   = [][]int64{
		{1, gtcrnBins, 1, 2},
		{2, 1, 16, 16, 33},
		{2, 3, 1, 1, 16},
		{2, 1, 33, 16},
	}
	gtcrnOutCounts = []int{
		gtcrnBins * 2,
		gtcrnConvCount,
		gtcrnTraCount,
		gtcrnInterCount,
	}
)

func init() {
	for i := range gtcrnFFT {
		// Periodic Hann window matching torch.hann_window(512, periodic=True).sqrt()
		h := 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(i)/float64(gtcrnFFT)))
		gtcrnSqrtHann[i] = math.Sqrt(max(0, h))
	}
}

// fft512 performs an in-place radix-2 Cooley-Tukey FFT (or IFFT when inverse=true).
func fft512(a *[gtcrnFFT]complex128, inverse bool) {
	j := 0
	for i := 1; i < gtcrnFFT; i++ {
		bit := gtcrnFFT >> 1
		for ; j&bit != 0; bit >>= 1 {
			j ^= bit
		}
		j ^= bit
		if i < j {
			a[i], a[j] = a[j], a[i]
		}
	}
	sign := -2.0 * math.Pi
	if inverse {
		sign = 2.0 * math.Pi
	}
	for size := 2; size <= gtcrnFFT; size <<= 1 {
		half := size >> 1
		step := sign / float64(size)
		wStep := cmplx.Rect(1, step)
		for i := 0; i < gtcrnFFT; i += size {
			w := complex(1, 0)
			for k := range half {
				u := a[i+k]
				v := a[i+k+half] * w
				a[i+k] = u + v
				a[i+k+half] = u - v
				w *= wStep
			}
		}
	}
	if inverse {
		const invN = complex(1.0/float64(gtcrnFFT), 0)
		for i := range gtcrnFFT {
			a[i] *= invN
		}
	}
}

// gtcrnDenoiser runs streaming 16 kHz neural speech enhancement via gtcrn_simple.onnx.
type gtcrnDenoiser struct {
	mu         sync.Mutex
	sess       *ortSession
	convCache  []float32
	traCache   []float32
	interCache []float32
	mixBuf     []float32
	inFIFO     []float64
	outFIFO    []float64
	stftPrev   [gtcrnHop]float64
	olaPrev    [gtcrnHop]float64
}

func newGTCRNDenoiser() (*gtcrnDenoiser, error) {
	sess, err := newORTSessionFromBytes(embeddedGTCRNModel, 1)
	if err != nil {
		return nil, err
	}
	return &gtcrnDenoiser{
		sess:       sess,
		convCache:  make([]float32, gtcrnConvCount),
		traCache:   make([]float32, gtcrnTraCount),
		interCache: make([]float32, gtcrnInterCount),
		mixBuf:     make([]float32, gtcrnBins*2),
		inFIFO:     make([]float64, 0, gtcrnFFT),
		outFIFO:    make([]float64, 0, gtcrnFFT),
	}, nil
}

func (d *gtcrnDenoiser) close() {
	if d == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.sess != nil {
		d.sess.close()
		d.sess = nil
	}
}

func (d *gtcrnDenoiser) reset() {
	if d == nil {
		return
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	clear(d.convCache)
	clear(d.traCache)
	clear(d.interCache)
	clear(d.stftPrev[:])
	clear(d.olaPrev[:])
	d.inFIFO = d.inFIFO[:0]
	d.outFIFO = d.outFIFO[:0]
}

// processBlock accepts 160 int16-scale float64 samples (10 ms @ 16 kHz) and writes
// 160 enhanced int16-scale float64 samples to out.
func (d *gtcrnDenoiser) processBlock(in, out []float64) bool {
	if d == nil {
		return false
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.sess == nil {
		return false
	}
	for _, x := range in {
		d.inFIFO = append(d.inFIFO, x/32768.0)
	}
	for len(d.inFIFO) >= gtcrnHop {
		if err := d.stepHopLocked(d.inFIFO[:gtcrnHop]); err != nil {
			return false
		}
		copy(d.inFIFO, d.inFIFO[gtcrnHop:])
		d.inFIFO = d.inFIFO[:len(d.inFIFO)-gtcrnHop]
	}
	if len(d.outFIFO) < len(out) {
		// Initial 16 ms priming latency: emit silence until first hop completes.
		clear(out)
		return true
	}
	for i := range out {
		v := d.outFIFO[i] * 32768.0
		if v > 32767 {
			v = 32767
		} else if v < -32768 {
			v = -32768
		}
		out[i] = v
	}
	copy(d.outFIFO, d.outFIFO[len(out):])
	d.outFIFO = d.outFIFO[:len(d.outFIFO)-len(out)]
	return true
}

func (d *gtcrnDenoiser) stepHopLocked(hop []float64) error {
	var spec [gtcrnFFT]complex128
	for i := range gtcrnHop {
		spec[i] = complex(d.stftPrev[i]*gtcrnSqrtHann[i], 0)
		spec[gtcrnHop+i] = complex(hop[i]*gtcrnSqrtHann[gtcrnHop+i], 0)
	}
	copy(d.stftPrev[:], hop)

	fft512(&spec, false)
	for k := range gtcrnBins {
		d.mixBuf[2*k] = float32(real(spec[k]))
		d.mixBuf[2*k+1] = float32(imag(spec[k]))
	}

	outs, err := d.sess.runFloat32(
		gtcrnInNames,
		[][]float32{d.mixBuf, d.convCache, d.traCache, d.interCache},
		gtcrnShapes,
		gtcrnOutNames,
		gtcrnOutCounts,
	)
	if err != nil {
		return err
	}
	enh := outs[0]
	d.convCache = outs[1]
	d.traCache = outs[2]
	d.interCache = outs[3]

	spec[0] = complex(float64(enh[0]), 0)
	spec[gtcrnFFT/2] = complex(float64(enh[(gtcrnBins-1)*2]), 0)
	for k := 1; k < gtcrnFFT/2; k++ {
		c := complex(float64(enh[2*k]), float64(enh[2*k+1]))
		spec[k] = c
		spec[gtcrnFFT-k] = cmplx.Conj(c)
	}
	fft512(&spec, true)

	for i := range gtcrnHop {
		sample := d.olaPrev[i] + real(spec[i])*gtcrnSqrtHann[i]
		d.outFIFO = append(d.outFIFO, sample)
		d.olaPrev[i] = real(spec[gtcrnHop+i]) * gtcrnSqrtHann[gtcrnHop+i]
	}
	return nil
}

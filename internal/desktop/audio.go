package desktop

import (
	"encoding/binary"
	"math"
	"math/cmplx"
	"slices"
)

const (
	noiseWarmupBlocks = 130
	audioHop          = 160 // 10 ms at 16 kHz
	audioFFTSize      = 256
	audioOverlap      = audioFFTSize - audioHop // 96 samples
	audioBins         = audioFFTSize/2 + 1      // 129 bins
	aecFilterTaps     = 512                     // 32 ms acoustic tail
	aecHistSize       = 8192                    // 512 ms ring buffer (power of 2)
	aecHistMask       = aecHistSize - 1
)

var ansWindow [audioFFTSize]float64

func init() {
	// Exact COLA raised-cosine crossfade window for hop=160, N=256 (overlap=96):
	// w[n] + w[n+160] == 1.0 across the overlap, flat 1.0 across the middle 64 samples.
	for i := range audioFFTSize {
		switch {
		case i < audioOverlap:
			ansWindow[i] = 0.5 * (1 - math.Cos(math.Pi*float64(i)/float64(audioOverlap)))
		case i >= audioHop:
			j := i - audioHop
			ansWindow[i] = 0.5 * (1 + math.Cos(math.Pi*float64(j)/float64(audioOverlap)))
		default:
			ansWindow[i] = 1.0
		}
	}
}

// fft256 performs an in-place radix-2 Cooley-Tukey FFT (or IFFT when inverse=true).
func fft256(a *[audioFFTSize]complex128, inverse bool) {
	j := 0
	for i := 1; i < audioFFTSize; i++ {
		bit := audioFFTSize >> 1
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
	for size := 2; size <= audioFFTSize; size <<= 1 {
		half := size >> 1
		step := sign / float64(size)
		wStep := cmplx.Rect(1, step)
		for i := 0; i < audioFFTSize; i += size {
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
		const invN = complex(1.0/float64(audioFFTSize), 0)
		for i := range audioFFTSize {
			a[i] *= invN
		}
	}
}

// processor implements a pure-Go 3A audio front-end on 10 ms 16 kHz mono blocks:
//  1. AEC: delay-tracking 512-tap NLMS with double-talk detection (DTD) and residual echo suppression
//  2. NS: 256-point FFT decision-directed Wiener spectral noise suppression with COLA overlap-add
//  3. AGC: speech-only adaptive gain control with soft-knee tanh peak limiting
type processor struct {
	// AEC state
	history      [aecHistSize]float64
	weights      [aecFilterTaps]float64
	renderEnergy [31]float64
	pos, delay   int
	converged    bool

	// NS state (spectral Wiener + overlap-add)
	ansInPrev  [audioOverlap]float64
	ansOutPrev [audioOverlap]float64
	noisePSD   [audioBins]float64
	prevGain   [audioBins]float64
	prevGamma  [audioBins]float64
	ansReady   bool

	// Optional neural speech enhancer (e.g. embedded GTCRN). When non-nil and
	// successful, it replaces the spectral Wiener stage and runs prior to VAD
	// so external speaker music is suppressed before triggering speech detection.
	neuralNS func(in, out []float64) bool

	// Shared VAD + AGC state
	blocks int
	noise  float64
	gain   float64
}

func energy(samples []float64) float64 {
	var sum float64
	for _, x := range samples {
		sum += x * x
	}
	return sum
}

func (p *processor) initANSIfNeeded() {
	if p.ansReady {
		return
	}
	base := p.noise
	if base <= 0 {
		base = 60
	}
	// Approximate per-bin white noise PSD for an N=256 FFT frame.
	initPSD := base * base * float64(audioFFTSize)
	for k := range audioBins {
		p.noisePSD[k] = initPSD
		p.prevGain[k] = 1.0
		p.prevGamma[k] = 1.0
	}
	p.ansReady = true
}

func (p *processor) runANS(in []float64, out []float64, voicedHint bool) {
	p.initANSIfNeeded()

	var frame [audioFFTSize]complex128
	for i := range audioOverlap {
		frame[i] = complex(p.ansInPrev[i], 0)
	}
	for i := range audioHop {
		frame[audioOverlap+i] = complex(in[i], 0)
	}
	copy(p.ansInPrev[:], in[audioHop-audioOverlap:])

	fft256(&frame, false)

	const (
		alphaDD    = 0.92 // decision-directed smoothing
		gainFloor  = 0.14 // -17 dB floor avoids musical noise
		minNoisePS = 1e4
	)

	for k := range audioBins {
		mag2 := real(frame[k])*real(frame[k]) + imag(frame[k])*imag(frame[k])
		nPSD := max(p.noisePSD[k], minNoisePS)
		gamma := mag2 / nPSD
		xi := alphaDD*(p.prevGain[k]*p.prevGain[k]*p.prevGamma[k]) + (1-alphaDD)*math.Max(gamma-1.0, 0)
		g := xi / (xi + 1.0)
		if g < gainFloor {
			g = gainFloor
		}
		// Preserve DC / ultra-low bins lightly damped to avoid thumps.
		if k == 0 && g < 0.25 {
			g = 0.25
		}
		p.prevGain[k] = g
		p.prevGamma[k] = min(gamma, 50.0)

		// Update per-bin noise PSD slowly during non-speech or when energy dips below noise floor.
		if p.blocks < 100 || mag2 < nPSD {
			p.noisePSD[k] += 0.10 * (mag2 - p.noisePSD[k])
		} else if !voicedHint && gamma < 3.5 {
			p.noisePSD[k] += 0.015 * (mag2 - p.noisePSD[k])
		}
		if p.noisePSD[k] < minNoisePS {
			p.noisePSD[k] = minNoisePS
		}

		frame[k] *= complex(g, 0)
		if k > 0 && k < audioFFTSize/2 {
			frame[audioFFTSize-k] *= complex(g, 0)
		}
	}

	fft256(&frame, true)

	// COLA overlap-add using ansWindow: exact unity sum across overlap region.
	for i := range audioOverlap {
		out[i] = p.ansOutPrev[i] + real(frame[i])*ansWindow[i]
	}
	for i := audioOverlap; i < audioHop; i++ {
		out[i] = real(frame[i]) * ansWindow[i]
	}
	for i := range audioOverlap {
		p.ansOutPrev[i] = real(frame[audioHop+i]) * ansWindow[audioHop+i]
	}
}

func softLimit(x float64) float64 {
	const knee = 26000.0
	const ceiling = 32767.0
	ax := math.Abs(x)
	if ax <= knee {
		return x
	}
	excess := (ax - knee) / (ceiling - knee)
	limited := knee + (ceiling-knee)*math.Tanh(excess)
	if x < 0 {
		return -limited
	}
	return limited
}

func (p *processor) block(mic, render []int16, speaking bool) ([]byte, bool) {
	var raw, aecOut, ansOut [audioHop]float64
	p.blocks++
	if p.blocks == 1 && p.noise == 0 {
		p.noise = 60
	}
	if p.gain <= 0 {
		p.gain = 1
	}

	var playback float64
	for i, v := range mic {
		raw[i] = float64(v)
		r := 0.0
		if i < len(render) {
			r = float64(render[i])
		}
		p.history[(p.pos+i)&aecHistMask] = r
		playback += r * r
	}

	// Stage 1: AEC — Delay estimation + Sample-by-Sample Double-Talk-Aware 512-tap NLMS
	rawEnergy := energy(raw[:])
	if rawEnergy > audioHop*45*45 && p.blocks%5 == 0 {
		best, lag := 0., 0
		for d := 0; d <= 4800; d += 2 {
			var cross, power float64
			for i := 0; i < len(raw); i += 4 {
				x := p.history[(p.pos+i-d)&aecHistMask]
				cross += x * raw[i]
				power += x * x
			}
			score := cross * cross / (power + 1)
			if power > 1e6 && score > best {
				best, lag = score, d
			}
		}
		if best > rawEnergy*0.10 && (lag < p.delay || lag >= p.delay+len(p.weights)) {
			p.delay = max(lag-32, 0)
			clear(p.weights[:])
			p.converged = false
		}
	}

	// Double-talk detector: only freeze adaptation after the echo filter has
	// actually converged on the room path, protecting barge-in speech.
	doubleTalk := false
	if p.converged {
		var preEstE, preResE float64
		for i := 0; i < audioHop; i += 2 {
			index := p.pos + i - p.delay
			var estimate float64
			for j, w := range p.weights {
				estimate += w * p.history[(index-j)&aecHistMask]
			}
			res := raw[i] - estimate
			preEstE += estimate * estimate
			preResE += res * res
		}
		doubleTalk = preEstE > (audioHop/2)*80*80 && preResE > 1.2*preEstE
	}

	var refEnergy float64
	for i, x := range raw {
		index := p.pos + i - p.delay
		var estimate, power float64
		for j, w := range p.weights {
			r := p.history[(index-j)&aecHistMask]
			estimate += w * r
			power += r * r
		}
		refEnergy += power / float64(len(p.weights))
		errSample := x - estimate
		aecOut[i] = errSample
		if !doubleTalk && power > 1e6 {
			step := 0.55 * errSample / (power + 1e6)
			for j := range p.weights {
				p.weights[j] += step * p.history[(index-j)&aecHistMask]
			}
		}
	}
	p.pos = (p.pos + audioHop) & aecHistMask
	aecEnergy := energy(aecOut[:])
	if !p.converged && refEnergy > audioHop*100*100 && rawEnergy > audioHop*80*80 && aecEnergy < 0.20*rawEnergy {
		p.converged = true
	}

	// Residual echo suppressor when far-end speaker is active without double-talk.
	p.renderEnergy[p.blocks%len(p.renderEnergy)] = playback
	peakRender := slices.Max(p.renderEnergy[:])
	echoSuppressed := aecEnergy < 0.12*peakRender || (refEnergy > audioHop*100*100 && aecEnergy < 0.08*rawEnergy)
	if echoSuppressed && !doubleTalk {
		for i := range aecOut {
			aecOut[i] *= 0.12
		}
	}

	// Stage 2: NS — Prefer neural speech enhancement (GTCRN) when configured so
	// non-stationary music is suppressed before VAD; otherwise fall back to Wiener NS.
	usedNeural := p.neuralNS != nil && p.neuralNS(aecOut[:], ansOut[:])
	vadRMS := math.Sqrt(aecEnergy / audioHop)
	if usedNeural {
		vadRMS = math.Sqrt(energy(ansOut[:]) / audioHop)
	}
	if vadRMS < p.noise || p.blocks < noiseWarmupBlocks {
		p.noise += 0.08 * (vadRMS - p.noise)
	} else {
		p.noise += 0.002 * (min(vadRMS, p.noise*3+10) - p.noise)
	}
	threshold := max(240., p.noise*4.0)
	if speaking {
		threshold = max(90., p.noise*2.8)
	}
	voiced := p.blocks > noiseWarmupBlocks && vadRMS > threshold && vadRMS*p.gain > 180
	if echoSuppressed {
		voiced = false
	}

	if !usedNeural {
		p.runANS(aecOut[:], ansOut[:], voiced)
	}

	// Stage 3: AGC — Speech-only adaptive gain + soft limiter
	ansRMS := math.Sqrt(energy(ansOut[:]) / audioHop)
	const targetRMS = 4200.0
	if ansRMS > 1 {
		desired := min(6.0, max(0.5, targetRMS/(ansRMS+1)))
		if desired < p.gain {
			// Fast gain reduction on loud peaks to avoid clipping.
			p.gain += 0.35 * (desired - p.gain)
		} else if voiced {
			// Only boost gain during confirmed speech, never amplify silent room noise.
			p.gain += 0.04 * (desired - p.gain)
		}
	}

	data := make([]byte, audioHop*2)
	for i, x := range ansOut {
		sample := softLimit(x * p.gain)
		binary.LittleEndian.PutUint16(data[2*i:], uint16(int16(max(-32768., min(32767., sample)))))
	}
	return data, voiced
}

const (
	speechStartVotes = 8
	maxTurnBlocks    = 2800
	micQuietBlocks   = 40 // 400 ms of silence before accepting a microphone turn
	speculateBlocks  = 8  // classify early, never execute before confirmation
)

type detector struct {
	pre, turn  []byte
	votes      uint16
	quiet      int
	speculated bool
}

// speculate returns a copy of the active utterance once trailing silence reaches
// minQuiet blocks (e.g. 250 ms), allowing /intent and draft verification to run
// while full VAD confirmation finishes.
func (d *detector) speculate(minQuiet int) []byte {
	if d.turn == nil || d.speculated || d.quiet < minQuiet || len(d.turn) < (22+minQuiet)*320 {
		return nil
	}
	d.speculated = true
	return append([]byte(nil), d.turn...)
}

func (d *detector) feed(data []byte, speech bool, quietBlocks int) (start bool, utterance []byte, discard bool) {
	if d.turn == nil {
		d.pre = append(d.pre, data...)
		if len(d.pre) > 32*320 {
			d.pre = d.pre[320:]
		}
		d.votes = d.votes << 1 & 1023
		if speech {
			d.votes++
		}
		count := 0
		for v := d.votes; v != 0; v &= v - 1 {
			count++
		}
		if count < speechStartVotes {
			return false, nil, false
		}
		d.turn = d.pre
		d.pre = nil
		return true, nil, false
	}
	d.turn = append(d.turn, data...)
	if speech {
		d.quiet = 0
		d.speculated = false
	} else {
		d.quiet++
	}
	if d.quiet < quietBlocks && data != nil && len(d.turn) < maxTurnBlocks*320 {
		return false, nil, false
	}
	utterance = d.turn
	discard = d.quiet < min(50, quietBlocks) || len(utterance) < (22+min(50, quietBlocks))*320
	*d = detector{}
	return false, utterance, discard
}

// Manual PCM input keeps its longer sentence boundary.
func endpointBlocks(base, hint int) int {
	if base == micQuietBlocks {
		switch hint {
		case -65:
			return 65
		case 18, 26, 40, 65:
			return hint
		}
	}
	return base
}

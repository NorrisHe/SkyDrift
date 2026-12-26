package desktop

import (
	"encoding/binary"
	"math"
	"slices"
)

// Audio uses 10 ms blocks at 16 kHz. The adaptive filter tracks the delay
// and gain of the local speaker reference, never audio from other apps.
type processor struct {
	history            [8192]float64
	weights            [256]float64
	renderEnergy       [31]float64
	pos, delay, blocks int
	noise, gain        float64
}

func energy(samples []float64) float64 {
	var sum float64
	for _, x := range samples {
		sum += x * x
	}
	return sum
}

func (p *processor) block(mic, render []int16, speaking bool) ([]byte, bool) {
	var raw, clean [160]float64
	p.blocks++
	var playback float64
	for i, v := range mic {
		raw[i] = float64(v)
		p.history[(p.pos+i)&8191] = float64(render[i])
		playback += float64(render[i]) * float64(render[i])
	}
	// Estimate the strongest echo tap before adapting the short impulse response.
	rawEnergy := energy(raw[:])
	if rawEnergy > 160*45*45 && p.blocks%5 == 0 {
		best, lag := 0., 0
		for d := 0; d <= 4800; d++ {
			var cross, power float64
			for i := 0; i < len(raw); i += 4 {
				x := p.history[(p.pos+i-d)&8191]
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
		}
	}
	var refEnergy float64
	for i, x := range raw {
		index := p.pos + i - p.delay
		var estimate, power float64
		for j, w := range p.weights {
			r := p.history[(index-j)&8191]
			estimate += w * r
			power += r * r
		}
		refEnergy += power / float64(len(p.weights))
		clean[i] = x - estimate
		if power > 1e6 {
			step := 0.55 * clean[i] / (power + 1e6)
			for j := range p.weights {
				p.weights[j] += step * p.history[(index-j)&8191]
			}
		}
	}
	p.pos = (p.pos + 160) & 8191
	cleanEnergy := energy(clean[:])
	rms := math.Sqrt(cleanEnergy / 160)
	if p.blocks == 1 {
		p.noise = 60
		p.gain = 1
	}
	if rms < p.noise || p.blocks < 130 {
		p.noise += 0.08 * (rms - p.noise)
	} else {
		p.noise += 0.002 * (min(rms, p.noise*3+10) - p.noise)
	}
	gate := max(0.08, 1-1.4*p.noise/(rms+1))
	target := min(6., 5000/(rms+1))
	if target < p.gain {
		p.gain = target
	} else {
		p.gain += 0.03 * (target - p.gain)
	}
	data := make([]byte, 320)
	for i, x := range clean {
		binary.LittleEndian.PutUint16(data[2*i:], uint16(int16(max(-32768., min(32767., x*gate*p.gain)))))
	}
	threshold := max(240., p.noise*4)
	if speaking {
		threshold = max(90., p.noise*2.8)
	}
	voiced := p.blocks > 130 && rms > threshold && rms*gate*p.gain > 180
	// Cover speaker latency while the echo filter is still finding the delay.
	p.renderEnergy[p.blocks%len(p.renderEnergy)] = playback
	if cleanEnergy < 0.12*slices.Max(p.renderEnergy[:]) || refEnergy > 160*100*100 && cleanEnergy < 0.08*rawEnergy {
		voiced = false
	}
	return data, voiced
}

const (
	micQuietBlocks  = 40 // 400 ms of silence before accepting a microphone turn
	speculateBlocks = 8  // classify early, never execute before confirmation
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
		if count < 8 {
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
	if d.quiet < quietBlocks && data != nil && len(d.turn) < 2800*320 {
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

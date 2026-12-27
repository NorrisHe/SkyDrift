package desktop

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"
)

const (
	fbankSampleRate  = 16000
	fbankFrameLen    = 400 // 25 ms
	fbankFrameShift  = 160 // 10 ms
	fbankFFTSize     = 512
	fbankNumBins     = 80
	fbankLowFreq     = 20.0
	fbankHighFreq    = 7600.0
	fbankPreemph     = 0.97
	voiceprintDim    = 192
	defaultVPThresh  = 0.52
	minEnrollBytes   = 16000 * 2 // >= 1.0 s of 16 kHz mono PCM16LE
	minVerifyBytes   = 6400 * 2  // >= 0.4 s
	maxVerifySeconds = maxTurnBlocks / 100
)

var (
	fbankPovey  [fbankFrameLen]float64
	fbankMelWts [fbankNumBins][fbankFFTSize/2 + 1]float64
	fbankReady  sync.Once
)

func hzToMel(hz float64) float64 {
	return 1127.0 * math.Log(1.0+hz/700.0)
}

func initFbankTables() {
	fbankReady.Do(func() {
		// Kaldi Povey window: Hann^0.85
		for n := range fbankFrameLen {
			h := 0.5 - 0.5*math.Cos(2.0*math.Pi*float64(n)/float64(fbankFrameLen-1))
			fbankPovey[n] = math.Pow(max(0, h), 0.85)
		}
		melLow := hzToMel(fbankLowFreq)
		melHigh := hzToMel(fbankHighFreq)
		melDelta := (melHigh - melLow) / float64(fbankNumBins+1)
		fftBinWidth := float64(fbankSampleRate) / float64(fbankFFTSize)

		for m := range fbankNumBins {
			leftMel := melLow + float64(m)*melDelta
			centerMel := melLow + float64(m+1)*melDelta
			rightMel := melLow + float64(m+2)*melDelta
			for k := range fbankFFTSize/2 + 1 {
				mel := hzToMel(float64(k) * fftBinWidth)
				up := (mel - leftMel) / (centerMel - leftMel)
				down := (rightMel - mel) / (rightMel - centerMel)
				w := math.Min(up, down)
				if w > 0 {
					fbankMelWts[m][k] = w
				}
			}
		}
	})
}

// extractFbank80 computes Kaldi-compatible 80-dim log-mel filterbank features
// with per-utterance global-mean CMN matching 3D-Speaker CAM++.
func extractFbank80(pcm16 []byte) ([]float32, int) {
	initFbankTables()
	nSamples := len(pcm16) / 2
	if maxSamples := maxVerifySeconds * fbankSampleRate; nSamples > maxSamples {
		nSamples = maxSamples
	}
	if nSamples < fbankFrameLen {
		return nil, 0
	}
	samples := make([]float64, nSamples)
	for i := range nSamples {
		samples[i] = float64(int16(binary.LittleEndian.Uint16(pcm16[2*i:]))) / 32768.0
	}

	numFrames := 1 + (nSamples-fbankFrameLen)/fbankFrameShift
	feats := make([]float32, numFrames*fbankNumBins)
	var mean [fbankNumBins]float64
	var fftBuf [fbankFFTSize]complex128
	var power [fbankFFTSize/2 + 1]float64
	var frame [fbankFrameLen]float64

	for t := range numFrames {
		off := t * fbankFrameShift
		// Remove DC offset per frame (Kaldi default).
		var sum float64
		for i := range fbankFrameLen {
			sum += samples[off+i]
		}
		dc := sum / float64(fbankFrameLen)
		for i := range fbankFrameLen {
			frame[i] = samples[off+i] - dc
		}
		// Pre-emphasis + Povey window.
		for i := fbankFrameLen - 1; i >= 1; i-- {
			frame[i] = (frame[i] - fbankPreemph*frame[i-1]) * fbankPovey[i]
		}
		frame[0] = (frame[0] - fbankPreemph*frame[0]) * fbankPovey[0]

		for i := range fbankFrameLen {
			fftBuf[i] = complex(frame[i], 0)
		}
		for i := fbankFrameLen; i < fbankFFTSize; i++ {
			fftBuf[i] = 0
		}
		fft512(&fftBuf, false)

		for k := range fbankFFTSize/2 + 1 {
			re, im := real(fftBuf[k]), imag(fftBuf[k])
			power[k] = re*re + im*im
		}

		base := t * fbankNumBins
		for m := range fbankNumBins {
			var e float64
			wts := &fbankMelWts[m]
			for k := range fbankFFTSize/2 + 1 {
				if w := wts[k]; w > 0 {
					e += w * power[k]
				}
			}
			if e < 1.1920929e-7 {
				e = 1.1920929e-7
			}
			lv := math.Log(e)
			feats[base+m] = float32(lv)
			mean[m] += lv
		}
	}

	// Global-mean CMN across time frames.
	invT := 1.0 / float64(numFrames)
	for m := range fbankNumBins {
		mean[m] *= invT
	}
	for t := range numFrames {
		base := t * fbankNumBins
		for m := range fbankNumBins {
			feats[base+m] -= float32(mean[m])
		}
	}
	return feats, numFrames
}

func l2Normalize(v []float32) []float32 {
	var sq float64
	for _, x := range v {
		sq += float64(x) * float64(x)
	}
	if sq <= 1e-12 {
		return v
	}
	inv := float32(1.0 / math.Sqrt(sq))
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = x * inv
	}
	return out
}

func cosineSimilarity(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if na <= 1e-12 || nb <= 1e-12 {
		return 0
	}
	return dot / math.Sqrt(na*nb)
}

type voiceprintProfile struct {
	Embedding []float32 `json:"embedding"`
	Samples   int       `json:"samples"`
	UpdatedAt string    `json:"updated_at"`
}

func voiceprintPath() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "SkyDrift", "voiceprint.json"), nil
}

func loadVoiceprint() (*voiceprintProfile, error) {
	path, err := voiceprintPath()
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var p voiceprintProfile
	if err := json.Unmarshal(data, &p); err != nil {
		return nil, err
	}
	if len(p.Embedding) != voiceprintDim {
		return nil, errors.New("invalid voiceprint dimension")
	}
	p.Embedding = l2Normalize(p.Embedding)
	if !(cosineSimilarity(p.Embedding, p.Embedding) > 0.99) {
		return nil, errors.New("invalid voiceprint vector")
	}
	return &p, nil
}

func saveVoiceprint(p *voiceprintProfile) error {
	path, err := voiceprintPath()
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func clearVoiceprint() error {
	path, err := voiceprintPath()
	if err != nil {
		return err
	}
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

type voiceprintVerifier struct {
	mu        sync.Mutex
	sess      *ortSession
	profile   *voiceprintProfile
	threshold float64
}

var (
	vpModelMu   sync.Mutex
	vpModelSess *ortSession
)

func getCAMPPlusSession() (*ortSession, error) {
	vpModelMu.Lock()
	defer vpModelMu.Unlock()
	if vpModelSess != nil {
		return vpModelSess, nil
	}
	sess, err := newORTSessionFromBytes(embeddedCAMPPlusModel, 2)
	if err != nil {
		return nil, err
	}
	vpModelSess = sess
	return vpModelSess, nil
}

func extractSpeakerEmbedding(pcm16 []byte) ([]float32, error) {
	if len(pcm16) < minVerifyBytes {
		return nil, errors.New("speech too short for voiceprint")
	}
	feats, numFrames := extractFbank80(pcm16)
	if numFrames < 20 {
		return nil, errors.New("insufficient speech frames for voiceprint")
	}
	sess, err := getCAMPPlusSession()
	if err != nil {
		return nil, err
	}
	outs, err := sess.runFloat32(
		[]string{"x"},
		[][]float32{feats},
		[][]int64{{1, int64(numFrames), fbankNumBins}},
		[]string{"embedding"},
		[]int{voiceprintDim},
	)
	if err != nil {
		return nil, err
	}
	return l2Normalize(outs[0]), nil
}

func newVoiceprintVerifier(threshold float64) (*voiceprintVerifier, error) {
	prof, err := loadVoiceprint()
	if err != nil {
		return nil, err
	}
	sess, err := getCAMPPlusSession()
	if err != nil {
		return nil, err
	}
	if threshold <= 0.1 || threshold >= 0.95 {
		threshold = defaultVPThresh
	}
	return &voiceprintVerifier{sess: sess, profile: prof, threshold: threshold}, nil
}

// Each release covers only the PCM checked since the last release. Count
// voiced 10 ms blocks so the detector's silence pre-roll cannot open the gate.
type voiceGate struct {
	released, voiced, lastVoice int
	rejected                    bool
	score                       float64
	err                         error
	elapsed                     time.Duration
}

func (g *voiceGate) check(pcm []byte, verify func([]byte) (bool, float64, error)) bool {
	started := time.Now()
	ok, score, err := verify(pcm)
	g.elapsed += time.Since(started)
	g.score, g.err = score, err
	return ok && err == nil
}

func (g *voiceGate) advance(pcm []byte, verify func([]byte) (bool, float64, error)) {
	if g.rejected {
		return
	}
	g.lastVoice = len(pcm)
	g.voiced++
	if g.voiced%40 != 0 {
		return
	}
	// Short windows need stronger evidence. Never relax the enrolled threshold.
	floor := 0.0
	switch g.voiced {
	case 40:
		floor = 0.60
	case 80:
		floor = 0.56
	}
	if g.check(pcm[g.released:], verify) && g.score >= floor {
		g.released = len(pcm)
		g.voiced = 0
	} else if g.err != nil || g.voiced >= 120 {
		g.rejected = true
	}
}

func (g *voiceGate) finish(pcm []byte, verify func([]byte) (bool, float64, error)) bool {
	if g.rejected {
		return false
	}
	if g.released > 0 && g.voiced > 0 {
		// Give short tails up to 800 ms of context, excluding trailing VAD silence.
		end := g.lastVoice
		start := g.released
		if g.voiced < 40 {
			start = min(start, max(0, end-800*32))
		}
		if !g.check(pcm[start:end], verify) {
			return false
		}
	}
	return g.check(pcm, verify)
}

// verify returns (match, similarityScore, error).
func (v *voiceprintVerifier) verify(pcm16 []byte) (bool, float64, error) {
	if v == nil {
		return false, 0, errors.New("voiceprint verifier unavailable")
	}
	v.mu.Lock()
	prof := v.profile
	thresh := v.threshold
	sess := v.sess
	v.mu.Unlock()
	if prof == nil || sess == nil {
		return false, 0, errors.New("voiceprint verifier unavailable")
	}
	feats, numFrames := extractFbank80(pcm16)
	if numFrames < 20 {
		return false, 0, nil
	}
	outs, err := sess.runFloat32(
		[]string{"x"},
		[][]float32{feats},
		[][]int64{{1, int64(numFrames), fbankNumBins}},
		[]string{"embedding"},
		[]int{voiceprintDim},
	)
	if err != nil {
		return false, 0, err
	}
	emb := l2Normalize(outs[0])
	score := cosineSimilarity(emb, prof.Embedding)
	return score >= thresh, score, nil
}

// enrollVoiceprintFromPCM computes and saves an averaged L2-normalized embedding
// from one or more 16 kHz mono PCM16LE speech clips.
func enrollVoiceprintFromPCM(clips [][]byte) (*voiceprintProfile, error) {
	acc := make([]float64, voiceprintDim)
	count := 0
	for _, pcm := range clips {
		if len(pcm) < minEnrollBytes {
			continue
		}
		emb, err := extractSpeakerEmbedding(pcm)
		if err != nil {
			return nil, err
		}
		for i := range voiceprintDim {
			acc[i] += float64(emb[i])
		}
		count++
	}
	if count == 0 {
		return nil, errors.New("未录到足够清晰的人声（请至少朗读 1.5 秒）")
	}
	avg := make([]float32, voiceprintDim)
	for i := range voiceprintDim {
		avg[i] = float32(acc[i] / float64(count))
	}
	prof := &voiceprintProfile{
		Embedding: l2Normalize(avg),
		Samples:   count,
		UpdatedAt: time.Now().Format("2006-01-02 15:04:05"),
	}
	if err := saveVoiceprint(prof); err != nil {
		return nil, err
	}
	return prof, nil
}

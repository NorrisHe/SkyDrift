package desktop

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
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

	for _, ms := range []int{400, 800, 1200} {
		size := ms * 32
		for name, pcm := range map[string][]byte{"same": utt2, "music": music} {
			start := time.Now()
			var scores []float64
			for end := size; end <= len(pcm); end += size {
				_, score, err := v.verify(pcm[end-size : end])
				if err != nil {
					t.Fatal(err)
				}
				scores = append(scores, math.Round(score*1000)/1000)
			}
			if len(scores) == 0 {
				t.Fatal("no windows")
			}
			t.Logf("%s %dms: %v mean inference %v", name, ms, scores, time.Since(start)/time.Duration(len(scores)))
		}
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

func TestSharedMicVoiceprint(t *testing.T) {
	t.Setenv("LOCALAPPDATA", t.TempDir())
	process := func(text string) []byte {
		raw, err := synth(text)
		if err != nil {
			t.Skipf("SAPI unavailable: %v", err)
		}
		var p processor
		dn := p.enableDenoise()
		if dn == nil {
			t.Fatal("GTCRN unavailable")
		}
		defer dn.close()
		var d detector
		var out []byte
		active := 0
		for range noiseWarmupBlocks {
			_, voice, _ := p.micBlock(make([]byte, audioHop*2), nil, false)
			if voice {
				t.Fatal("calibration classified as speech")
			}
		}
		for len(raw) >= audioHop*2 {
			clean, voice, _ := p.micBlock(raw[:audioHop*2], nil, d.turn != nil)
			d.feed(clean, voice, micQuietBlocks)
			if voice {
				active += audioHop
			}
			out = append(out, clean...)
			raw = raw[audioHop*2:]
		}
		if active < 12000 {
			t.Fatalf("only %d active samples", active)
		}
		return out
	}
	a := process("Hello SkyDrift, open the web browser and check the weather today.")
	b := process("Please open Notepad and write a short summary for the meeting.")
	if _, err := enrollVoiceprintFromPCM([][]byte{a}); err != nil {
		t.Fatal(err)
	}
	v, err := newVoiceprintVerifier(defaultVPThresh)
	if err != nil {
		t.Fatal(err)
	}
	for _, ms := range []int{400, 800, 1200, len(b) / 32} {
		if ms*32 > len(b) {
			t.Fatal("short test audio")
		}
		ok, score, err := v.verify(b[:ms*32])
		if err != nil || ms == len(b)/32 && !ok {
			t.Fatal(ms, score, err)
		}
		t.Logf("shared microphone chain %dms: %.3f", ms, score)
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

func TestAdaptiveVoiceGate(t *testing.T) {
	pcm := make([]byte, 180*320)
	for _, tc := range []struct {
		scores  []float64
		release int
	}{
		{[]float64{0.7}, 40}, {[]float64{0.54, 0.62}, 80}, {[]float64{0.3, 0.54, 0.53}, 120}, {[]float64{0.3, 0.1, 0.2}, 0},
	} {
		var g voiceGate
		calls := 0
		verify := func(chunk []byte) (bool, float64, error) {
			calls++
			if len(chunk) != calls*40*320 {
				t.Fatal("unexpected window", len(chunk))
			}
			score := tc.scores[calls-1]
			return score >= 0.52, score, nil
		}
		for i := 1; i <= 40*len(tc.scores); i++ {
			g.advance(pcm[:i*320], verify)
			if i < 40*len(tc.scores) && g.released != 0 {
				t.Fatal("early release")
			}
		}
		if g.released != tc.release*320 || g.rejected != (tc.release == 0) {
			t.Fatal(tc, g)
		}
	}
	var g voiceGate
	match := func([]byte) (bool, float64, error) { return true, .8, nil }
	wrong := func([]byte) (bool, float64, error) { return false, .1, nil }
	for i := 1; i <= 40; i++ {
		g.advance(pcm[:i*320], match)
	}
	if !g.finish(pcm, match) {
		t.Fatal("verified final blocked")
	}
	if g.finish(pcm, wrong) {
		t.Fatal("ignored final mismatch")
	}
	tail := g
	tail.advance(pcm[:41*320], wrong)
	if tail.finish(pcm, func(b []byte) (bool, float64, error) { return len(b) == len(pcm), .8, nil }) {
		t.Fatal("failed tail skipped")
	}
	for i := 41; i <= 160; i++ {
		g.advance(pcm[:i*320], wrong)
	}
	if g.released != 40*320 || g.finish(pcm, match) {
		t.Fatal("released changed speaker")
	}
}

func TestVerifiedStreamDiscard(t *testing.T) {
	// Exercise the real model and local transport without a microphone.
	block := make([]byte, 320)
	for i := range 160 {
		binary.LittleEndian.PutUint16(block[2*i:], uint16(int16(5000*math.Sin(float64(i)*.17))))
	}
	segment := bytes.Repeat(block, 40)
	emb, err := extractSpeakerEmbedding(segment)
	if err != nil {
		t.Fatal(err)
	}
	sess, err := getCAMPPlusSession()
	if err != nil {
		t.Fatal(err)
	}
	v := &voiceprintVerifier{sess: sess, profile: &voiceprintProfile{Embedding: emb}, threshold: .9}
	calls := make(chan Turn, 5)
	ack := make(chan struct{})
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req Turn
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		if r.URL.Path == "/audio/discard" {
			req.DiscardSpeech = true
		}
		calls <- req
		if req.Partial {
			select {
			case <-ack:
			case <-time.After(2 * time.Second):
				t.Error("ack timeout")
			}
		}
		json.NewEncoder(w).Encode("OK")
	}))
	defer worker.Close()
	pool := newControlPool(Network{})
	defer pool.close()
	pool.put(testChannel(t, t.Context(), worker.URL))
	rejected := make(chan message, 1)
	s := session{ctx: t.Context(), opt: Options{control: pool}, blocks: make(chan []byte, 160), done: make(chan result, 1), emit: func(kind string, m message) {
		if kind == "input_audio_buffer.rejected" {
			rejected <- m
		}
	}}
	go s.listen(v)
	next := func() Turn {
		select {
		case req := <-calls:
			return req
		case <-time.After(4 * time.Second):
			t.Fatal("no audio RPC")
			return Turn{}
		}
	}
	for range 40 {
		s.blocks <- block
	}
	first := next()
	if !first.Partial || first.Speech == "" || !bytes.Equal(first.PCM, segment) {
		t.Fatal("unverified prefix")
	}
	v.mu.Lock()
	v.sess = nil
	v.mu.Unlock()
	for range 40 {
		s.blocks <- block
	}
	for range 72 {
		s.blocks <- make([]byte, 320)
	}
	select {
	case m := <-rejected:
		if m["partial_sent"] != true || m["verification_error"] != true {
			t.Fatal(m)
		}
	case <-time.After(time.Second):
		t.Fatal("missing verification error")
	}
	close(ack)
	last := next()
	if !last.DiscardSpeech || last.Speech != first.Speech || len(last.PCM) != 0 {
		t.Fatal("expected discard only")
	}
}

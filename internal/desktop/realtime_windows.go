package desktop

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type event struct {
	Type     string `json:"type"`
	ID       string `json:"event_id"`
	RID      string `json:"response_id"`
	Audio    []byte `json:"audio"`
	Response struct {
		Input string `json:"input"`
		Reply string `json:"reply"`
	} `json:"response"`
}

type response struct {
	ID        string           `json:"id"`
	Request   string           `json:"request_id"`
	Status    string           `json:"status"`
	Mode      string           `json:"reply"`
	Output    []map[string]any `json:"output"`
	Steps     int              `json:"steps"`
	Reason    string           `json:"reason,omitempty"`
	delivered bool
	hash      [32]byte
	stop      context.CancelFunc
	finished  chan struct{}
}

type result struct {
	id, status string
	action     string
	step       *StepMetrics
	err        error
}

type message = map[string]any
type session struct {
	ctx               context.Context
	opt               Options
	mic, audio, speak bool
	emit              func(string, message)
	blocks, render    chan []byte
	done              chan result
	active, latest    *response
	past              []*response
	frozen, busy      atomic.Bool
	version           atomic.Uint64
	voices            chan voiceResult
	stopSpeech        context.CancelFunc
	playback          sync.Mutex
	turnOrigin        time.Time
	lastStepAt        time.Time
	t1Ms              float64
	lastTranscript    string
}

func (s *session) say(r *response, phase, text string) {
	s.emit("response.output_text.done", message{"response_id": r.ID, "request_id": r.Request, "phase": phase, "text": text})
	if !s.speak {
		return
	}
	if s.stopSpeech != nil {
		s.stopSpeech()
	}
	ctx, cancel := context.WithCancel(s.ctx)
	s.stopSpeech = cancel
	go func() {
		s.playback.Lock()
		defer s.playback.Unlock()
		data, err := synth(text)
		if ctx.Err() != nil {
			return
		}
		if err == nil {
			s.emit("output_audio_buffer.started", message{"response_id": r.ID})
			err = play(ctx, data, s.render)
			kind := "output_audio_buffer.stopped"
			if ctx.Err() != nil {
				kind = "output_audio_buffer.cleared"
			}
			s.emit(kind, message{"response_id": r.ID})
		}
		if err != nil && ctx.Err() == nil {
			s.emit("error", message{"message": err.Error()})
		}
	}()
}

func resultText(status string) string {
	return map[string]string{
		"completed":  "模型报告任务已完成",
		"paused":     "任务已暂停",
		"cancelled":  "任务已取消",
		"failed":     "任务失败",
		"refused":    "已拒绝执行",
		"incomplete": "已达到操作步数上限",
	}[status]
}

func (s *session) finish(status, reason string) {
	r := s.active
	if r == nil {
		return
	}
	r.stop()
	<-r.finished
	s.active = nil
	r.Status = status
	r.Reason = reason
	text := resultText(status)
	r.Output = []message{{"content": []message{{"type": "output_text", "text": text}}}}
	if (r.Mode == "immediate" || r.Mode == "async") && status == "completed" {
		s.say(r, "result", text)
	}
	doneMsg := message{"response": r}
	if !s.turnOrigin.IsZero() {
		doneMsg["t2_ms"] = math.Round(float64(time.Since(s.turnOrigin).Microseconds())/100.0) / 10.0
		if s.t1Ms > 0 {
			doneMsg["t1_ms"] = s.t1Ms
		}
	}
	s.emit("response.done", doneMsg)
}

func (s *session) handle(e event) error {
	if len(e.ID) == 0 || len(e.ID) > 128 {
		return errors.New("expected event_id")
	}
	if e.Type == "input_audio_buffer.append" {
		if !s.audio || len(e.Audio) == 0 || len(e.Audio)%640 != 0 || len(e.Audio) > 32000 || cap(s.blocks)-len(s.blocks) < len(e.Audio)/320 {
			return errors.New("invalid audio input or buffer full")
		}
		for i := 0; i < len(e.Audio); i += 320 {
			s.blocks <- e.Audio[i : i+320]
		}
		return nil
	}
	data, _ := json.Marshal(e)
	hash := sha256.Sum256(data)
	var r *response
	for _, old := range s.past {
		if old.Request == e.ID {
			if old.hash != hash {
				return errors.New("event_id reused")
			}
			s.emit("response.snapshot", message{"response": old, "request_id": e.ID})
			return nil
		}
		if old.ID == e.RID {
			r = old
		}
	}
	switch e.Type {
	case "response.create", "response.replace", "response.resume":
		resume := e.Type == "response.resume"
		replace := e.Type == "response.replace"
		if replace && (s.active == nil || s.active != r) || !replace && s.active != nil {
			return errors.New("active response mismatch")
		}
		if resume && (e.Response.Input != "" || e.RID != "" && (r == nil || r != s.latest)) {
			return errors.New("invalid resume")
		}
		if !resume && len(e.Audio) == 0 && (strings.TrimSpace(e.Response.Input) == "" || len([]rune(e.Response.Input)) > 2000 || strings.ContainsRune(e.Response.Input, 0)) {
			return errors.New("invalid input")
		}
		mode := e.Response.Reply
		switch mode {
		case "":
			mode = "immediate"
		case "async", "immediate", "silent", "deferred":
		default:
			return errors.New("unknown reply mode")
		}
		if replace {
			s.finish("cancelled", "replaced")
		}
		ctx, stop := context.WithCancel(s.ctx)
		r = &response{ID: "resp_" + rand.Text(), Request: e.ID, Status: "in_progress", Mode: mode, stop: stop, finished: make(chan struct{}), hash: hash, Output: []message{}}
		s.past = append(s.past, r)
		if len(s.past) > 128 {
			s.past = s.past[1:]
		}
		s.active = r
		s.latest = r
		if strings.TrimSpace(e.Response.Input) != "" {
			s.lastTranscript = strings.TrimSpace(e.Response.Input)
		}
		s.emit("response.created", message{"response": r, "request_id": e.ID, "transcript": s.lastTranscript})
		if mode == "async" {
			s.say(r, "acknowledgement", "任务已接收，完成后会自动回复。")
		}
		if s.turnOrigin.IsZero() {
			s.turnOrigin = time.Now()
		}
		s.lastStepAt = time.Time{}
		s.t1Ms = 0
		opt := s.opt
		opt.Goal = e.Response.Input
		opt.Audio = e.Audio
		opt.Resume = resume
		opt.freeze = &s.frozen
		opt.OnStep = func(m StepMetrics) {
			cp := m
			select {
			case s.done <- result{id: r.ID, status: "progress", action: m.Action, step: &cp}:
			case <-ctx.Done():
			}
		}
		go func() {
			status, err := opt.Run(ctx)
			close(r.finished)
			select {
			case s.done <- result{id: r.ID, status: status, err: err}:
			case <-ctx.Done():
			}
		}()
	case "response.get", "response.reply", "response.pause", "response.cancel":
		if r == nil {
			return errors.New("unknown response")
		}
		if e.Type == "response.get" {
			s.emit("response.snapshot", message{"response": r, "request_id": e.ID})
			return nil
		}
		if e.Type == "response.reply" {
			if r.Status == "in_progress" || r.Mode != "deferred" || r.delivered {
				return errors.New("no deferred result")
			}
			r.delivered = true
			s.say(r, "result", resultText(r.Status))
			return nil
		}
		if r != s.active {
			return errors.New("response no longer active")
		}
		if e.Type == "response.pause" {
			s.finish("paused", "paused")
		} else {
			s.finish("cancelled", "cancelled")
			return s.opt.Control("cancel")
		}
	default:
		return errors.New("unknown event type")
	}
	return nil
}

func playbackReference(ctx context.Context, systemAEC bool) chan []byte {
	render := make(chan []byte, 400)
	if systemAEC {
		go func() { _ = recordSystemLoopback(ctx, render) }()
	}
	return render
}

func (p *processor) enableDenoise() *gtcrnDenoiser {
	dn, err := newGTCRNDenoiser()
	if err == nil {
		p.neuralNS = dn.processBlock
	}
	return dn
}

func (p *processor) micBlock(data []byte, render <-chan []byte, speaking bool) ([]byte, bool, float64) {
	var echo []byte
	select {
	case echo = <-render:
	default:
	}
	var raw, ref [audioHop]int16
	var power float64
	for i := range audioHop {
		raw[i] = int16(binary.LittleEndian.Uint16(data[2*i:]))
		power += float64(raw[i]) * float64(raw[i])
		if len(echo) != 0 {
			ref[i] = int16(binary.LittleEndian.Uint16(echo[2*i:]))
		}
	}
	clean, voice := p.block(raw[:], ref[:], speaking)
	return clean, voice, math.Sqrt(power / audioHop)
}

func (s *session) listen(verifier *voiceprintVerifier) {
	var proc processor
	if s.mic && s.opt.NeuralDenoise {
		defer proc.enableDenoise().close()
	}
	var d detector
	quietBlocks := micQuietBlocks
	if s.audio {
		// Synthesized speech can pause for 900 ms between sentences.
		quietBlocks = 100
	}
	version := &s.version
	type specJob struct {
		pcm    []byte
		cancel context.CancelFunc
		ch     chan voiceResult
	}
	var spec *specJob
	var speech string
	var offset int
	var gate voiceGate
	var pending chan struct{}
	var discarded bool
	discardStream := func() {
		if discarded || offset == 0 || s.opt.control == nil {
			return
		}
		discarded = true
		go func(id string, sent chan struct{}) {
			if sent != nil {
				<-sent
			}
			ctx, cancel := context.WithTimeout(s.ctx, 2*time.Second)
			defer cancel()
			_, _ = s.opt.control.ask(ctx, Turn{Speech: id, DiscardSpeech: true})
		}(speech, pending)
	}
	hint := new(atomic.Int32)
	var preview *atomic.Pointer[string]
	var pin int64
	micBlocks := 0
	cancelSpec := func() {
		if spec != nil {
			spec.cancel()
			spec = nil
		}
	}
	defer cancelSpec()
	for {
		var data []byte
		select {
		case <-s.ctx.Done():
			return
		case data = <-s.blocks:
		}
		clean, voice := data, false
		if s.mic {
			var rms float64
			clean, voice, rms = proc.micBlock(data, s.render, d.turn != nil)
			if s.opt.micMuted != nil && s.opt.micMuted.Load() {
				voice = false
			}
			micBlocks++
			if s.opt.onMic != nil && micBlocks%10 == 0 {
				s.opt.onMic(rms, voice)
			}
		} else {
			var power float64
			for i := range audioHop {
				v := float64(int16(binary.LittleEndian.Uint16(data[2*i:])))
				power += v * v
			}
			voice = power > 160*180*180
		}
		if voice && spec != nil {
			// The old ASR stream may already have committed. Replay the
			// accumulated utterance under a fresh ID on the next append.
			speech, offset = rand.Text(), 0
			hint = new(atomic.Int32)
			cancelSpec()
			if s.opt.control != nil {
				go s.opt.control.warm(s.ctx)
			}
		}
		start, pcm, discard := d.feed(clean, voice, endpointBlocks(quietBlocks, int(hint.Load())))
		if start {
			gate = voiceGate{voiced: speechStartVotes - 1}
			discarded = false
			pending = nil
			speech, offset = rand.Text(), 0
			hint = new(atomic.Int32)
			cancelSpec()
			if s.opt.video != nil {
				s.opt.video.pinSpeechStart()
				s.opt.video.mu.Lock()
				pin = s.opt.video.speechStartAt
				s.opt.video.mu.Unlock()
				preview = new(atomic.Pointer[string])
				go func(dst *atomic.Pointer[string]) {
					instruction := s.opt.previewInstruction()
					dst.Store(&instruction)
				}(preview)
			}
			version.Add(1)
			s.frozen.Store(true)
			select {
			case s.done <- result{status: "speech"}:
			case <-s.ctx.Done():
				return
			}
		}
		if pcm == nil {
			if d.turn == nil {
				continue
			}
			limit := len(d.turn)
			if verifier != nil {
				if voice {
					gate.advance(d.turn, verifier.verify)
				}
				if gate.rejected {
					discardStream()
					continue
				}
				limit = gate.released
			}
			select {
			case <-pending:
				pending = nil
			default:
			}
			// Bound in-flight audio. Final PCM repairs missing or late chunks.
			if s.opt.control != nil && limit-offset >= 8000 && d.quiet < speculateBlocks && pending == nil {
				chunk := Turn{Adaptive: s.mic, Speech: speech, Active: s.busy.Load(), Partial: true, Offset: offset, PCM: append([]byte(nil), d.turn[offset:limit]...)}
				if preview != nil {
					if instruction := preview.Load(); instruction != nil && *instruction != "" {
						chunk.Preview, chunk.PreviewStream, chunk.Pin = *instruction, s.opt.video.id, pin
					}
				}
				target := hint
				offset = limit
				pending = make(chan struct{})
				go func(sent chan struct{}) {
					defer close(sent)
					ctx, cancel := context.WithTimeout(s.ctx, 2*time.Second)
					defer cancel()
					ack, err := s.opt.control.ask(ctx, chunk)
					if err == nil && ack == "HOLD" {
						target.CompareAndSwap(0, -65)
					} else if ack == "OK" {
						target.CompareAndSwap(-65, 0)
					}
				}(pending)
			}
			// Partial ASR can draft actions, but only a verified final may commit intent.
			if verifier != nil {
				continue
			}
			if snap := d.speculate(speculateBlocks); snap != nil && s.opt.control != nil {
				cancelSpec()
				id := version.Load()
				ctx, cancel := context.WithTimeout(s.ctx, 20*time.Second)
				ch := make(chan voiceResult, 1)
				spec = &specJob{pcm: snap, cancel: cancel, ch: ch}
				active := s.busy.Load()
				target := hint
				go func(pcmSnap []byte, id uint64, active bool, sid string) {
					rawIntent, err := s.opt.control.ask(ctx, Turn{Adaptive: s.mic, PCM: pcmSnap, Active: active, Speech: sid})
					var intent, code, transcript string
					if err == nil {
						intent, code, transcript = parseIntentPayload(rawIntent, s.mic)
						if s.mic {
							switch code {
							case "18":
								target.Store(18)
							case "26":
								target.Store(26)
							case "40":
								target.Store(40)
							case "65":
								target.Store(65)
							}
						}
					}
					cancel()
					ch <- voiceResult{intent: intent, transcript: transcript, pcm: pcmSnap, err: err, version: id}
				}(snap, id, active, speech)
			}
			continue
		}
		if discard {
			discardStream()
			cancelSpec()
			if s.opt.video != nil {
				s.opt.video.clearSpeechPin()
			}
			s.frozen.Store(false)
			s.emit("input_audio_buffer.discarded", message{})
			continue
		}
		var vpScore float64
		vpChecked := false
		if verifier != nil {
			vpChecked = true
			ok := gate.finish(pcm, verifier.verify)
			vpScore = math.Round(gate.score*1000) / 1000
			if !ok {
				discardStream()
				cancelSpec()
				if s.opt.video != nil {
					s.opt.video.clearSpeechPin()
				}
				s.frozen.Store(false)
				s.emit("input_audio_buffer.rejected", message{
					"reason":             "voiceprint",
					"verification_error": gate.err != nil,
					"verification_ms":    float64(gate.elapsed.Microseconds()) / 1000,
					"partial_sent":       offset > 0,
					"score":              vpScore,
					"threshold":          verifier.threshold,
				})
				continue
			}
		}
		vadTarget := endpointBlocks(quietBlocks, int(hint.Load())) * 10
		stoppedAt := time.Now()
		s.emit("input_audio_buffer.speech_stopped", message{"duration_ms": len(pcm) / 32, "vad_ms": vadTarget})
		id := version.Load()
		sid := speech
		sent := pending
		readySpec := spec
		spec = nil
		go func(vpChecked bool, vpScore float64) {
			var res voiceResult
			if vpChecked && sent != nil {
				<-sent
			}
			if readySpec != nil {
				select {
				case res = <-readySpec.ch:
				case <-s.ctx.Done():
					return
				}
			} else {
				ctx, cancel := context.WithTimeout(s.ctx, 20*time.Second)
				defer cancel()
				intentStart := time.Now()
				var rawIntent string
				var err error
				if s.opt.control != nil {
					rawIntent, err = s.opt.control.ask(ctx, Turn{PCM: pcm, Active: s.busy.Load(), Speech: sid})
				} else {
					ch, cerr := s.opt.Network.Connect(ctx)
					err = cerr
					if err == nil {
						defer ch.Close()
						rawIntent, err = Ask(ctx, ch, Turn{PCM: pcm, Active: s.busy.Load(), Speech: sid})
					}
				}
				intent, _, transcript := parseIntentPayload(rawIntent, false)
				res = voiceResult{intent, transcript, pcm, err, id, stoppedAt, float64(time.Since(intentStart).Microseconds()) / 1000.0, vadTarget, vpScore, vpChecked}
			}
			if res.stoppedAt.IsZero() {
				res.stoppedAt = stoppedAt
				res.vadTargetMs = vadTarget
				res.intentMs = float64(time.Since(stoppedAt).Microseconds()) / 1000.0
			}
			res.vpChecked = vpChecked
			res.vpScore = vpScore
			if version.Load() != id {
				return
			}
			select {
			case s.voices <- res:
			case <-s.ctx.Done():
			}
		}(vpChecked, vpScore)
	}
}

func parseIntentPayload(raw string, adaptive bool) (intent, code, transcript string) {
	if !strings.Contains(raw, "|") {
		return strings.TrimSpace(raw), "", ""
	}
	var rest string
	intent, rest, _ = strings.Cut(raw, "|")
	intent = strings.TrimSpace(intent)
	if adaptive {
		code, transcript, _ = strings.Cut(rest, "|")
		return intent, strings.TrimSpace(code), strings.TrimSpace(transcript)
	}
	if strings.HasPrefix(rest, "|") {
		return intent, "", strings.TrimSpace(rest[1:])
	}
	code, transcript, _ = strings.Cut(rest, "|")
	return intent, strings.TrimSpace(code), strings.TrimSpace(transcript)
}

type voiceResult struct {
	intent      string
	transcript  string
	pcm         []byte
	err         error
	version     uint64
	stoppedAt   time.Time
	intentMs    float64
	vadTargetMs int
	vpScore     float64
	vpChecked   bool
}

func (s *session) route(v voiceResult) error {
	if v.version != s.version.Load() {
		return nil
	}
	defer s.frozen.Store(false)
	if s.opt.video != nil && (v.err != nil || v.intent != "TASK") {
		s.opt.video.clearSpeechPin()
	}
	if v.err != nil {
		s.finish("paused", "intent unavailable")
		return v.err
	}
	committed := message{
		"intent":     v.intent,
		"transcript": v.transcript,
		"intent_ms":  math.Round(v.intentMs*10) / 10,
		"vad_ms":     v.vadTargetMs,
	}
	if v.vpChecked {
		committed["vp_score"] = v.vpScore
	}
	s.emit("input_audio_buffer.committed", committed)
	e := event{ID: rand.Text(), Type: "response.create"}
	switch v.intent {
	case "BACKCHANNEL", "IGNORE":
		return nil
	case "PAUSE":
		s.finish("paused", "barge_in")
	case "CANCEL":
		s.finish("cancelled", "barge_in")
		return s.opt.Control("cancel")
	case "TASK":
		s.finish("paused", "barge_in")
		s.turnOrigin = v.stoppedAt
		s.lastTranscript = v.transcript
		e.Audio = v.pcm
		return s.handle(e)
	case "RESUME":
		if s.active == nil {
			e.Type = "response.resume"
			return s.handle(e)
		}
	default:
		return errors.New("invalid intent")
	}
	return nil
}

func (o Options) Realtime(parent context.Context, mic, audio, speak bool, in io.Reader, out io.Writer) error {
	if !o.Live || !validName.MatchString(o.Session) || mic && audio || o.Start != "" {
		return errors.New("realtime requires --live --session NAME and one input source")
	}
	var verifier *voiceprintVerifier
	if mic && o.Voiceprint {
		var err error
		verifier, err = newVoiceprintVerifier(o.VoiceprintThreshold)
		if err != nil {
			return errors.New("声纹锁初始化失败，监听未启动。请检查声纹档案和本地模型")
		}
	}
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	if o.Video {
		var err error
		o.video, err = startVideo(ctx, o.Network)
		if err != nil {
			return err
		}
		if o.onVideo != nil {
			o.onVideo(o.video)
		}
	}
	if o.Network.check() == nil {
		o.control = newControlPool(o.Network)
		defer o.control.close()
		// Pre-warm 2 channels so /intent barge-in never blocks behind an active turn.
		go o.control.warm(ctx)
		go o.control.warm(ctx)
	}
	s := session{ctx: ctx, opt: o, mic: mic, audio: audio, speak: speak, blocks: make(chan []byte, 200), done: make(chan result, 8), voices: make(chan voiceResult, 2)}
	var mu sync.Mutex
	seq := 0
	enc := json.NewEncoder(out)
	s.emit = func(kind string, m message) {
		mu.Lock()
		defer mu.Unlock()
		seq++
		m["type"] = kind
		m["event_id"] = rand.Text()
		m["sequence_number"] = seq
		m["ts_ms"] = time.Now().UnixMilli()
		if o.onEvent != nil {
			o.onEvent(m)
		}
		if out != nil && enc.Encode(m) != nil {
			cancel()
		}
	}
	s.emit("session.created", message{"session": o.Session})
	defer func() { cancel(); s.finish("paused", "disconnected") }()
	input := make(chan []byte)
	closed := make(chan error, 2)
	go func() {
		sc := bufio.NewScanner(in)
		sc.Buffer(nil, 128<<10)
		for sc.Scan() {
			select {
			case input <- []byte(sc.Text()):
			case <-ctx.Done():
				return
			}
		}
		closed <- sc.Err()
	}()
	if mic {
		s.render = playbackReference(ctx, o.SystemAEC)
		go func() { closed <- record(ctx, s.blocks) }()
	}
	if o.Video {
		go func() {
			select {
			case err := <-o.video.fail:
				closed <- err
			case <-ctx.Done():
			}
		}()
	}
	if audio || mic {
		go s.listen(verifier)
	}
	for {
		var err error
		select {
		case <-ctx.Done():
			return ctx.Err()
		case err = <-closed:
			return err
		case line := <-input:
			var e event
			if err = json.Unmarshal(line, &e); err == nil {
				if e.Type != "input_audio_buffer.append" && e.Audio != nil {
					err = errors.New("unexpected audio")
				} else {
					err = s.handle(e)
				}
			}
		case v := <-s.voices:
			err = s.route(v)
		case res := <-s.done:
			if res.status == "speech" {
				if s.stopSpeech != nil {
					s.stopSpeech()
				}
				s.emit("input_audio_buffer.speech_started", message{"soft_frozen": s.active != nil})
			} else if s.active != nil && res.id == s.active.ID {
				switch {
				case res.status == "progress":
					s.active.Steps++
					now := time.Now()
					prog := message{"response_id": res.id, "action": res.action, "step": s.active.Steps}
					if s.lastTranscript != "" {
						prog["transcript"] = s.lastTranscript
					}
					if res.step != nil {
						prog["tool"] = res.step.Tool
						if res.step.Window != "" {
							prog["window"] = res.step.Window
						}
						if len(res.step.Points) == 2 {
							prog["points"] = res.step.Points
						}
						prog["capture_ms"] = math.Round(res.step.CaptureMs*10) / 10
						prog["rpc_ms"] = math.Round(res.step.RPCMs*10) / 10
						prog["exec_ms"] = math.Round(res.step.ExecMs*10) / 10
						prog["total_ms"] = math.Round(res.step.TotalMs*10) / 10
						if res.step.SSIMHit {
							prog["ssim_hit"] = true
							prog["ssim_ms"] = math.Round(res.step.SSIMMs*10) / 10
						}
						if res.step.Pipeline {
							prog["pipeline"] = true
						}
					}
					if s.active.Steps == 1 && !s.turnOrigin.IsZero() {
						s.t1Ms = math.Round(float64(now.Sub(s.turnOrigin).Microseconds())/100.0) / 10.0
						prog["t1_ms"] = s.t1Ms
					} else if !s.lastStepAt.IsZero() {
						prog["step_gap_ms"] = math.Round(float64(now.Sub(s.lastStepAt).Microseconds())/100.0) / 10.0
					}
					s.lastStepAt = now
					s.emit("response.progress", prog)
				case errors.Is(res.err, errManual):
					s.finish("refused", res.err.Error())
				case res.err != nil:
					msg := res.err.Error()
					if strings.Contains(msg, "interrupted") || strings.Contains(msg, "user input active") || strings.Contains(msg, "desktop changed") {
						s.finish("paused", msg)
					} else {
						s.finish("failed", msg)
					}
				case res.status == "refused" || res.status == "failed":
					s.finish(res.status, "model_"+res.status)
				case res.status == "model_done":
					s.finish("completed", "model_done")
				default:
					s.finish("incomplete", res.status)
				}
			}
		}
		s.busy.Store(s.active != nil)
		if err != nil {
			s.emit("error", message{"message": fmt.Sprint(err)})
		}
	}
}

package desktop

import (
	"bytes"
	"context"
	"crypto/rand"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	webview2 "github.com/jchv/go-webview2"
	"golang.org/x/sys/windows"
)

//go:embed console.html
var consoleHTML string

const (
	wmDestroy       = 0x0002
	wmClose         = 0x0010
	wmEraseBkgnd    = 0x0014
	wmMouseActivate = 0x0021
	wmSetIcon       = 0x0080
	wmNCHitTest     = 0x0084
	wmNCLButtonDown = 0x00A1
	wmSysCommand    = 0x0112
	wmTimer         = 0x0113
	wmMouseMove     = 0x0200
	wmLButtonDown   = 0x0201
	wmLButtonDblClk = 0x0203
	wmRButtonUp     = 0x0205
	wmDpiChanged    = 0x02E0
	wmTrayCallback  = 0x8000 + 1
	wmQuitApp       = 0x8000 + 2
	scMinimize      = 0xF020
	htTransparent   = ^uintptr(0) // -1
	htCaption       = 2
	maNoActivate    = 3
	swHide          = 0
	swShow          = 5
	swShowNA        = 8
	swRestore       = 9
	swpNoSize       = 0x0001
	swpNoMove       = 0x0002
	swpNoZOrder     = 0x0004
	swpNoActivate   = 0x0010
	swpFrameChanged = 0x0020
	gwlExStyle      = ^uintptr(19) // -20
	wsPopup         = 0x80000000
	wsExTopmost     = 0x00000008
	wsExTransparent = 0x00000020
	wsExToolWindow  = 0x00000080
	wsExLayered     = 0x00080000
	wsExNoActivate  = 0x08000000
	ulwAlpha        = 0x00000002
	acSrcOver       = 0x00
	acSrcAlpha      = 0x01
	wdaExcludeCap   = 0x00000011
	dtLeft          = 0x00000000
	dtCenter        = 0x00000001
	dtVCenter       = 0x00000004
	dtSingleLine    = 0x00000020
	dtEndEllipsis   = 0x00008000
	nimAdd          = 0x00000000
	nimModify       = 0x00000001
	nimDelete       = 0x00000002
	nifMessage      = 0x00000001
	nifIcon         = 0x00000002
	nifTip          = 0x00000004
	mfString        = 0x00000000
	mfSeparator     = 0x00000800
	tpmRightButton  = 0x0002
	tpmReturnCmd    = 0x0100
	menuOpenMain    = 1001
	menuToggleHUD   = 1002
	menuToggleSvc   = 1003
	menuToggleMic   = 1004
	menuClearAnn    = 1005
	menuExitApp     = 1006
	hudAnimTimerID  = 42
	hudAnimTimerMs  = 16 // ~60fps spring & shimmer motion
	hudMaxPillDipW  = 524
	hudIdlePillDipW = 448
	hudPillDipH     = 48
	hudPadDip       = 14
	hudCanvasDipW   = hudMaxPillDipW + hudPadDip*2
	hudCanvasDipH   = hudPillDipH + hudPadDip*2
)

type notifyIconDataW struct {
	CbSize           uint32
	HWnd             uintptr
	UID              uint32
	UFlags           uint32
	UCallbackMessage uint32
	HIcon            uintptr
	SzTip            [128]uint16
	DwState          uint32
	DwStateMask      uint32
	SzInfo           [256]uint16
	UVersion         uint32
	SzInfoTitle      [64]uint16
	DwInfoFlags      uint32
	GuidItem         windows.GUID
	HBalloonIcon     uintptr
}

// UIConfig stores persisted settings editable from the native Main Console.
type UIConfig struct {
	LocalIP       string  `json:"local_ip"`
	GatewayIP     string  `json:"gateway_ip"`
	Port          int     `json:"port"`
	Session       string  `json:"session"`
	Live          bool    `json:"live"`
	Video         bool    `json:"video"`
	Microphone    bool    `json:"microphone"`
	Speak         bool    `json:"speak"`
	KeyboardOnly  bool    `json:"keyboard_only"`
	ShowHUD       bool    `json:"show_hud"`
	NeuralDenoise bool    `json:"neural_denoise"`
	SystemAEC     bool    `json:"system_aec"`
	Voiceprint    bool    `json:"voiceprint"`
	VPThreshold   float64 `json:"vp_threshold"`
}

func detectLocalTailscaleIP() string {
	addrs, err := net.InterfaceAddrs()
	if err != nil {
		return "127.0.0.1"
	}
	tsPrefix := netip.MustParsePrefix("100.64.0.0/10")
	for _, a := range addrs {
		ipNet, ok := a.(*net.IPNet)
		if !ok || ipNet.IP == nil {
			continue
		}
		if addr, ok := netip.AddrFromSlice(ipNet.IP.To4()); ok && tsPrefix.Contains(addr) {
			return addr.String()
		}
	}
	return "127.0.0.1"
}

func uiLogPath() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	dir := filepath.Join(base, "SkyDrift")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return "", err
	}
	return filepath.Join(dir, "skydrift.log"), nil
}

type fileLogger struct {
	mu   sync.Mutex
	path string
}

func (l *fileLogger) write(level, text string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.path == "" {
		return
	}
	if info, err := os.Stat(l.path); err == nil && info.Size() > 5<<20 {
		_ = os.Remove(l.path + ".old")
		_ = os.Rename(l.path, l.path+".old")
	}
	f, err := os.OpenFile(l.path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0600)
	if err != nil {
		return
	}
	defer f.Close()
	lvl := level
	if lvl == "" {
		lvl = "info"
	}
	_, _ = fmt.Fprintf(f, "%s [%s] %s\n", time.Now().Format("2006-01-02 15:04:05.000"), lvl, text)
}

var clientLog fileLogger

func uiConfigPath() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	dir := filepath.Join(base, "SkyDrift")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return "", err
	}
	return filepath.Join(dir, "ui-config.json"), nil
}

func defaultUIConfig(seed Options, mic, speak bool) UIConfig {
	_, vpErr := loadVoiceprint()
	cfg := UIConfig{
		LocalIP:       detectLocalTailscaleIP(),
		GatewayIP:     "127.0.0.1",
		Port:          18935,
		Session:       "local",
		Live:          true,
		Video:         true,
		Microphone:    true,
		Speak:         false,
		KeyboardOnly:  false,
		ShowHUD:       true,
		NeuralDenoise: true,
		SystemAEC:     true,
		Voiceprint:    vpErr == nil,
		VPThreshold:   defaultVPThresh,
	}
	if p, err := uiConfigPath(); err == nil {
		if raw, err := os.ReadFile(p); err == nil {
			raw = bytes.TrimPrefix(raw, []byte{0xEF, 0xBB, 0xBF})
			_ = json.Unmarshal(raw, &cfg)
		}
	}
	if cfg.VPThreshold <= 0.1 || cfg.VPThreshold >= 0.95 {
		cfg.VPThreshold = defaultVPThresh
	}
	if seed.Network.Local != "" && seed.Network.Local != "127.0.0.1" {
		cfg.LocalIP = seed.Network.Local
	}
	if seed.Network.Peer != "" && seed.Network.Peer != "127.0.0.1" {
		cfg.GatewayIP = seed.Network.Peer
	}
	if seed.Network.Port > 0 && seed.Network.Port != 18935 {
		cfg.Port = seed.Network.Port
	}
	if seed.Session != "" {
		cfg.Session = seed.Session
	}
	if seed.Keyboard {
		cfg.KeyboardOnly = true
	}
	if mic {
		cfg.Microphone = true
	}
	if speak {
		cfg.Speak = true
	}
	if cfg.Port <= 0 || cfg.Port > 65535 {
		cfg.Port = 18935
	}
	if cfg.Session == "" {
		cfg.Session = "local"
	}
	if cfg.LocalIP == "" {
		cfg.LocalIP = detectLocalTailscaleIP()
	}
	if cfg.GatewayIP == "" {
		cfg.GatewayIP = "127.0.0.1"
	}
	return cfg
}

func validateUIConfig(cfg UIConfig) error {
	if !validName.MatchString(cfg.Session) {
		return fmt.Errorf("会话名仅允许字母数字下划线和短横线")
	}
	n := Network{Local: cfg.LocalIP, Peer: cfg.GatewayIP, Port: cfg.Port}
	return n.check()
}

func saveUIConfig(cfg UIConfig) error {
	p, err := uiConfigPath()
	if err != nil {
		return err
	}
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(p, data, 0600)
}

type wfSegJSON struct {
	Name string  `json:"name"`
	Cls  string  `json:"cls"`
	Ms   float64 `json:"ms"`
}

type wfRowJSON struct {
	ID         int         `json:"id"`
	TS         string      `json:"ts"`
	Kind       string      `json:"kind"`
	Label      string      `json:"label"`
	Segs       []wfSegJSON `json:"segs"`
	Total      float64     `json:"total"`
	Transcript string      `json:"transcript,omitempty"`
	Action     string      `json:"action,omitempty"`
	Intent     string      `json:"intent,omitempty"`
	Window     string      `json:"window,omitempty"`
	Tags       []string    `json:"tags,omitempty"`
	T1Ms       float64     `json:"t1Ms,omitempty"`
	VPScore    float64     `json:"vpScore,omitempty"`
}

type logEntryJSON struct {
	TS    string `json:"ts"`
	Level string `json:"level"`
	Text  string `json:"text"`
}

type statePayload struct {
	Running     bool           `json:"running"`
	Muted       bool           `json:"muted"`
	Phase       string         `json:"phase"`
	StatusText  string         `json:"statusText"`
	Intent      string         `json:"intent"`
	Steps       int            `json:"steps"`
	T1Ms        float64        `json:"t1Ms"`
	T2Ms        float64        `json:"t2Ms"`
	SSIMHits    int            `json:"ssimHits"`
	SSIMTotal   int            `json:"ssimTotal"`
	VPEnrolled  bool           `json:"vpEnrolled"`
	VPUpdatedAt string         `json:"vpUpdatedAt"`
	VPEnrolling bool           `json:"vpEnrolling"`
	Cfg         UIConfig       `json:"cfg"`
	Waterfall   []wfRowJSON    `json:"waterfall"`
	Logs        []logEntryJSON `json:"logs"`
}

type hitBox struct {
	id   string
	rect winRect
}

type uiSnapshot struct {
	running     bool
	phase       string
	statusText  string
	accentColor rgbaColor
	activeID    string
	intent      string
	steps       int
	t1Ms        float64
	t2Ms        float64
	vadMs       float64
	intentMs    float64
	ssimHits    int
	ssimTotal   int
	rms         float64
	voiced      bool
	rawBars     [10]float64
	barIdx      int
	muted       bool
	cfg         UIConfig
	vpEnrolled  bool
	vpUpdatedAt string
	vpEnrolling bool
	hudHover    string
	wfSeq       int
	waterfall   []wfRowJSON
	logs        []logEntryJSON
}

type uiState struct {
	mu sync.Mutex
	uiSnapshot
	onChange func()
}

func newUIState(cfg UIConfig) *uiState {
	enrolled, updated := false, ""
	if p, err := loadVoiceprint(); err == nil && p != nil {
		enrolled = true
		updated = p.UpdatedAt
	}
	return &uiState{
		uiSnapshot: uiSnapshot{
			phase:       "STOPPED",
			statusText:  "未启动 · 请确认配置或点击启动服务",
			accentColor: colRGB(136, 150, 168),
			intent:      "IDLE",
			cfg:         cfg,
			vpEnrolled:  enrolled,
			vpUpdatedAt: updated,
		},
	}
}

func (s *uiState) snapshotPayload() statePayload {
	s.mu.Lock()
	defer s.mu.Unlock()
	return statePayload{
		Running:     s.running,
		Muted:       s.muted,
		Phase:       s.phase,
		StatusText:  s.statusText,
		Intent:      s.intent,
		Steps:       s.steps,
		T1Ms:        s.t1Ms,
		T2Ms:        s.t2Ms,
		SSIMHits:    s.ssimHits,
		SSIMTotal:   s.ssimTotal,
		VPEnrolled:  s.vpEnrolled,
		VPUpdatedAt: s.vpUpdatedAt,
		VPEnrolling: s.vpEnrolling,
		Cfg:         s.cfg,
		Waterfall:   append([]wfRowJSON(nil), s.waterfall...),
		Logs:        append([]logEntryJSON(nil), s.logs...),
	}
}

func numField(m map[string]any, key string) float64 {
	switch v := m[key].(type) {
	case float64:
		return v
	case int:
		return float64(v)
	case int64:
		return float64(v)
	}
	return 0
}

func (s *uiState) recordMic(rms float64, voiced bool) {
	s.mu.Lock()
	s.rms = rms
	s.voiced = voiced
	s.rawBars[s.barIdx] = math.Min(1.0, rms/1100.0)
	s.barIdx = (s.barIdx + 1) % len(s.rawBars)
	s.mu.Unlock()
}

func (s *uiState) pushLogLocked(level, text string) {
	s.logs = append([]logEntryJSON{{TS: time.Now().Format("15:04:05"), Level: level, Text: text}}, s.logs...)
	if len(s.logs) > 200 {
		s.logs = s.logs[:200]
	}
	go clientLog.write(level, text)
}

func (s *uiState) pushBarLocked(row wfRowJSON) {
	s.wfSeq++
	row.ID = s.wfSeq
	if row.TS == "" {
		row.TS = time.Now().Format("15:04:05.000")
	}
	s.waterfall = append([]wfRowJSON{row}, s.waterfall...)
	if len(s.waterfall) > 32 {
		s.waterfall = s.waterfall[:32]
	}
}

func (s *uiState) applyEvent(m map[string]any) {
	kind, _ := m["type"].(string)
	s.mu.Lock()
	switch kind {
	case "session.created":
		s.phase = "IDLE"
		s.accentColor = colRGB(16, 232, 164)
		s.statusText = "已连接 · 实时监听语音与文字指令"
		s.pushLogLocked("ok", "会话已就绪 ("+s.cfg.Session+")")
	case "input_audio_buffer.speech_started":
		s.phase = "SPEAKING"
		s.accentColor = colRGB(16, 232, 164)
		s.statusText = "正在聆听…（后台预编码视觉帧）"
		s.pushLogLocked("ok", "检测到语音输入")
	case "input_audio_buffer.discarded":
		s.phase = "IDLE"
		s.accentColor = colRGB(16, 232, 164)
		s.statusText = "短杂音已忽略"
	case "input_audio_buffer.rejected":
		score := numField(m, "score")
		thresh := numField(m, "threshold")
		s.phase = "IDLE"
		s.accentColor = colRGB(245, 166, 35)
		ms := numField(m, "verification_ms")
		s.statusText = fmt.Sprintf("声纹未通过 (%.2f < %.2f)", score, thresh)
		if m["verification_error"] == true {
			s.phase = "ERROR"
			s.statusText = "声纹校验异常"
		}
		if m["partial_sent"] == true {
			s.statusText += "，已尝试上传通过校验的片段，本句不执行"
		} else {
			s.statusText += "，本句音频未上传"
		}
		s.pushBarLocked(wfRowJSON{
			Kind:       "rejected",
			Label:      fmt.Sprintf("声纹拦截 · %.2f", score),
			Intent:     "REJECTED",
			Transcript: s.statusText,
			VPScore:    score,
			Tags:       []string{"VP-BLOCK"},
			Segs: []wfSegJSON{
				{Name: "Voiceprint", Cls: "s-cap", Ms: ms},
			},
			Total: ms,
		})
		s.pushLogLocked("warn", s.statusText)
	case "input_audio_buffer.speech_stopped":
		dur := numField(m, "duration_ms")
		s.vadMs = numField(m, "vad_ms")
		s.phase = "ROUTING"
		s.accentColor = colRGB(167, 139, 250)
		s.statusText = fmt.Sprintf("语音结束 %.0fms · 判定意图中", dur)
	case "input_audio_buffer.committed":
		intent, _ := m["intent"].(string)
		transcript, _ := m["transcript"].(string)
		vpScore := numField(m, "vp_score")
		s.intent = intent
		s.intentMs = numField(m, "intent_ms")
		if v := numField(m, "vad_ms"); v > 0 {
			s.vadMs = v
		}
		if intent == "TASK" {
			s.phase = "ACTING"
			s.accentColor = colRGB(56, 189, 248)
			if transcript != "" {
				s.statusText = "TASK · " + transcript
			} else {
				s.statusText = "意图 TASK · 生成桌面动作中"
			}
		} else {
			s.phase = "IDLE"
			s.accentColor = colRGB(16, 232, 164)
			s.statusText = "意图 " + intent
		}
		var tags []string
		if vpScore > 0 {
			tags = append(tags, fmt.Sprintf("VP %.2f", vpScore))
		}
		s.pushBarLocked(wfRowJSON{
			Kind:       "intent",
			Label:      "Intent · " + intent,
			Intent:     intent,
			Transcript: transcript,
			VPScore:    vpScore,
			Tags:       tags,
			Segs: []wfSegJSON{
				{Name: "VAD", Cls: "s-vad", Ms: s.vadMs},
				{Name: "Intent RPC", Cls: "s-intent", Ms: s.intentMs},
			},
			Total: s.vadMs + s.intentMs,
		})
		asrNote := ""
		if transcript != "" {
			asrNote = fmt.Sprintf("  ASR=%q", transcript)
		}
		vpNote := ""
		if vpScore > 0 {
			vpNote = fmt.Sprintf("  VP=%.2f", vpScore)
		}
		s.pushLogLocked("vio", fmt.Sprintf("意图=%s%s%s  VAD=%.0fms  Intent=%.0fms", intent, asrNote, vpNote, s.vadMs, s.intentMs))
	case "response.created":
		if r, ok := m["response"].(*response); ok && r != nil {
			s.activeID = r.ID
			tr, _ := m["transcript"].(string)
			if tr != "" {
				s.pushLogLocked("act", fmt.Sprintf("任务已创建 id=%s ASR=%q", r.ID, tr))
			} else {
				s.pushLogLocked("act", "任务已创建 id="+r.ID)
			}
		}
		s.steps = 0
		s.phase = "ACTING"
		s.accentColor = colRGB(56, 189, 248)
		s.statusText = "正在执行任务…"
	case "response.progress":
		step := int(numField(m, "step"))
		s.steps = step
		act, _ := m["action"].(string)
		tool, _ := m["tool"].(string)
		winName, _ := m["window"].(string)
		transcript, _ := m["transcript"].(string)
		capMs := numField(m, "capture_ms")
		rpcMs := numField(m, "rpc_ms")
		execMs := numField(m, "exec_ms")
		totMs := numField(m, "total_ms")
		t1Val := numField(m, "t1_ms")
		if t1Val > 0 {
			s.t1Ms = t1Val
		}
		ssimHit, _ := m["ssim_hit"].(bool)
		pipeHit, _ := m["pipeline"].(bool)
		if step == 1 {
			s.ssimTotal++
			if ssimHit {
				s.ssimHits++
			}
		}
		s.statusText = fmt.Sprintf("#%d %s", step, act)
		var tags []string
		tag := ""
		if ssimHit {
			tags = append(tags, "SSIM")
			tag += " [SSIM]"
		}
		if pipeHit {
			tags = append(tags, "PIPE")
			tag += " [PIPE]"
		}
		if winName != "" {
			tag += " win=" + winName
		}
		s.pushBarLocked(wfRowJSON{
			Kind:       "action",
			Label:      fmt.Sprintf("#%d %s", step, tool),
			Transcript: transcript,
			Action:     act,
			Window:     winName,
			Tags:       tags,
			T1Ms:       t1Val,
			Segs: []wfSegJSON{
				{Name: "Capture/SSIM", Cls: "s-cap", Ms: capMs},
				{Name: "VLM RPC", Cls: "s-rpc", Ms: rpcMs},
				{Name: "Execute", Cls: "s-exec", Ms: execMs},
			},
			Total: totMs,
		})
		s.pushLogLocked("act", fmt.Sprintf("#%d %s  Cap=%.0fms RPC=%.0fms Exec=%.0fms%s", step, act, capMs, rpcMs, execMs, tag))
	case "response.done":
		s.activeID = ""
		if t2 := numField(m, "t2_ms"); t2 > 0 {
			s.t2Ms = t2
		}
		status, reason := "done", ""
		if r, ok := m["response"].(*response); ok && r != nil {
			status = r.Status
			reason = r.Reason
		}
		switch status {
		case "completed":
			s.phase = "DONE"
			s.accentColor = colRGB(16, 232, 164)
			s.statusText = fmt.Sprintf("模型报告完成 · %d 步 · %.0fms", s.steps, s.t2Ms)
			s.pushLogLocked("ok", fmt.Sprintf("完成 %d 步 · T2=%.0fms", s.steps, s.t2Ms))
		case "refused", "failed", "cancelled":
			s.phase = strings.ToUpper(status)
			s.accentColor = colRGB(245, 166, 35)
			if status == "failed" {
				s.phase = "ERROR"
				s.accentColor = colRGB(255, 84, 104)
			}
			s.statusText = resultText(status) + " · " + reason
			s.pushLogLocked("warn", s.statusText)
		case "paused":
			s.phase = "PAUSED"
			s.accentColor = colRGB(245, 166, 35)
			s.statusText = "已暂停 · " + reason
			s.pushLogLocked("warn", fmt.Sprintf("暂停 reason=%s", reason))
		default:
			s.phase = "ERROR"
			s.accentColor = colRGB(255, 84, 104)
			s.statusText = status + " · " + reason
			s.pushLogLocked("err", fmt.Sprintf("结束 status=%s reason=%s", status, reason))
		}
	case "error":
		msg, _ := m["message"].(string)
		s.phase = "ERROR"
		s.accentColor = colRGB(255, 84, 104)
		s.statusText = "错误: " + msg
		s.pushLogLocked("err", msg)
	}
	cb := s.onChange
	s.mu.Unlock()
	if cb != nil {
		cb()
	}
}

type fontSet struct {
	bold, main, small uintptr
}

func newHUDFonts(dpi int32) fontSet {
	return fontSet{
		bold:  makeFont(13, dpi, 700, "Microsoft YaHei UI"),
		main:  makeFont(12, dpi, 400, "Microsoft YaHei UI"),
		small: makeFont(11, dpi, 600, "Microsoft YaHei UI"),
	}
}

func (f *fontSet) close() {
	for _, h := range []uintptr{f.bold, f.main, f.small} {
		if h != 0 {
			pDeleteObject.Call(h)
		}
	}
}

// hudAnimator maintains 60fps spring-physics state for the Dynamic Island HUD.
type hudAnimator struct {
	phaseT      float64
	pillW       float64
	smoothBars  [10]float64
	pulseRadius float64
}

type desktopApp struct {
	rootCtx    context.Context
	rootCancel context.CancelFunc
	state      *uiState
	muted      atomic.Bool
	quitting   atomic.Bool

	svcMu     sync.Mutex
	svcCancel context.CancelFunc
	svcPipe   *io.PipeWriter

	wv           webview2.WebView
	mainHwnd     uintptr
	origMainProc uintptr
	hudHwnd      uintptr
	hudDPI       int32
	hudFonts     fontSet
	hudButtons   []hitBox
	anim         hudAnimator

	iconOn  uintptr
	iconOff uintptr
	trayOn  bool
}

var (
	globalAppMu     sync.Mutex
	globalApp       *desktopApp
	hudClickThrough atomic.Int32
	hudStyleMu      sync.Mutex
)

// withHUDClickThrough makes the floating HUD completely transparent to mouse
// hit-testing and UI Automation ElementFromPoint during synthetic AI pointer
// actions without hiding or flickering the overlay.
func withHUDClickThrough(fn func() error) error {
	globalAppMu.Lock()
	var hwnd uintptr
	if globalApp != nil {
		hwnd = globalApp.hudHwnd
	}
	globalAppMu.Unlock()

	if hwnd == 0 {
		return fn()
	}

	hudStyleMu.Lock()
	depth := hudClickThrough.Add(1)
	var prevStyle uintptr
	if depth == 1 {
		prevStyle, _, _ = pGetWindowLongPtrW.Call(hwnd, gwlExStyle)
		if prevStyle&wsExTransparent == 0 {
			pSetWindowLongPtrW.Call(hwnd, gwlExStyle, prevStyle|wsExTransparent)
			pSetWindowPos.Call(hwnd, 0, 0, 0, 0, 0, swpNoMove|swpNoSize|swpNoZOrder|swpNoActivate|swpFrameChanged)
		}
	}
	hudStyleMu.Unlock()

	defer func() {
		hudStyleMu.Lock()
		if hudClickThrough.Add(-1) == 0 {
			cur, _, _ := pGetWindowLongPtrW.Call(hwnd, gwlExStyle)
			if cur&wsExTransparent != 0 {
				pSetWindowLongPtrW.Call(hwnd, gwlExStyle, cur&^wsExTransparent)
				pSetWindowPos.Call(hwnd, 0, 0, 0, 0, 0, swpNoMove|swpNoSize|swpNoZOrder|swpNoActivate|swpFrameChanged)
			}
		}
		hudStyleMu.Unlock()
	}()

	return fn()
}

func (a *desktopApp) pushStateToWeb() {
	if a.wv == nil || a.quitting.Load() {
		return
	}
	data, err := json.Marshal(a.state.snapshotPayload())
	if err != nil {
		return
	}
	js := "window.skySync && window.skySync(" + string(data) + ");"
	a.wv.Dispatch(func() {
		if !a.quitting.Load() && a.wv != nil {
			a.wv.Eval(js)
		}
	})
}

func (a *desktopApp) pushMicToWeb(rms float64, voiced bool, enrollmentMs int) {
	if a.wv == nil || a.quitting.Load() {
		return
	}
	vis, _, _ := pIsWindowVisible.Call(a.mainHwnd)
	if vis == 0 {
		return
	}
	js := fmt.Sprintf("window.skyMic && window.skyMic(%.1f, %v, %d);", rms, voiced, enrollmentMs)
	a.wv.Dispatch(func() {
		if !a.quitting.Load() && a.wv != nil {
			a.wv.Eval(js)
		}
	})
}

func (a *desktopApp) startService(cfg UIConfig) error {
	a.state.mu.Lock()
	enrolling := a.state.vpEnrolling
	a.state.mu.Unlock()
	if enrolling {
		return fmt.Errorf("请等待声纹录制完成")
	}
	if err := validateUIConfig(cfg); err != nil {
		a.state.applyEvent(map[string]any{"type": "error", "message": err.Error()})
		return err
	}
	_ = saveUIConfig(cfg)
	a.stopService()

	a.svcMu.Lock()
	svcCtx, svcCancel := context.WithCancel(a.rootCtx)
	pr, pw := io.Pipe()
	a.svcCancel = svcCancel
	a.svcPipe = pw
	a.svcMu.Unlock()

	a.state.mu.Lock()
	a.state.cfg = cfg
	a.state.running = true
	a.state.phase = "CONNECTING"
	a.state.accentColor = colRGB(245, 166, 35)
	msg := fmt.Sprintf("正在连接 %s:%d …", cfg.GatewayIP, cfg.Port)
	a.state.statusText = msg
	a.state.pushLogLocked("warn", msg)
	a.state.mu.Unlock()
	a.pushStateToWeb()
	a.updateTrayIcon(true)
	if cfg.ShowHUD {
		a.setHUDVisible(true)
	}

	opt := Options{
		Network:             Network{Local: cfg.LocalIP, Peer: cfg.GatewayIP, Port: cfg.Port},
		Session:             cfg.Session,
		Live:                cfg.Live,
		Video:               cfg.Video,
		Keyboard:            cfg.KeyboardOnly,
		NeuralDenoise:       cfg.NeuralDenoise,
		SystemAEC:           cfg.SystemAEC,
		Voiceprint:          cfg.Voiceprint,
		VoiceprintThreshold: cfg.VPThreshold,
		Steps:               60,
		micMuted:            &a.muted,
		onMic: func(rms float64, voiced bool) {
			a.state.recordMic(rms, voiced)
			a.pushMicToWeb(rms, voiced, -1)
		},
		onEvent: a.state.applyEvent,
	}

	go func() {
		err := opt.Realtime(svcCtx, cfg.Microphone, false, cfg.Speak, pr, nil)
		_ = pr.Close()
		a.svcMu.Lock()
		isCurrent := a.svcPipe == pw
		if isCurrent {
			a.svcCancel = nil
			a.svcPipe = nil
		}
		a.svcMu.Unlock()
		if !isCurrent {
			return
		}
		a.state.mu.Lock()
		a.state.running = false
		a.state.activeID = ""
		if err != nil && svcCtx.Err() == nil {
			a.state.phase = "ERROR"
			a.state.accentColor = colRGB(255, 84, 104)
			a.state.statusText = "连接断开: " + err.Error()
			a.state.pushLogLocked("err", "服务停止: "+err.Error())
		} else {
			a.state.phase = "STOPPED"
			a.state.accentColor = colRGB(136, 150, 168)
			a.state.statusText = "服务已停止"
			a.state.pushLogLocked("", "服务已停止")
		}
		a.state.mu.Unlock()
		a.pushStateToWeb()
		a.updateTrayIcon(false)
	}()
	return nil
}

func (a *desktopApp) stopService() {
	a.svcMu.Lock()
	cancel := a.svcCancel
	pw := a.svcPipe
	a.svcCancel = nil
	a.svcPipe = nil
	a.svcMu.Unlock()
	if cancel != nil {
		cancel()
	}
	if pw != nil {
		_ = pw.Close()
	}
	a.state.mu.Lock()
	wasRunning := a.state.running
	if wasRunning {
		a.state.running = false
		a.state.activeID = ""
		a.state.phase = "STOPPED"
		a.state.accentColor = colRGB(136, 150, 168)
		a.state.statusText = "服务已停止"
		a.state.pushLogLocked("", "已手动停止服务")
	}
	a.state.mu.Unlock()
	if wasRunning {
		_ = clearAnnotations()
		a.pushStateToWeb()
		a.updateTrayIcon(false)
	}
}

func (a *desktopApp) sendJSONL(v map[string]any) error {
	a.svcMu.Lock()
	pw := a.svcPipe
	a.svcMu.Unlock()
	if pw == nil {
		return fmt.Errorf("请先点击「启动服务」")
	}
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	_, err = pw.Write(append(data, '\n'))
	return err
}

func (a *desktopApp) enrollVoiceprint() {
	a.state.mu.Lock()
	if a.state.vpEnrolling {
		a.state.mu.Unlock()
		return
	}
	wasRunning := a.state.running
	cfg := a.state.cfg
	a.state.vpEnrolling = true
	a.state.statusText = "正在校准环境噪声，请保持安静…"
	a.state.pushLogLocked("vio", "开始录制声纹（4秒）…")
	a.state.mu.Unlock()
	a.pushStateToWeb()

	if wasRunning {
		a.stopService()
	}

	// WebView bindings run on the UI thread. Keep it free for the calibration cue.
	go func() {
		if wasRunning {
			time.Sleep(150 * time.Millisecond)
		}
		msg := a.captureVoiceprint(cfg)
		if a.quitting.Load() {
			return
		}
		a.wv.Dispatch(func() {
			if a.quitting.Load() {
				return
			}
			a.state.mu.Lock()
			a.state.vpEnrolling = false
			cfg := a.state.cfg
			if msg != "" {
				a.state.statusText = msg
			}
			a.state.mu.Unlock()
			a.pushStateToWeb()
			encoded, _ := json.Marshal(msg)
			a.wv.Eval("window.skyEnrollmentDone(" + string(encoded) + ");")
			if wasRunning && msg == "" {
				_ = a.startService(cfg)
			}
		})
	}()
}

func (a *desktopApp) captureVoiceprint(cfg UIConfig) string {
	var proc processor
	if cfg.NeuralDenoise {
		defer proc.enableDenoise().close()
	}
	ctx, cancel := context.WithTimeout(a.rootCtx, 7*time.Second)
	defer cancel()
	render := playbackReference(ctx, cfg.SystemAEC)
	blocks := make(chan []byte, 450)
	errCh := make(chan error, 1)
	go func() { errCh <- record(ctx, blocks) }()

	var d detector
	var activeSamples int
	const enrollmentBytes = 4 * fbankSampleRate * 2
	cleanPCM := make([]byte, 0, enrollmentBytes)
	for len(cleanPCM) < enrollmentBytes {
		select {
		case blk := <-blocks:
			clean, voice, rms := proc.micBlock(blk, render, d.turn != nil)
			if proc.blocks < noiseWarmupBlocks {
				continue
			}
			if proc.blocks > noiseWarmupBlocks {
				d.feed(clean, voice, micQuietBlocks)
				cleanPCM = append(cleanPCM, clean...)
				if voice {
					activeSamples += audioHop
				}
			}
			if proc.blocks%10 == 0 {
				a.state.recordMic(rms, voice)
				a.pushMicToWeb(rms, voice, len(cleanPCM)/32)
			}
		case err := <-errCh:
			return "麦克风录制失败: " + err.Error()
		case <-ctx.Done():
			return "录制中断，未保存声纹"
		}
	}
	cancel()

	if activeSamples < 12000 || len(cleanPCM) < minEnrollBytes {
		return "音量过低或未检测到人声，请靠近麦克风重试"
	}
	mid := (len(cleanPCM) / 4) * 2
	clips := [][]byte{cleanPCM}
	if mid >= minEnrollBytes && len(cleanPCM)-mid >= minEnrollBytes {
		clips = append(clips, cleanPCM[:mid], cleanPCM[mid:])
	}
	prof, err := enrollVoiceprintFromPCM(clips)
	if err != nil {
		return "声纹提取失败: " + err.Error()
	}

	cfg.Voiceprint = true
	if cfg.VPThreshold <= 0.1 || cfg.VPThreshold >= 0.95 {
		cfg.VPThreshold = defaultVPThresh
	}
	_ = saveUIConfig(cfg)
	a.state.mu.Lock()
	a.state.cfg = cfg
	a.state.vpEnrolled = true
	a.state.vpUpdatedAt = prof.UpdatedAt
	a.state.statusText = "声纹已录入并启用声纹锁"
	a.state.pushLogLocked("ok", fmt.Sprintf("声纹录入成功（%d 段融合，时间 %s），已自动开启声纹锁", prof.Samples, prof.UpdatedAt))
	a.state.mu.Unlock()
	return ""
}

func (a *desktopApp) clearVoiceprintProfile() string {
	if err := clearVoiceprint(); err != nil {
		return err.Error()
	}
	a.state.mu.Lock()
	wasRunning := a.state.running
	cfg := a.state.cfg
	cfg.Voiceprint = false
	a.state.cfg = cfg
	a.state.vpEnrolled = false
	a.state.vpUpdatedAt = ""
	a.state.pushLogLocked("info", "已清除本地声纹并关闭声纹锁")
	a.state.mu.Unlock()
	_ = saveUIConfig(cfg)
	a.pushStateToWeb()
	if wasRunning {
		_ = a.startService(cfg)
	}
	return ""
}

func (a *desktopApp) sendTextCommand(text string) error {
	text = strings.TrimSpace(text)
	if text == "" {
		return nil
	}
	if err := a.sendJSONL(map[string]any{
		"type":     "response.create",
		"event_id": rand.Text(),
		"response": map[string]any{"input": text, "reply": "immediate"},
	}); err != nil {
		return err
	}
	a.state.mu.Lock()
	a.state.pushLogLocked("act", "发送文字指令: "+text)
	a.state.mu.Unlock()
	a.pushStateToWeb()
	return nil
}

func (a *desktopApp) stopActiveTask(source string) {
	a.state.mu.Lock()
	id := a.state.activeID
	running := a.state.running
	a.state.mu.Unlock()
	if id != "" {
		a.state.mu.Lock()
		a.state.statusText = "正在中止任务…"
		a.state.pushLogLocked("warn", fmt.Sprintf("[%s] 点击停止：中止当前任务 %s", source, id))
		a.state.mu.Unlock()
		a.pushStateToWeb()
		if err := a.sendJSONL(map[string]any{
			"type":        "response.cancel",
			"event_id":    rand.Text(),
			"response_id": id,
		}); err != nil {
			a.state.mu.Lock()
			a.state.pushLogLocked("err", fmt.Sprintf("[%s] 中止任务失败，直接停止服务: %v", source, err))
			a.state.mu.Unlock()
			a.stopService()
		}
		return
	}
	if running {
		a.state.mu.Lock()
		a.state.pushLogLocked("warn", fmt.Sprintf("[%s] 点击停止：关闭当前服务连接", source))
		a.state.mu.Unlock()
		a.stopService()
		return
	}
	a.state.mu.Lock()
	a.state.pushLogLocked("", fmt.Sprintf("[%s] 当前无运行中的任务或服务", source))
	a.state.mu.Unlock()
	a.pushStateToWeb()
}

func (a *desktopApp) toggleMic() {
	next := !a.muted.Load()
	a.muted.Store(next)
	a.state.mu.Lock()
	a.state.muted = next
	if a.state.running {
		if next {
			a.state.statusText = "麦克风已静音"
		} else {
			a.state.statusText = "已连接 · 实时监听语音与文字指令"
		}
	}
	a.state.mu.Unlock()
	a.pushStateToWeb()
}

func (a *desktopApp) setMainVisible(show bool) {
	if a.mainHwnd == 0 {
		return
	}
	if show {
		pShowWindow.Call(a.mainHwnd, swRestore)
		pSetForegroundWindow.Call(a.mainHwnd)
	} else {
		pShowWindow.Call(a.mainHwnd, swHide)
	}
}

func (a *desktopApp) setHUDVisible(show bool) {
	if a.hudHwnd == 0 {
		return
	}
	a.state.mu.Lock()
	a.state.cfg.ShowHUD = show
	cfg := a.state.cfg
	a.state.mu.Unlock()
	_ = saveUIConfig(cfg)
	if show {
		pShowWindow.Call(a.hudHwnd, swShowNA)
		a.renderHUD()
		pSetWindowDisplayAffinity.Call(a.hudHwnd, wdaExcludeCap)
	} else {
		pShowWindow.Call(a.hudHwnd, swHide)
	}
	a.pushStateToWeb()
}

func (a *desktopApp) initTray() {
	if a.mainHwnd == 0 {
		return
	}
	var nid notifyIconDataW
	nid.CbSize = uint32(unsafe.Sizeof(nid))
	nid.HWnd = a.mainHwnd
	nid.UID = 1
	nid.UFlags = nifMessage | nifIcon | nifTip
	nid.UCallbackMessage = wmTrayCallback
	nid.HIcon = a.iconOff
	tip, _ := syscall.UTF16FromString("SkyDrift - 未启动")
	copy(nid.SzTip[:], tip)
	pShellNotifyIconW.Call(nimAdd, uintptr(unsafe.Pointer(&nid)))
	a.trayOn = true
}

func (a *desktopApp) updateTrayIcon(running bool) {
	if !a.trayOn || a.mainHwnd == 0 {
		return
	}
	var nid notifyIconDataW
	nid.CbSize = uint32(unsafe.Sizeof(nid))
	nid.HWnd = a.mainHwnd
	nid.UID = 1
	nid.UFlags = nifIcon | nifTip
	text := "SkyDrift - 未启动"
	nid.HIcon = a.iconOff
	if running {
		text = "SkyDrift - 运行中"
		nid.HIcon = a.iconOn
	}
	tip, _ := syscall.UTF16FromString(text)
	copy(nid.SzTip[:], tip)
	pShellNotifyIconW.Call(nimModify, uintptr(unsafe.Pointer(&nid)))
}

func (a *desktopApp) removeTray() {
	if !a.trayOn || a.mainHwnd == 0 {
		return
	}
	var nid notifyIconDataW
	nid.CbSize = uint32(unsafe.Sizeof(nid))
	nid.HWnd = a.mainHwnd
	nid.UID = 1
	pShellNotifyIconW.Call(nimDelete, uintptr(unsafe.Pointer(&nid)))
	a.trayOn = false
}

func (a *desktopApp) showTrayMenu() {
	menu, _, _ := pCreatePopupMenu.Call()
	if menu == 0 {
		return
	}
	defer pDestroyMenu.Call(menu)
	addItem := func(id uintptr, label string) {
		u, _ := syscall.UTF16PtrFromString(label)
		pAppendMenuW.Call(menu, mfString, id, uintptr(unsafe.Pointer(u)))
	}
	a.state.mu.Lock()
	running := a.state.running
	showHUD := a.state.cfg.ShowHUD
	muted := a.state.muted
	cfg := a.state.cfg
	a.state.mu.Unlock()

	addItem(menuOpenMain, "打开控制台")
	if showHUD {
		addItem(menuToggleHUD, "隐藏顶部悬浮窗")
	} else {
		addItem(menuToggleHUD, "显示顶部悬浮窗")
	}
	if running {
		addItem(menuToggleSvc, "停止服务")
	} else {
		addItem(menuToggleSvc, "启动服务")
	}
	if muted {
		addItem(menuToggleMic, "取消麦克风静音")
	} else {
		addItem(menuToggleMic, "静音麦克风")
	}
	if annotationCount() > 0 {
		addItem(menuClearAnn, "清除屏幕标注")
	}
	pAppendMenuW.Call(menu, mfSeparator, 0, 0)
	addItem(menuExitApp, "退出 SkyDrift")

	var pt winPoint
	pGetCursorPos.Call(uintptr(unsafe.Pointer(&pt)))
	pSetForegroundWindow.Call(a.mainHwnd)
	cmd, _, _ := pTrackPopupMenu.Call(menu, tpmRightButton|tpmReturnCmd, uintptr(pt.X), uintptr(pt.Y), 0, a.mainHwnd, 0)
	switch cmd {
	case menuOpenMain:
		a.setMainVisible(true)
	case menuToggleHUD:
		a.setHUDVisible(!showHUD)
	case menuToggleSvc:
		if running {
			a.stopService()
		} else {
			_ = a.startService(cfg)
		}
	case menuToggleMic:
		a.toggleMic()
	case menuClearAnn:
		_ = clearAnnotations()
	case menuExitApp:
		a.quit()
	}
}

func (a *desktopApp) quit() {
	if !a.quitting.CompareAndSwap(false, true) {
		return
	}
	a.stopService()
	closeAnnotations()
	a.removeTray()
	a.rootCancel()
	if a.mainHwnd != 0 {
		pKillTimer.Call(a.mainHwnd, hudAnimTimerID)
	}
	if a.hudHwnd != 0 {
		pDestroyWindow.Call(a.hudHwnd)
		a.hudHwnd = 0
	}
	if a.wv != nil {
		a.wv.Terminate()
	}
}

// renderHUD draws the 60fps spring-animated Dynamic Island floating capsule.
func (a *desktopApp) renderHUD() {
	if a.hudHwnd == 0 {
		return
	}
	vis, _, _ := pIsWindowVisible.Call(a.hudHwnd)
	if vis == 0 {
		return
	}

	a.state.mu.Lock()
	snap := a.state.uiSnapshot
	a.state.mu.Unlock()

	// Advance spring & harmonic animations (~60fps)
	a.anim.phaseT += 0.045
	targetW := float64(hudIdlePillDipW)
	if snap.phase == "SPEAKING" || snap.phase == "ACTING" || snap.phase == "ROUTING" {
		targetW = float64(hudMaxPillDipW)
	}
	if a.anim.pillW < 100 {
		a.anim.pillW = targetW
	}
	a.anim.pillW += (targetW - a.anim.pillW) * 0.16

	activeMotion := snap.phase == "SPEAKING" || snap.phase == "ACTING" || snap.phase == "ROUTING"
	if activeMotion {
		a.anim.pulseRadius += 0.32
		if a.anim.pulseRadius > 14.0 {
			a.anim.pulseRadius = 4.5
		}
	} else {
		a.anim.pulseRadius = 5.5 + math.Sin(a.anim.phaseT*0.7)*1.2
	}

	for i := range len(a.anim.smoothBars) {
		tgt := 0.06
		if snap.running && !snap.muted {
			raw := snap.rawBars[(snap.barIdx+i)%len(snap.rawBars)]
			idleWave := 0.10 + 0.07*math.Sin(a.anim.phaseT*1.6+float64(i)*0.65)
			tgt = math.Max(idleWave, raw)
		}
		a.anim.smoothBars[i] += (tgt - a.anim.smoothBars[i]) * 0.24
	}

	d := a.hudDPI
	s := func(v int32) int32 { return dip(v, d) }
	sf := func(v float64) float64 { return v * float64(d) / 96.0 }

	totalW := int(s(hudCanvasDipW))
	totalH := int(s(hudCanvasDipH))
	screenDC, _, _ := pGetDC.Call(0)
	defer pReleaseDC.Call(0, screenDC)
	cv := newDIBCanvas(screenDC, totalW, totalH)
	if cv == nil {
		return
	}
	defer cv.close()

	pillW := int32(math.Round(a.anim.pillW))
	leftDip := (hudCanvasDipW - pillW) / 2
	topDip := int32(hudPadDip)
	rightDip := leftDip + pillW
	botDip := topDip + hudPillDipH

	pill := dipRect(leftDip, topDip, rightDip, botDip, d)
	cv.clear(colRGBA(0, 0, 0, 0))

	// Avionics Obsidian capsule body + crisp hairline
	cv.roundRect(pill, sf(25), colRGB(11, 15, 21), colRGB(46, 58, 74), sf(1.15))

	// Traveling specular shimmer along the border when routing or acting
	if activeMotion {
		sweepNorm := math.Mod(a.anim.phaseT*0.28, 1.4) - 0.2
		sweepX := float64(pill.Left) + sweepNorm*float64(pill.Right-pill.Left)
		shimmerCol := snap.accentColor
		shimmerCol.A = 210
		cv.roundRectShimmer(pill, sf(25), sf(1.6), sweepX, sf(95), shimmerCol)
	}

	// Animated pulsing sonar halo + crisp status core
	cx := float64(s(leftDip + 24))
	cy := float64(s(topDip + 25))
	if activeMotion {
		alpha := uint8(math.Max(0, (1.0-(a.anim.pulseRadius-4.5)/9.5)*160))
		ringCol := snap.accentColor
		ringCol.A = alpha
		cv.ring(cx, cy, sf(a.anim.pulseRadius), sf(1.5), ringCol)
	} else {
		glow := snap.accentColor
		glow.A = 60
		cv.circle(cx, cy, sf(9.5), glow)
	}
	cv.circle(cx, cy, sf(5.0), snap.accentColor)

	// Brand + live status text (adapts dynamically to morphed pill width)
	eqStartDip := rightDip - 200
	cv.drawText(a.hudFonts.bold, "SkyDrift", dipRect(leftDip+38, topDip+8, leftDip+102, topDip+40, d), colRGB(242, 244, 247), dtLeft|dtVCenter|dtSingleLine)
	line := snap.statusText
	if snap.t1Ms > 0 && (snap.phase == "DONE" || snap.phase == "IDLE") {
		line = fmt.Sprintf("T1 %.0fms · %s", snap.t1Ms, snap.statusText)
	}
	cv.drawText(a.hudFonts.main, line, dipRect(leftDip+106, topDip+8, eqStartDip-8, topDip+40, d), colRGB(168, 182, 200), dtLeft|dtVCenter|dtSingleLine|dtEndEllipsis)

	// 10-bar 60fps spring-smoothed harmonic waveform
	for i := range 10 {
		v := a.anim.smoothBars[i]
		dist := math.Abs(float64(i)-4.5) / 4.5
		env := 0.55 + 0.45*math.Cos(dist*math.Pi*0.5)
		bh := max(int32(3), int32(math.Round(v*22*env)))
		bx := eqStartDip + int32(i)*5
		barCol := colRGB(72, 84, 100)
		if snap.running && !snap.muted {
			barCol = snap.accentColor
			if !snap.voiced && snap.phase == "IDLE" {
				barCol.A = 145
			}
		}
		cv.roundRect(dipRect(bx, topDip+24-bh/2, bx+3, topDip+24+(bh+1)/2, d), sf(1.5), barCol, colRGBA(0, 0, 0, 0), 0)
	}

	// Pure icon circular buttons (28x28 DIP, zero text, never steal focus)
	var btns []hitBox
	sc := float64(d) / 96.0
	drawIconBtn := func(id string, l int32, fill, brd rgbaColor, drawGlyph func(cx, cy float64)) {
		rect := dipRect(l, topDip+10, l+28, topDip+38, d)
		if snap.hudHover == id {
			fill = colRGB(min(255, fill.R+24), min(255, fill.G+24), min(255, fill.B+24))
			brd = colRGB(min(255, brd.R+40), min(255, brd.G+40), min(255, brd.B+40))
		}
		cv.roundRect(rect, sf(14), fill, brd, sf(1))
		cxBtn := float64(rect.Left+rect.Right) / 2.0
		cyBtn := float64(rect.Top+rect.Bottom) / 2.0
		drawGlyph(cxBtn, cyBtn)
		btns = append(btns, hitBox{id: id, rect: rect})
	}

	btnX := rightDip - 142
	micBg, micFg, micBrd := colRGB(14, 52, 42), colRGB(16, 232, 164), colRGB(24, 96, 74)
	if snap.muted {
		micBg, micFg, micBrd = colRGB(28, 35, 46), colRGB(148, 163, 184), colRGB(52, 64, 80)
	}
	drawIconBtn("hud_mic", btnX, micBg, micBrd, func(cx, cy float64) {
		cv.drawMicIcon(cx, cy, sc, snap.muted, micFg)
	})
	drawIconBtn("hud_stop", btnX+34, colRGB(62, 22, 32), colRGB(110, 42, 56), func(cx, cy float64) {
		cv.drawStopIcon(cx, cy, sc, colRGB(255, 118, 134))
	})
	drawIconBtn("hud_main", btnX+68, colRGB(22, 34, 48), colRGB(46, 68, 92), func(cx, cy float64) {
		cv.drawGridIcon(cx, cy, sc, colRGB(147, 197, 253))
	})
	drawIconBtn("hud_hide", btnX+102, colRGB(22, 28, 38), colRGB(44, 54, 68), func(cx, cy float64) {
		cv.drawHideIcon(cx, cy, sc, colRGB(148, 163, 184))
	})
	a.hudButtons = btns

	cv.finalizeLayeredMask(pill, sf(24), 242)

	ptSrc := winPoint{0, 0}
	sz := winSize{int32(totalW), int32(totalH)}
	blend := blendFunction{BlendOp: acSrcOver, SourceConstantAlpha: 255, AlphaFormat: acSrcAlpha}
	pUpdateLayeredWindow.Call(
		a.hudHwnd, screenDC, 0, uintptr(unsafe.Pointer(&sz)),
		cv.dc, uintptr(unsafe.Pointer(&ptSrc)), 0,
		uintptr(unsafe.Pointer(&blend)), ulwAlpha,
	)
}

func hitTestBoxes(boxes []hitBox, x, y int32) string {
	for _, b := range boxes {
		if x >= b.rect.Left && x <= b.rect.Right && y >= b.rect.Top && y <= b.rect.Bottom {
			return b.id
		}
	}
	return ""
}

func mainSubclassProc(hwnd uintptr, msg uint32, wParam, lParam uintptr) uintptr {
	globalAppMu.Lock()
	a := globalApp
	globalAppMu.Unlock()
	if a == nil {
		r, _, _ := pDefWindowProcW.Call(hwnd, uintptr(msg), wParam, lParam)
		return r
	}
	switch msg {
	case wmTimer:
		if wParam == hudAnimTimerID {
			a.renderHUD()
			return 0
		}
	case wmSysCommand:
		if (wParam & 0xFFF0) == scMinimize {
			a.setMainVisible(false)
			return 0
		}
	case wmClose:
		if !a.quitting.Load() {
			a.setMainVisible(false)
			return 0
		}
	case wmTrayCallback:
		switch uint32(lParam) {
		case wmLButtonDown, wmLButtonDblClk:
			a.setMainVisible(true)
		case wmRButtonUp:
			a.showTrayMenu()
		}
		return 0
	case wmQuitApp:
		a.quit()
		return 0
	}
	r, _, _ := pCallWindowProcW.Call(a.origMainProc, hwnd, uintptr(msg), wParam, lParam)
	return r
}

func hudWndProc(hwnd uintptr, msg uint32, wParam, lParam uintptr) uintptr {
	globalAppMu.Lock()
	a := globalApp
	globalAppMu.Unlock()
	if a == nil {
		r, _, _ := pDefWindowProcW.Call(hwnd, uintptr(msg), wParam, lParam)
		return r
	}
	switch msg {
	case wmNCHitTest:
		if hudClickThrough.Load() > 0 {
			return htTransparent
		}
	case wmMouseActivate:
		return maNoActivate
	case wmEraseBkgnd:
		return 1
	case wmDpiChanged:
		newDPI := int32(wParam & 0xFFFF)
		if newDPI >= 96 && newDPI != a.hudDPI {
			a.hudDPI = newDPI
			a.hudFonts.close()
			a.hudFonts = newHUDFonts(newDPI)
			w := dip(hudCanvasDipW, newDPI)
			h := dip(hudCanvasDipH, newDPI)
			pSetWindowPos.Call(hwnd, 0, 0, 0, uintptr(w), uintptr(h), swpNoMove|swpNoZOrder|swpNoActivate)
			a.renderHUD()
		}
		return 0
	case wmMouseMove:
		x := int32(int16(lParam & 0xFFFF))
		y := int32(int16((lParam >> 16) & 0xFFFF))
		id := hitTestBoxes(a.hudButtons, x, y)
		a.state.mu.Lock()
		a.state.hudHover = id
		a.state.mu.Unlock()
		return 0
	case wmLButtonDown:
		if hudClickThrough.Load() > 0 {
			return 0
		}
		x := int32(int16(lParam & 0xFFFF))
		y := int32(int16((lParam >> 16) & 0xFFFF))
		switch hitTestBoxes(a.hudButtons, x, y) {
		case "hud_mic":
			a.toggleMic()
		case "hud_stop":
			go a.stopActiveTask("hud")
		case "hud_main":
			a.setMainVisible(true)
		case "hud_hide":
			a.setHUDVisible(false)
		default:
			pReleaseCapture.Call()
			pSendMessageW.Call(hwnd, wmNCLButtonDown, htCaption, 0)
		}
		return 0
	}
	r, _, _ := pDefWindowProcW.Call(hwnd, uintptr(msg), wParam, lParam)
	return r
}

// ServeDesktopApp launches the redesigned native Windows Control Center
// (embedded WebView2 with Windows 11 dark chrome), System Tray icon, and
// 60fps spring-animated Dynamic Island Floating HUD.
func (o Options) ServeDesktopApp(parent context.Context, mic, speak, autoStart bool) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	enablePerMonitorDPI()

	ctx, cancel := context.WithCancel(parent)
	defer cancel()

	cfg := defaultUIConfig(o, mic, speak)
	cacheDir, _ := os.UserCacheDir()
	dataPath := filepath.Join(cacheDir, "SkyDrift", "webview2")

	// go-webview2 takes raw physical pixels, so scale desired DIPs by monitor DPI.
	sysDPI := windowDPI(0)
	screenW, _, _ := pGetSystemMetrics.Call(0)
	screenH, _, _ := pGetSystemMetrics.Call(1)
	initW := min(int32(screenW)*90/100, dip(1120, sysDPI))
	initH := min(int32(screenH)*88/100, dip(720, sysDPI))

	wv := webview2.NewWithOptions(webview2.WebViewOptions{
		Debug:     false,
		AutoFocus: true,
		DataPath:  dataPath,
		WindowOptions: webview2.WindowOptions{
			Title:  "SkyDrift",
			Width:  uint(initW),
			Height: uint(initH),
			Center: true,
		},
	})
	if wv == nil {
		return fmt.Errorf("Edge WebView2 Runtime unavailable")
	}
	defer wv.Destroy()
	wv.SetSize(int(dip(880, sysDPI)), int(dip(580, sysDPI)), webview2.HintMin)

	app := &desktopApp{
		rootCtx:    ctx,
		rootCancel: cancel,
		state:      newUIState(cfg),
		wv:         wv,
		mainHwnd:   uintptr(wv.Window()),
		iconOn:     createTrayIcon(true),
		iconOff:    createTrayIcon(false),
	}
	app.state.onChange = app.pushStateToWeb

	defer func() {
		app.stopService()
		app.removeTray()
		if app.hudHwnd != 0 {
			pDestroyWindow.Call(app.hudHwnd)
		}
		if app.iconOn != 0 {
			pDestroyIcon.Call(app.iconOn)
		}
		if app.iconOff != 0 {
			pDestroyIcon.Call(app.iconOff)
		}
		app.hudFonts.close()
	}()

	globalAppMu.Lock()
	globalApp = app
	globalAppMu.Unlock()
	defer func() {
		globalAppMu.Lock()
		globalApp = nil
		globalAppMu.Unlock()
	}()

	enableDarkTitleBar(app.mainHwnd)
	// Exclude the main console from screen capture so the VLM never sees or clicks SkyDrift's own UI buttons.
	pSetWindowDisplayAffinity.Call(app.mainHwnd, wdaExcludeCap)
	if logPath, err := uiLogPath(); err == nil {
		clientLog.mu.Lock()
		clientLog.path = logPath
		clientLog.mu.Unlock()
		app.state.mu.Lock()
		app.state.pushLogLocked("", "日志文件: "+logPath)
		app.state.mu.Unlock()
	}
	pSendMessageW.Call(app.mainHwnd, wmSetIcon, 0, app.iconOn)
	pSendMessageW.Call(app.mainHwnd, wmSetIcon, 1, app.iconOn)

	// Subclass main window to handle minimize/close to tray, tray clicks, and 60fps HUD timer.
	const gwlpWndProc = ^uintptr(3) // -4
	subProc := syscall.NewCallback(mainSubclassProc)
	app.origMainProc, _, _ = pSetWindowLongPtrW.Call(app.mainHwnd, gwlpWndProc, subProc)
	app.initTray()

	// Create 60fps Top Floating Dynamic Island HUD (never steals focus, capture-excluded).
	hInst, _, _ := pGetModuleHandleW.Call(0)
	cursorArrow, _, _ := pLoadCursorW.Call(0, 32512)
	hudClass, _ := syscall.UTF16PtrFromString("SkyDriftDynamicIsland")
	hudTitle, _ := syscall.UTF16PtrFromString("SkyDrift HUD")
	wcHUD := winWndClassEx{
		CbSize:        uint32(unsafe.Sizeof(winWndClassEx{})),
		LpfnWndProc:   syscall.NewCallback(hudWndProc),
		HInstance:     hInst,
		HCursor:       cursorArrow,
		LpszClassName: hudClass,
	}
	pRegisterClassExW.Call(uintptr(unsafe.Pointer(&wcHUD)))

	hudW := dip(hudCanvasDipW, sysDPI)
	hudH := dip(hudCanvasDipH, sysDPI)
	hudX := max(int32(10), (int32(screenW)-hudW)/2)
	hudY := dip(8, sysDPI)
	hudHwnd, _, _ := pCreateWindowExW.Call(
		wsExTopmost|wsExToolWindow|wsExLayered|wsExNoActivate,
		uintptr(unsafe.Pointer(hudClass)),
		uintptr(unsafe.Pointer(hudTitle)),
		wsPopup,
		uintptr(hudX), uintptr(hudY), uintptr(hudW), uintptr(hudH),
		0, 0, hInst, 0,
	)
	if hudHwnd != 0 {
		app.hudHwnd = hudHwnd
		app.hudDPI = windowDPI(hudHwnd)
		app.hudFonts = newHUDFonts(app.hudDPI)
		pSetWindowDisplayAffinity.Call(hudHwnd, wdaExcludeCap)
		if cfg.ShowHUD {
			pShowWindow.Call(hudHwnd, swShowNA)
			app.renderHUD()
			// Re-apply capture exclusion after initial layered surface commit.
			pSetWindowDisplayAffinity.Call(hudHwnd, wdaExcludeCap)
		}
	}
	pSetTimer.Call(app.mainHwnd, hudAnimTimerID, hudAnimTimerMs, 0)

	// Bind Go <-> WebView2 RPC methods.
	_ = wv.Bind("goGetState", func() statePayload { return app.state.snapshotPayload() })
	_ = wv.Bind("goDetectIP", func() string { return detectLocalTailscaleIP() })
	_ = wv.Bind("goSaveConfig", func(c UIConfig) string {
		if err := validateUIConfig(c); err != nil {
			return err.Error()
		}
		app.state.mu.Lock()
		if app.state.vpEnrolling {
			app.state.mu.Unlock()
			return "请等待声纹录制完成"
		}
		restart := app.state.running && (app.state.cfg.Voiceprint != c.Voiceprint || app.state.cfg.VPThreshold != c.VPThreshold)
		app.state.mu.Unlock()
		if restart {
			return "修改声纹锁请使用「保存并重启服务」"
		}
		if err := saveUIConfig(c); err != nil {
			return err.Error()
		}
		app.state.mu.Lock()
		app.state.cfg = c
		app.state.mu.Unlock()
		app.pushStateToWeb()
		return ""
	})
	_ = wv.Bind("goSaveAndStart", func(c UIConfig) string {
		if err := app.startService(c); err != nil {
			return err.Error()
		}
		return ""
	})
	_ = wv.Bind("goStopService", func() { app.stopService() })
	_ = wv.Bind("goToggleHUD", func() {
		app.state.mu.Lock()
		cur := app.state.cfg.ShowHUD
		app.state.mu.Unlock()
		app.setHUDVisible(!cur)
	})
	_ = wv.Bind("goSetHUD", func(show bool) { app.setHUDVisible(show) })
	_ = wv.Bind("goMinimizeToTray", func() { app.setMainVisible(false) })
	_ = wv.Bind("goToggleMic", func() { app.toggleMic() })
	_ = wv.Bind("goStopTask", func() { go app.stopActiveTask("console") })
	_ = wv.Bind("goSendCommand", func(text string) string {
		if err := app.sendTextCommand(text); err != nil {
			return err.Error()
		}
		return ""
	})
	_ = wv.Bind("goClearLogs", func() {
		app.state.mu.Lock()
		app.state.waterfall = nil
		app.state.logs = nil
		app.state.mu.Unlock()
		app.pushStateToWeb()
	})
	_ = wv.Bind("goEnrollVoiceprint", app.enrollVoiceprint)
	_ = wv.Bind("goClearVoiceprint", func() string { return app.clearVoiceprintProfile() })

	wv.SetHtml(consoleHTML)

	if autoStart || cfg.GatewayIP != "127.0.0.1" {
		go func() {
			time.Sleep(200 * time.Millisecond)
			_ = app.startService(cfg)
		}()
	}

	go func() {
		<-ctx.Done()
		if app.mainHwnd != 0 && !app.quitting.Load() {
			pPostMessageW.Call(app.mainHwnd, wmQuitApp, 0, 0)
		}
	}()

	wv.Run()
	return nil
}

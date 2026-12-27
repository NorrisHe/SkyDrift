package desktop

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net"
	"net/netip"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

const (
	wmDestroy       = 0x0002
	wmSize          = 0x0005
	wmPaint         = 0x000F
	wmClose         = 0x0010
	wmEraseBkgnd    = 0x0014
	wmMouseActivate = 0x0021
	wmNCLButtonDown = 0x00A1
	wmSetFont       = 0x0030
	wmCommand       = 0x0111
	wmSysCommand    = 0x0112
	wmTimer         = 0x0113
	wmCtlColorEdit  = 0x0133
	wmMouseMove     = 0x0200
	wmLButtonDown   = 0x0201
	wmLButtonDblClk = 0x0203
	wmRButtonUp     = 0x0205
	wmDpiChanged    = 0x02E0
	wmTrayCallback  = 0x8000 + 1
	wmQuitApp       = 0x8000 + 2
	scMinimize      = 0xF020
	htCaption       = 2
	maNoActivate    = 3
	swHide          = 0
	swShow          = 5
	swShowNA        = 8
	swRestore       = 9
	swpNoActivate   = 0x0010
	swpNoZOrder     = 0x0004
	swpNoMove       = 0x0002
	wsOverlappedWin = 0x00CF0000
	wsCaption       = 0x00C00000
	wsSysMenu       = 0x00080000
	wsMinimizeBox   = 0x00020000
	wsPopup         = 0x80000000
	wsChild         = 0x40000000
	wsVisible       = 0x10000000
	wsTabStop       = 0x00010000
	esAutoHScroll   = 0x0080
	wsExTopmost     = 0x00000008
	wsExToolWindow  = 0x00000080
	wsExLayered     = 0x00080000
	wsExNoActivate  = 0x08000000
	ulwAlpha        = 0x00000002
	acSrcOver       = 0x00
	acSrcAlpha      = 0x01
	wdaExcludeCap   = 0x00000011
	dtLeft          = 0x00000000
	dtCenter        = 0x00000001
	dtRight         = 0x00000002
	dtVCenter       = 0x00000004
	dtSingleLine    = 0x00000020
	dtEndEllipsis   = 0x00008000
	srcCopy         = 0x00CC0020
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
	menuExitApp     = 1005
	appTimerID      = 1
	appTimerMs      = 40
	mainWinDipW     = 960
	mainWinDipH     = 640
	hudPillDipW     = 580
	hudPillDipH     = 52
	hudPadDip       = 12
	hudTotalDipW    = hudPillDipW + hudPadDip*2
	hudTotalDipH    = hudPillDipH + hudPadDip*2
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

// UIConfig stores persisted settings editable from the native Main Window.
type UIConfig struct {
	LocalIP      string `json:"local_ip"`
	GatewayIP    string `json:"gateway_ip"`
	Port         int    `json:"port"`
	Session      string `json:"session"`
	Live         bool   `json:"live"`
	Video        bool   `json:"video"`
	Microphone   bool   `json:"microphone"`
	Speak        bool   `json:"speak"`
	KeyboardOnly bool   `json:"keyboard_only"`
	ShowHUD      bool   `json:"show_hud"`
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
	cfg := UIConfig{
		LocalIP:      detectLocalTailscaleIP(),
		GatewayIP:    "127.0.0.1",
		Port:         18935,
		Session:      "local",
		Live:         true,
		Video:        true,
		Microphone:   true,
		Speak:        true,
		KeyboardOnly: false,
		ShowHUD:      true,
	}
	if p, err := uiConfigPath(); err == nil {
		if raw, err := os.ReadFile(p); err == nil {
			_ = json.Unmarshal(raw, &cfg)
		}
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

type wfSeg struct {
	ms    float64
	color rgbaColor
}

type wfBar struct {
	label string
	segs  []wfSeg
	total float64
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
	bars        [8]float64
	barIdx      int
	muted       bool
	cfg         UIConfig
	mainHover   string
	hudHover    string
	dirtyMain   bool
	dirtyHUD    bool
	waterfall   []wfBar
	logs        []string
}

type uiState struct {
	mu sync.Mutex
	uiSnapshot
}

func newUIState(cfg UIConfig) *uiState {
	return &uiState{
		uiSnapshot: uiSnapshot{
			phase:       "STOPPED",
			statusText:  "未启动 · 请确认配置后点击启动",
			accentColor: colRGB(148, 163, 184),
			intent:      "IDLE",
			cfg:         cfg,
			dirtyMain:   true,
			dirtyHUD:    true,
		},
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
	s.bars[s.barIdx] = math.Min(1.0, rms/1200.0)
	s.barIdx = (s.barIdx + 1) % len(s.bars)
	s.dirtyHUD = true
	s.mu.Unlock()
}

func (s *uiState) pushLogLocked(line string) {
	s.logs = append([]string{time.Now().Format("15:04:05") + "  " + line}, s.logs...)
	if len(s.logs) > 40 {
		s.logs = s.logs[:40]
	}
}

func (s *uiState) pushBarLocked(b wfBar) {
	s.waterfall = append([]wfBar{b}, s.waterfall...)
	if len(s.waterfall) > 16 {
		s.waterfall = s.waterfall[:16]
	}
}

func (s *uiState) applyEvent(m map[string]any) {
	kind, _ := m["type"].(string)
	s.mu.Lock()
	defer s.mu.Unlock()
	s.dirtyMain = true
	s.dirtyHUD = true
	switch kind {
	case "session.created":
		s.phase = "IDLE"
		s.accentColor = colRGB(94, 234, 212)
		s.statusText = "已连接 · 等待语音或文字指令"
		s.pushLogLocked("会话已就绪 (" + s.cfg.Session + ")")
	case "input_audio_buffer.speech_started":
		s.phase = "SPEAKING"
		s.accentColor = colRGB(52, 211, 153)
		s.statusText = "正在聆听…（后台预编码画面）"
		s.pushLogLocked("检测到语音输入")
	case "input_audio_buffer.discarded":
		s.phase = "IDLE"
		s.accentColor = colRGB(94, 234, 212)
		s.statusText = "短杂音已忽略"
	case "input_audio_buffer.speech_stopped":
		dur := numField(m, "duration_ms")
		s.vadMs = numField(m, "vad_ms")
		s.phase = "ROUTING"
		s.accentColor = colRGB(167, 139, 250)
		s.statusText = fmt.Sprintf("语音结束 %.0fms · 识别意图中", dur)
	case "input_audio_buffer.committed":
		intent, _ := m["intent"].(string)
		s.intent = intent
		s.intentMs = numField(m, "intent_ms")
		if v := numField(m, "vad_ms"); v > 0 {
			s.vadMs = v
		}
		if intent == "TASK" {
			s.phase = "ACTING"
			s.accentColor = colRGB(56, 189, 248)
			s.statusText = "意图 TASK · 生成动作中"
		} else {
			s.phase = "IDLE"
			s.accentColor = colRGB(94, 234, 212)
			s.statusText = "意图 " + intent
		}
		s.pushBarLocked(wfBar{
			label: "Intent · " + intent,
			segs: []wfSeg{
				{ms: s.vadMs, color: colRGB(100, 116, 139)},
				{ms: s.intentMs, color: colRGB(167, 139, 250)},
			},
			total: s.vadMs + s.intentMs,
		})
		s.pushLogLocked(fmt.Sprintf("意图=%s  VAD=%.0fms  Intent=%.0fms", intent, s.vadMs, s.intentMs))
	case "response.created":
		if r, ok := m["response"].(*response); ok && r != nil {
			s.activeID = r.ID
		}
		s.steps = 0
		s.phase = "ACTING"
		s.accentColor = colRGB(56, 189, 248)
		s.statusText = "任务执行中…"
	case "response.progress":
		step := int(numField(m, "step"))
		s.steps = step
		act, _ := m["action"].(string)
		tool, _ := m["tool"].(string)
		capMs := numField(m, "capture_ms")
		rpcMs := numField(m, "rpc_ms")
		execMs := numField(m, "exec_ms")
		totMs := numField(m, "total_ms")
		if t1 := numField(m, "t1_ms"); t1 > 0 {
			s.t1Ms = t1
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
		tag := ""
		if ssimHit {
			tag += " [SSIM]"
		}
		if pipeHit {
			tag += " [PIPE]"
		}
		s.pushBarLocked(wfBar{
			label: fmt.Sprintf("#%d %s", step, tool),
			segs: []wfSeg{
				{ms: capMs, color: colRGB(251, 191, 36)},
				{ms: rpcMs, color: colRGB(56, 189, 248)},
				{ms: execMs, color: colRGB(52, 211, 153)},
			},
			total: totMs,
		})
		s.pushLogLocked(fmt.Sprintf("#%d %s  RPC=%.0fms Exec=%.0fms%s", step, act, rpcMs, execMs, tag))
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
			s.accentColor = colRGB(52, 211, 153)
			s.statusText = fmt.Sprintf("完成 · %d 步 · %.0fms", s.steps, s.t2Ms)
		case "paused", "cancelled":
			s.phase = "PAUSED"
			s.accentColor = colRGB(251, 191, 36)
			s.statusText = "已暂停 · " + reason
		default:
			s.phase = "ERROR"
			s.accentColor = colRGB(248, 113, 113)
			s.statusText = status + " · " + reason
		}
		s.pushLogLocked(fmt.Sprintf("结束 status=%s reason=%s T2=%.0fms", status, reason, s.t2Ms))
	case "error":
		msg, _ := m["message"].(string)
		s.phase = "ERROR"
		s.accentColor = colRGB(248, 113, 113)
		s.statusText = "错误: " + msg
		s.pushLogLocked("错误: " + msg)
	}
}

type desktopApp struct {
	rootCtx    context.Context
	rootCancel context.CancelFunc
	state      *uiState
	muted      atomic.Bool

	svcMu     sync.Mutex
	svcCancel context.CancelFunc
	svcPipe   *io.PipeWriter

	mainHwnd uintptr
	hudHwnd  uintptr
	mainDPI  int32
	hudDPI   int32

	edLocalIP   uintptr
	edGatewayIP uintptr
	edPort      uintptr
	edSession   uintptr
	edCommand   uintptr
	editBrush   uintptr

	iconOn  uintptr
	iconOff uintptr
	trayOn  bool

	mainFonts fontSet
	hudFonts  fontSet

	mainButtons []hitBox
	hudButtons  []hitBox
}

type fontSet struct {
	title, bold, main, small, mono uintptr
}

func newFontSet(dpi int32) fontSet {
	return fontSet{
		title: makeFont(18, dpi, 700, "Microsoft YaHei UI"),
		bold:  makeFont(13, dpi, 700, "Microsoft YaHei UI"),
		main:  makeFont(13, dpi, 400, "Microsoft YaHei UI"),
		small: makeFont(11, dpi, 500, "Microsoft YaHei UI"),
		mono:  makeFont(11, dpi, 400, "Consolas"),
	}
}

func (f *fontSet) close() {
	for _, h := range []uintptr{f.title, f.bold, f.main, f.small, f.mono} {
		if h != 0 {
			pDeleteObject.Call(h)
		}
	}
}

var (
	globalAppMu sync.Mutex
	globalApp   *desktopApp
)

func getWindowTextStr(hwnd uintptr) string {
	var buf [256]uint16
	n, _, _ := pGetWindowTextW.Call(hwnd, uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	return strings.TrimSpace(syscall.UTF16ToString(buf[:n]))
}

func setWindowTextStr(hwnd uintptr, s string) {
	u, _ := syscall.UTF16PtrFromString(s)
	pSetWindowTextW.Call(hwnd, uintptr(unsafe.Pointer(u)))
}

func (a *desktopApp) readConfigFromEdits() (UIConfig, error) {
	a.state.mu.Lock()
	cfg := a.state.cfg
	a.state.mu.Unlock()
	if a.edLocalIP != 0 {
		cfg.LocalIP = getWindowTextStr(a.edLocalIP)
	}
	if a.edGatewayIP != 0 {
		cfg.GatewayIP = getWindowTextStr(a.edGatewayIP)
	}
	if a.edPort != 0 {
		p, err := strconv.Atoi(getWindowTextStr(a.edPort))
		if err != nil || p < 1 || p > 65535 {
			return cfg, fmt.Errorf("端口必须是 1-65535")
		}
		cfg.Port = p
	}
	if a.edSession != 0 {
		s := getWindowTextStr(a.edSession)
		if !validName.MatchString(s) {
			return cfg, fmt.Errorf("会话名仅允许字母数字下划线和短横线")
		}
		cfg.Session = s
	}
	netCfg := Network{Local: cfg.LocalIP, Peer: cfg.GatewayIP, Port: cfg.Port}
	if err := netCfg.check(); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func (a *desktopApp) startService() {
	cfg, err := a.readConfigFromEdits()
	if err != nil {
		a.state.applyEvent(map[string]any{"type": "error", "message": err.Error()})
		return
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
	a.state.accentColor = colRGB(251, 191, 36)
	sText := fmt.Sprintf("正在连接 %s:%d …", cfg.GatewayIP, cfg.Port)
	a.state.statusText = sText
	a.state.pushLogLocked(sText)
	a.state.dirtyMain = true
	a.state.dirtyHUD = true
	a.state.mu.Unlock()
	a.updateTrayIcon(true)
	if cfg.ShowHUD {
		a.setHUDVisible(true)
	}

	opt := Options{
		Network:  Network{Local: cfg.LocalIP, Peer: cfg.GatewayIP, Port: cfg.Port},
		Session:  cfg.Session,
		Live:     cfg.Live,
		Video:    cfg.Video,
		Keyboard: cfg.KeyboardOnly,
		Steps:    12,
		micMuted: &a.muted,
		onMic:    a.state.recordMic,
		onEvent:  a.state.applyEvent,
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
			a.state.accentColor = colRGB(248, 113, 113)
			a.state.statusText = "连接断开: " + err.Error()
			a.state.pushLogLocked("服务停止: " + err.Error())
		} else {
			a.state.phase = "STOPPED"
			a.state.accentColor = colRGB(148, 163, 184)
			a.state.statusText = "服务已停止"
			a.state.pushLogLocked("服务已停止")
		}
		a.state.dirtyMain = true
		a.state.dirtyHUD = true
		a.state.mu.Unlock()
		a.updateTrayIcon(false)
	}()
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
	if a.state.running {
		a.state.running = false
		a.state.activeID = ""
		a.state.phase = "STOPPED"
		a.state.accentColor = colRGB(148, 163, 184)
		a.state.statusText = "服务已停止"
		a.state.pushLogLocked("已手动停止服务")
		a.state.dirtyMain = true
		a.state.dirtyHUD = true
	}
	a.state.mu.Unlock()
	a.updateTrayIcon(false)
}

func (a *desktopApp) sendJSONL(v map[string]any) {
	a.svcMu.Lock()
	pw := a.svcPipe
	a.svcMu.Unlock()
	if pw == nil {
		a.state.applyEvent(map[string]any{"type": "error", "message": "请先点击「启动服务」"})
		return
	}
	data, err := json.Marshal(v)
	if err != nil {
		return
	}
	_, _ = pw.Write(append(data, '\n'))
}

func (a *desktopApp) sendTextCommand(text string) {
	text = strings.TrimSpace(text)
	if text == "" {
		return
	}
	a.state.mu.Lock()
	a.state.pushLogLocked("发送文字指令: " + text)
	a.state.dirtyMain = true
	a.state.mu.Unlock()
	a.sendJSONL(map[string]any{
		"type":     "response.create",
		"event_id": rand.Text(),
		"response": map[string]any{"input": text, "reply": "immediate"},
	})
}

func (a *desktopApp) stopActiveTask() {
	a.state.mu.Lock()
	id := a.state.activeID
	a.state.mu.Unlock()
	if id != "" {
		a.sendJSONL(map[string]any{
			"type":        "response.pause",
			"event_id":    rand.Text(),
			"response_id": id,
		})
	}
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
			a.state.statusText = "已连接 · 等待语音或文字指令"
		}
	}
	a.state.dirtyMain = true
	a.state.dirtyHUD = true
	a.state.mu.Unlock()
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
	a.state.dirtyMain = true
	a.state.dirtyHUD = true
	a.state.mu.Unlock()
	if show {
		pShowWindow.Call(a.hudHwnd, swShowNA)
		a.renderHUD()
	} else {
		pShowWindow.Call(a.hudHwnd, swHide)
	}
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
	a.state.mu.Unlock()

	addItem(menuOpenMain, "打开主界面")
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
			a.startService()
		}
	case menuToggleMic:
		a.toggleMic()
	case menuExitApp:
		a.quit()
	}
}

func (a *desktopApp) quit() {
	a.stopService()
	a.removeTray()
	a.rootCancel()
	if a.hudHwnd != 0 {
		pDestroyWindow.Call(a.hudHwnd)
		a.hudHwnd = 0
	}
	if a.mainHwnd != 0 {
		pDestroyWindow.Call(a.mainHwnd)
		a.mainHwnd = 0
	}
	pPostQuitMessage.Call(0)
}

func (a *desktopApp) layoutMainEdits() {
	d := a.mainDPI
	setEdit := func(h uintptr, l, t, w, ht int32) {
		if h == 0 {
			return
		}
		pSendMessageW.Call(h, wmSetFont, a.mainFonts.main, 1)
		pMoveWindow.Call(h, uintptr(dip(l, d)), uintptr(dip(t, d)), uintptr(dip(w, d)), uintptr(dip(ht, d)), 1)
	}
	setEdit(a.edLocalIP, 32, 114, 252, 24)
	setEdit(a.edGatewayIP, 32, 172, 252, 24)
	setEdit(a.edPort, 32, 230, 112, 24)
	setEdit(a.edSession, 158, 230, 126, 24)
	setEdit(a.edCommand, 338, 178, 430, 24)
}

func (a *desktopApp) paintMain(hdc uintptr) {
	var rc winRect
	pGetClientRect.Call(a.mainHwnd, uintptr(unsafe.Pointer(&rc)))
	w, h := int(rc.Right-rc.Left), int(rc.Bottom-rc.Top)
	if w <= 0 || h <= 0 {
		return
	}
	cv := newDIBCanvas(hdc, w, h)
	if cv == nil {
		return
	}
	defer cv.close()

	d := a.mainDPI
	s := func(v int32) int32 { return dip(v, d) }
	sr := func(l, t, r, b int32) winRect { return dipRect(l, t, r, b, d) }
	sf := func(v float64) float64 { return v * float64(d) / 96.0 }

	a.state.mu.Lock()
	snap := a.state.uiSnapshot
	wf := append([]wfBar(nil), a.state.waterfall...)
	logs := append([]string(nil), a.state.logs...)
	a.state.dirtyMain = false
	a.state.mu.Unlock()

	bg := colRGB(13, 17, 23)
	panel := colRGB(20, 26, 35)
	card := colRGB(26, 34, 46)
	border := colRGB(44, 56, 73)
	textHi := colRGB(238, 244, 250)
	textLo := colRGB(142, 160, 180)
	editBg := colRGB(11, 15, 21)

	cv.clear(bg)

	// Top header bar (0..56)
	cv.roundRect(sr(16, 12, 944, 58), sf(12), panel, border, sf(1))
	cv.circle(float64(s(36)), float64(s(35)), sf(6), snap.accentColor)
	cv.drawText(a.mainFonts.title, "SkyDrift", sr(52, 16, 155, 54), textHi, dtLeft|dtVCenter|dtSingleLine)
	cv.drawText(a.mainFonts.main, snap.statusText, sr(162, 16, 740, 54), textLo, dtLeft|dtVCenter|dtSingleLine|dtEndEllipsis)

	var btns []hitBox
	drawBtn := func(id, label string, r winRect, fill, fg, brd rgbaColor) {
		if snap.mainHover == id {
			fill = colRGB(min(255, fill.R+16), min(255, fill.G+16), min(255, fill.B+16))
		}
		cv.roundRect(r, sf(8), fill, brd, sf(1))
		cv.drawText(a.mainFonts.bold, label, r, fg, dtCenter|dtVCenter|dtSingleLine)
		btns = append(btns, hitBox{id: id, rect: r})
	}
	hudBtnLbl := "显示悬浮窗"
	if snap.cfg.ShowHUD {
		hudBtnLbl = "隐藏悬浮窗"
	}
	drawBtn("toggle_hud", hudBtnLbl, sr(746, 20, 838, 50), card, colRGB(147, 197, 253), border)
	drawBtn("to_tray", "收至托盘", sr(846, 20, 934, 50), card, textHi, border)

	// Left column: Configuration Card (16..304, 70..620)
	cv.roundRect(sr(16, 70, 304, 620), sf(12), panel, border, sf(1))
	cv.drawText(a.mainFonts.bold, "连接与运行配置", sr(30, 80, 290, 100), textHi, dtLeft|dtSingleLine)

	drawInputFrame := func(label string, x0, y0, x1, y1 int32) {
		cv.drawText(a.mainFonts.small, label, sr(x0, y0-16, x1, y0), textLo, dtLeft|dtSingleLine)
		cv.roundRect(sr(x0-4, y0-4, x1+4, y1+4), sf(7), editBg, border, sf(1))
	}
	drawInputFrame("本机 IP (Tailscale / Loopback)", 32, 114, 284, 138)
	drawInputFrame("网关 IP (GPU 宿主机)", 32, 172, 284, 196)
	drawInputFrame("端口", 32, 230, 144, 254)
	drawInputFrame("会话名称", 158, 230, 284, 254)

	// Toggle switches
	toggles := []struct {
		id, label string
		on        bool
	}{
		{"opt_live", "启用实时键鼠控制 (--live)", snap.cfg.Live},
		{"opt_video", "持续 H.264 视频流 (--video)", snap.cfg.Video},
		{"opt_mic", "麦克风语音监听 (--microphone)", snap.cfg.Microphone},
		{"opt_speak", "语音回复播报 (--speak)", snap.cfg.Speak},
		{"opt_kbd", "仅键盘安全模式 (--keyboard-only)", snap.cfg.KeyboardOnly},
		{"opt_hud", "运行时显示顶部悬浮窗", snap.cfg.ShowHUD},
	}
	for i, tg := range toggles {
		y := int32(276 + i*34)
		rowR := sr(28, y, 292, y+28)
		if snap.mainHover == tg.id {
			cv.roundRect(rowR, sf(7), card, colRGBA(0, 0, 0, 0), 0)
		}
		cv.drawText(a.mainFonts.main, tg.label, sr(34, y, 246, y+28), textHi, dtLeft|dtVCenter|dtSingleLine)
		pillR := sr(248, y+5, 286, y+23)
		trackCol := colRGB(48, 60, 76)
		knobX := float64(s(257))
		if tg.on {
			trackCol = colRGB(16, 185, 129)
			knobX = float64(s(277))
		}
		cv.roundRect(pillR, sf(9), trackCol, colRGBA(0, 0, 0, 0), 0)
		cv.circle(knobX, float64(s(y+14)), sf(6.5), colRGB(245, 250, 255))
		btns = append(btns, hitBox{id: tg.id, rect: rowR})
	}

	// Primary Start/Stop button & Mic button
	if snap.running {
		drawBtn("svc_toggle", "停止服务", sr(28, 496, 292, 534), colRGB(127, 29, 45), colRGB(254, 202, 202), colRGB(185, 56, 76))
	} else {
		drawBtn("svc_toggle", "启动服务", sr(28, 496, 292, 534), colRGB(15, 118, 110), colRGB(236, 253, 245), colRGB(45, 212, 191))
	}
	micLbl := "麦克风：监听中（点此静音）"
	micBg, micFg := colRGB(24, 54, 48), colRGB(110, 231, 183)
	if snap.muted {
		micLbl = "麦克风：已静音（点此开启）"
		micBg, micFg = card, textLo
	}
	drawBtn("mic_toggle", micLbl, sr(28, 544, 292, 578), micBg, micFg, border)
	cv.drawText(a.mainFonts.small, "最小化或关闭窗口将收至右下角托盘 · 右键托盘可退出", sr(28, 588, 292, 610), textLo, dtCenter|dtVCenter|dtSingleLine)

	// Right column: KPI Strip (316..944, 70..146)
	fmtMs := func(v float64) string {
		if v <= 0 {
			return "--"
		}
		return fmt.Sprintf("%.0f ms", v)
	}
	kpis := []struct {
		title, val string
		col        rgbaColor
	}{
		{"T1 首动作", fmtMs(snap.t1Ms), colRGB(110, 231, 183)},
		{"T2 总耗时", fmtMs(snap.t2Ms), colRGB(124, 196, 250)},
		{"SSIM 命中", fmt.Sprintf("%d / %d", snap.ssimHits, snap.ssimTotal), colRGB(251, 191, 36)},
		{"最近意图", snap.intent, colRGB(196, 181, 253)},
		{"执行步数", fmt.Sprintf("%d", snap.steps), textHi},
	}
	for i, k := range kpis {
		x0 := int32(316 + i*127)
		cv.roundRect(sr(x0, 70, x0+119, 146), sf(10), panel, border, sf(1))
		cv.drawText(a.mainFonts.small, k.title, sr(x0+12, 80, x0+112, 100), textLo, dtLeft|dtSingleLine)
		cv.drawText(a.mainFonts.title, k.val, sr(x0+12, 104, x0+112, 136), k.col, dtLeft|dtSingleLine)
	}

	// Quick Text Command Bar (316..944, 156..214)
	cv.roundRect(sr(316, 156, 944, 214), sf(10), panel, border, sf(1))
	cv.drawText(a.mainFonts.small, "文字指令测试（回车或点击发送）", sr(334, 160, 620, 175), textLo, dtLeft|dtSingleLine)
	cv.roundRect(sr(334, 174, 772, 206), sf(7), editBg, border, sf(1))
	drawBtn("send_cmd", "发送指令", sr(780, 174, 858, 206), colRGB(29, 78, 216), colRGB(239, 246, 255), colRGB(96, 165, 250))
	drawBtn("stop_task", "急停", sr(866, 174, 932, 206), colRGB(95, 28, 38), colRGB(254, 202, 202), colRGB(165, 52, 68))

	// Timing Waterfall Card (316..944, 224..426)
	cv.roundRect(sr(316, 224, 944, 426), sf(12), panel, border, sf(1))
	cv.drawText(a.mainFonts.bold, "交互时序瀑布图 (Timeline Waterfall)", sr(332, 236, 590, 256), textHi, dtLeft|dtSingleLine)
	// Color legend
	legends := []struct {
		lbl string
		col rgbaColor
		x   int32
	}{
		{"VAD", colRGB(100, 116, 139), 618},
		{"Intent", colRGB(167, 139, 250), 672},
		{"SSIM", colRGB(251, 191, 36), 736},
		{"VLM", colRGB(56, 189, 248), 794},
		{"Exec", colRGB(52, 211, 153), 850},
	}
	for _, lg := range legends {
		cv.roundRect(sr(lg.x, 241, lg.x+10, 251), sf(2), lg.col, colRGBA(0, 0, 0, 0), 0)
		cv.drawText(a.mainFonts.small, lg.lbl, sr(lg.x+14, 236, lg.x+56, 256), textLo, dtLeft|dtVCenter|dtSingleLine)
	}
	if len(wf) == 0 {
		cv.drawText(a.mainFonts.main, "启动服务并说话或发送文字指令后，这里实时展示每轮各阶段耗时", sr(332, 310, 928, 340), textLo, dtCenter|dtSingleLine)
	} else {
		rows := min(6, len(wf))
		for i := range rows {
			row := wf[i]
			y := int32(266 + i*25)
			cv.drawText(a.mainFonts.mono, row.label, sr(332, y, 474, y+20), textHi, dtLeft|dtVCenter|dtSingleLine|dtEndEllipsis)
			trackR := sr(480, y+2, 864, y+18)
			cv.roundRect(trackR, sf(5), editBg, colRGB(35, 45, 58), sf(1))
			scale := math.Max(1200.0, row.total)
			trackW := float64(trackR.Right - trackR.Left - 2)
			curX := trackR.Left + 1
			for _, seg := range row.segs {
				if seg.ms <= 0 {
					continue
				}
				sw := max(int32(s(4)), int32(math.Round((seg.ms/scale)*trackW)))
				if curX+sw > trackR.Right-1 {
					sw = trackR.Right - 1 - curX
				}
				if sw > 0 {
					cv.roundRect(winRect{curX, trackR.Top + 1, curX + sw, trackR.Bottom - 1}, sf(3), seg.color, colRGBA(0, 0, 0, 0), 0)
					curX += sw
				}
			}
			cv.drawText(a.mainFonts.mono, fmt.Sprintf("%.0f ms", row.total), sr(870, y, 932, y+20), textLo, dtRight|dtVCenter|dtSingleLine)
		}
	}

	// Real-time Interaction Log Card (316..944, 436..620)
	cv.roundRect(sr(316, 436, 944, 620), sf(12), panel, border, sf(1))
	cv.drawText(a.mainFonts.bold, "实时交互日志", sr(332, 448, 520, 468), textHi, dtLeft|dtSingleLine)
	drawBtn("clear_log", "清空", sr(882, 444, 932, 468), card, textLo, border)
	if len(logs) == 0 {
		cv.drawText(a.mainFonts.main, "等待事件…", sr(332, 520, 928, 548), textLo, dtCenter|dtSingleLine)
	} else {
		n := min(7, len(logs))
		for i := range n {
			y := int32(476 + i*19)
			cv.drawText(a.mainFonts.mono, logs[i], sr(332, y, 930, y+18), colRGB(180, 196, 214), dtLeft|dtVCenter|dtSingleLine|dtEndEllipsis)
		}
	}

	a.mainButtons = btns
	pBitBlt.Call(hdc, 0, 0, uintptr(w), uintptr(h), cv.dc, 0, 0, srcCopy)
}

func (a *desktopApp) renderHUD() {
	if a.hudHwnd == 0 {
		return
	}
	vis, _, _ := pIsWindowVisible.Call(a.hudHwnd)
	if vis == 0 {
		return
	}
	d := a.hudDPI
	s := func(v int32) int32 { return dip(v, d) }
	sr := func(l, t, r, b int32) winRect { return dipRect(l, t, r, b, d) }
	sf := func(v float64) float64 { return v * float64(d) / 96.0 }

	totalW := int(s(hudTotalDipW))
	totalH := int(s(hudTotalDipH))
	screenDC, _, _ := pGetDC.Call(0)
	defer pReleaseDC.Call(0, screenDC)
	cv := newDIBCanvas(screenDC, totalW, totalH)
	if cv == nil {
		return
	}
	defer cv.close()

	a.state.mu.Lock()
	snap := a.state.uiSnapshot
	a.state.dirtyHUD = false
	a.state.mu.Unlock()

	pad := int32(hudPadDip)
	pill := sr(pad, pad, pad+hudPillDipW, pad+hudPillDipH)
	cv.clear(colRGBA(0, 0, 0, 0))
	cv.roundRect(pill, sf(26), colRGB(15, 20, 28), colRGB(56, 72, 94), sf(1.2))

	// Glowing status dot
	glow := snap.accentColor
	glow.A = 65
	cv.circle(float64(s(pad+24)), float64(s(pad+26)), sf(10.5), glow)
	cv.circle(float64(s(pad+24)), float64(s(pad+26)), sf(5.5), snap.accentColor)

	cv.drawText(a.hudFonts.bold, "SkyDrift", sr(pad+40, pad+10, pad+108, pad+42), colRGB(240, 246, 252), dtLeft|dtVCenter|dtSingleLine)
	statusLine := snap.statusText
	if snap.t1Ms > 0 && (snap.phase == "DONE" || snap.phase == "IDLE") {
		statusLine = fmt.Sprintf("T1 %.0fms · %s", snap.t1Ms, snap.statusText)
	}
	cv.drawText(a.hudFonts.main, statusLine, sr(pad+112, pad+10, pad+320, pad+42), colRGB(178, 194, 214), dtLeft|dtVCenter|dtSingleLine|dtEndEllipsis)

	// 8-bar crisp anti-aliased equalizer
	for i := range 8 {
		v := snap.bars[(snap.barIdx+i)%8]
		if snap.muted || !snap.running {
			v = 0.06
		}
		barH := max(int32(3), int32(math.Round(v*22)))
		bx := pad + 328 + int32(i)*6
		barCol := colRGB(71, 85, 105)
		if snap.running && !snap.muted && snap.voiced {
			barCol = colRGB(52, 211, 153)
		} else if snap.running && !snap.muted && v > 0.14 {
			barCol = colRGB(56, 189, 248)
		}
		cv.roundRect(sr(bx, pad+26-barH/2, bx+4, pad+26+(barH+1)/2), sf(2), barCol, colRGBA(0, 0, 0, 0), 0)
	}

	// Crisp pill controls (never steal focus)
	var btns []hitBox
	drawPillBtn := func(id, label string, r winRect, fill, fg, brd rgbaColor) {
		if snap.hudHover == id {
			fill = colRGB(min(255, fill.R+18), min(255, fill.G+18), min(255, fill.B+18))
		}
		cv.roundRect(r, sf(11), fill, brd, sf(1))
		cv.drawText(a.hudFonts.small, label, r, fg, dtCenter|dtVCenter|dtSingleLine)
		btns = append(btns, hitBox{id: id, rect: r})
	}
	micLbl := "开麦"
	micBg, micFg := colRGB(20, 56, 48), colRGB(110, 231, 183)
	if snap.muted {
		micLbl = "静音"
		micBg, micFg = colRGB(36, 44, 56), colRGB(160, 174, 192)
	}
	drawPillBtn("hud_mic", micLbl, sr(pad+384, pad+12, pad+428, pad+40), micBg, micFg, colRGB(52, 74, 88))
	drawPillBtn("hud_stop", "急停", sr(pad+434, pad+12, pad+478, pad+40), colRGB(72, 26, 36), colRGB(252, 165, 165), colRGB(120, 48, 60))
	drawPillBtn("hud_main", "主界面", sr(pad+484, pad+12, pad+538, pad+40), colRGB(28, 40, 56), colRGB(147, 197, 253), colRGB(58, 78, 104))
	drawPillBtn("hud_hide", "—", sr(pad+544, pad+12, pad+568, pad+40), colRGB(28, 35, 46), colRGB(148, 163, 184), colRGB(52, 64, 82))
	a.hudButtons = btns

	cv.finalizeLayeredMask(pill, sf(26), 244)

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

func mainWndProc(hwnd uintptr, msg uint32, wParam, lParam uintptr) uintptr {
	globalAppMu.Lock()
	a := globalApp
	globalAppMu.Unlock()
	if a == nil {
		r, _, _ := pDefWindowProcW.Call(hwnd, uintptr(msg), wParam, lParam)
		return r
	}
	switch msg {
	case wmEraseBkgnd:
		return 1
	case wmCtlColorEdit:
		pSetTextColor.Call(wParam, colRGB(238, 244, 250).colorRef())
		pSetBkColor.Call(wParam, colRGB(11, 15, 21).colorRef())
		return a.editBrush
	case wmTimer:
		a.state.mu.Lock()
		dMain := a.state.dirtyMain
		dHUD := a.state.dirtyHUD
		a.state.mu.Unlock()
		if dMain {
			pInvalidateRect.Call(hwnd, 0, 0)
		}
		if dHUD {
			a.renderHUD()
		}
		return 0
	case wmDpiChanged:
		newDPI := int32(wParam & 0xFFFF)
		if newDPI >= 96 && newDPI != a.mainDPI {
			a.mainDPI = newDPI
			a.mainFonts.close()
			a.mainFonts = newFontSet(newDPI)
			a.layoutMainEdits()
			pInvalidateRect.Call(hwnd, 0, 0)
		}
		return 0
	case wmSysCommand:
		if (wParam & 0xFFF0) == scMinimize {
			a.setMainVisible(false)
			return 0
		}
	case wmClose:
		a.setMainVisible(false)
		return 0
	case wmTrayCallback:
		switch uint32(lParam) {
		case wmLButtonDown, wmLButtonDblClk:
			a.setMainVisible(true)
		case wmRButtonUp:
			a.showTrayMenu()
		}
		return 0
	case wmMouseMove:
		x := int32(int16(lParam & 0xFFFF))
		y := int32(int16((lParam >> 16) & 0xFFFF))
		id := hitTestBoxes(a.mainButtons, x, y)
		a.state.mu.Lock()
		changed := a.state.mainHover != id
		a.state.mainHover = id
		a.state.mu.Unlock()
		if changed {
			pInvalidateRect.Call(hwnd, 0, 0)
		}
		return 0
	case wmLButtonDown:
		x := int32(int16(lParam & 0xFFFF))
		y := int32(int16((lParam >> 16) & 0xFFFF))
		id := hitTestBoxes(a.mainButtons, x, y)
		switch id {
		case "toggle_hud":
			a.state.mu.Lock()
			cur := a.state.cfg.ShowHUD
			a.state.mu.Unlock()
			a.setHUDVisible(!cur)
		case "to_tray":
			a.setMainVisible(false)
		case "svc_toggle":
			a.state.mu.Lock()
			running := a.state.running
			a.state.mu.Unlock()
			if running {
				a.stopService()
			} else {
				a.startService()
			}
		case "mic_toggle":
			a.toggleMic()
		case "send_cmd":
			cmd := getWindowTextStr(a.edCommand)
			if cmd != "" {
				setWindowTextStr(a.edCommand, "")
				a.sendTextCommand(cmd)
			}
		case "stop_task":
			a.stopActiveTask()
		case "clear_log":
			a.state.mu.Lock()
			a.state.waterfall = nil
			a.state.logs = nil
			a.state.dirtyMain = true
			a.state.mu.Unlock()
		case "opt_live", "opt_video", "opt_mic", "opt_speak", "opt_kbd", "opt_hud":
			a.state.mu.Lock()
			switch id {
			case "opt_live":
				a.state.cfg.Live = !a.state.cfg.Live
			case "opt_video":
				a.state.cfg.Video = !a.state.cfg.Video
			case "opt_mic":
				a.state.cfg.Microphone = !a.state.cfg.Microphone
			case "opt_speak":
				a.state.cfg.Speak = !a.state.cfg.Speak
			case "opt_kbd":
				a.state.cfg.KeyboardOnly = !a.state.cfg.KeyboardOnly
			case "opt_hud":
				a.state.cfg.ShowHUD = !a.state.cfg.ShowHUD
			}
			cfg := a.state.cfg
			a.state.dirtyMain = true
			a.state.mu.Unlock()
			_ = saveUIConfig(cfg)
			if id == "opt_hud" {
				a.setHUDVisible(cfg.ShowHUD)
			}
		}
		pInvalidateRect.Call(hwnd, 0, 0)
		return 0
	case wmPaint:
		var ps winPaintStruct
		hdc, _, _ := pBeginPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
		if hdc != 0 {
			a.paintMain(hdc)
			pEndPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
		}
		return 0
	case wmQuitApp:
		a.quit()
		return 0
	case wmDestroy:
		pKillTimer.Call(hwnd, appTimerID)
		return 0
	}
	r, _, _ := pDefWindowProcW.Call(hwnd, uintptr(msg), wParam, lParam)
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
	case wmMouseActivate:
		return maNoActivate
	case wmEraseBkgnd:
		return 1
	case wmDpiChanged:
		newDPI := int32(wParam & 0xFFFF)
		if newDPI >= 96 && newDPI != a.hudDPI {
			a.hudDPI = newDPI
			a.hudFonts.close()
			a.hudFonts = newFontSet(newDPI)
			w := dip(hudTotalDipW, newDPI)
			h := dip(hudTotalDipH, newDPI)
			pSetWindowPos.Call(hwnd, 0, 0, 0, uintptr(w), uintptr(h), swpNoMove|swpNoZOrder|swpNoActivate)
			a.renderHUD()
		}
		return 0
	case wmMouseMove:
		x := int32(int16(lParam & 0xFFFF))
		y := int32(int16((lParam >> 16) & 0xFFFF))
		id := hitTestBoxes(a.hudButtons, x, y)
		a.state.mu.Lock()
		changed := a.state.hudHover != id
		a.state.hudHover = id
		a.state.mu.Unlock()
		if changed {
			a.renderHUD()
		}
		return 0
	case wmLButtonDown:
		x := int32(int16(lParam & 0xFFFF))
		y := int32(int16((lParam >> 16) & 0xFFFF))
		switch hitTestBoxes(a.hudButtons, x, y) {
		case "hud_mic":
			a.toggleMic()
			a.renderHUD()
		case "hud_stop":
			a.stopActiveTask()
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

// ServeDesktopApp launches the native High-DPI Windows Main Control Center,
// System Tray icon, and non-activating Top Floating HUD capsule.
func (o Options) ServeDesktopApp(parent context.Context, mic, speak, autoStart bool) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	enablePerMonitorDPI()

	ctx, cancel := context.WithCancel(parent)
	defer cancel()

	cfg := defaultUIConfig(o, mic, speak)
	app := &desktopApp{
		rootCtx:    ctx,
		rootCancel: cancel,
		state:      newUIState(cfg),
		iconOn:     createTrayIcon(true),
		iconOff:    createTrayIcon(false),
	}
	app.editBrush, _, _ = pCreateSolidBrush.Call(colRGB(11, 15, 21).colorRef())
	defer func() {
		if app.editBrush != 0 {
			pDeleteObject.Call(app.editBrush)
		}
		if app.iconOn != 0 {
			pDestroyIcon.Call(app.iconOn)
		}
		if app.iconOff != 0 {
			pDestroyIcon.Call(app.iconOff)
		}
		app.mainFonts.close()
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

	hInst, _, _ := pGetModuleHandleW.Call(0)
	cursorArrow, _, _ := pLoadCursorW.Call(0, 32512)

	mainClass, _ := syscall.UTF16PtrFromString("SkyDriftMainWindow")
	mainTitle, _ := syscall.UTF16PtrFromString("SkyDrift 控制台")
	wcMain := winWndClassEx{
		CbSize:        uint32(unsafe.Sizeof(winWndClassEx{})),
		LpfnWndProc:   syscall.NewCallback(mainWndProc),
		HInstance:     hInst,
		HIcon:         app.iconOn,
		HIconSm:       app.iconOn,
		HCursor:       cursorArrow,
		LpszClassName: mainClass,
	}
	pRegisterClassExW.Call(uintptr(unsafe.Pointer(&wcMain)))

	hudClass, _ := syscall.UTF16PtrFromString("SkyDriftFloatingHUD")
	hudTitle, _ := syscall.UTF16PtrFromString("SkyDrift HUD")
	wcHUD := winWndClassEx{
		CbSize:        uint32(unsafe.Sizeof(winWndClassEx{})),
		LpfnWndProc:   syscall.NewCallback(hudWndProc),
		HInstance:     hInst,
		HCursor:       cursorArrow,
		LpszClassName: hudClass,
	}
	pRegisterClassExW.Call(uintptr(unsafe.Pointer(&wcHUD)))

	sysDPI := windowDPI(0)
	screenW, _, _ := pGetSystemMetrics.Call(0)
	screenH, _, _ := pGetSystemMetrics.Call(1)

	winW := dip(mainWinDipW+16, sysDPI)
	winH := dip(mainWinDipH+39, sysDPI)
	mainX := max(int32(20), (int32(screenW)-winW)/2)
	mainY := max(int32(20), (int32(screenH)-winH)/2)

	mainHwnd, _, err := pCreateWindowExW.Call(
		0,
		uintptr(unsafe.Pointer(mainClass)),
		uintptr(unsafe.Pointer(mainTitle)),
		wsCaption|wsSysMenu|wsMinimizeBox,
		uintptr(mainX), uintptr(mainY), uintptr(winW), uintptr(winH),
		0, 0, hInst, 0,
	)
	if mainHwnd == 0 {
		return fmt.Errorf("create main window failed: %w", err)
	}
	app.mainHwnd = mainHwnd
	app.mainDPI = windowDPI(mainHwnd)
	app.mainFonts = newFontSet(app.mainDPI)
	enableDarkTitleBar(mainHwnd)

	// Size outer frame so the client area matches mainWinDipW x mainWinDipH at native DPI.
	var wr, cr winRect
	pGetWindowRect.Call(mainHwnd, uintptr(unsafe.Pointer(&wr)))
	pGetClientRect.Call(mainHwnd, uintptr(unsafe.Pointer(&cr)))
	exactW := dip(mainWinDipW, app.mainDPI) + (wr.Right - wr.Left) - (cr.Right - cr.Left)
	exactH := dip(mainWinDipH, app.mainDPI) + (wr.Bottom - wr.Top) - (cr.Bottom - cr.Top)
	mainX = max(int32(20), (int32(screenW)-exactW)/2)
	mainY = max(int32(20), (int32(screenH)-exactH)/2)
	pSetWindowPos.Call(mainHwnd, 0, uintptr(mainX), uintptr(mainY), uintptr(exactW), uintptr(exactH), swpNoZOrder)

	editClass, _ := syscall.UTF16PtrFromString("EDIT")
	makeEdit := func(initial string) uintptr {
		initU16, _ := syscall.UTF16PtrFromString(initial)
		h, _, _ := pCreateWindowExW.Call(
			0, uintptr(unsafe.Pointer(editClass)), uintptr(unsafe.Pointer(initU16)),
			wsChild|wsVisible|wsTabStop|esAutoHScroll,
			0, 0, 100, 24, mainHwnd, 0, hInst, 0,
		)
		return h
	}
	app.edLocalIP = makeEdit(cfg.LocalIP)
	app.edGatewayIP = makeEdit(cfg.GatewayIP)
	app.edPort = makeEdit(strconv.Itoa(cfg.Port))
	app.edSession = makeEdit(cfg.Session)
	app.edCommand = makeEdit("")
	app.layoutMainEdits()

	hudW := dip(hudTotalDipW, sysDPI)
	hudH := dip(hudTotalDipH, sysDPI)
	hudX := max(int32(10), (int32(screenW)-hudW)/2)
	hudY := dip(8, sysDPI)
	hudHwnd, _, err := pCreateWindowExW.Call(
		wsExTopmost|wsExToolWindow|wsExLayered|wsExNoActivate,
		uintptr(unsafe.Pointer(hudClass)),
		uintptr(unsafe.Pointer(hudTitle)),
		wsPopup,
		uintptr(hudX), uintptr(hudY), uintptr(hudW), uintptr(hudH),
		0, 0, hInst, 0,
	)
	if hudHwnd == 0 {
		pDestroyWindow.Call(mainHwnd)
		return fmt.Errorf("create HUD window failed: %w", err)
	}
	app.hudHwnd = hudHwnd
	app.hudDPI = windowDPI(hudHwnd)
	app.hudFonts = newFontSet(app.hudDPI)
	pSetWindowDisplayAffinity.Call(hudHwnd, wdaExcludeCap)

	app.initTray()
	pShowWindow.Call(mainHwnd, swShow)
	if cfg.ShowHUD {
		pShowWindow.Call(hudHwnd, swShowNA)
		app.renderHUD()
	}
	pSetTimer.Call(mainHwnd, appTimerID, appTimerMs, 0)

	if autoStart {
		app.startService()
	}

	go func() {
		<-ctx.Done()
		if app.mainHwnd != 0 {
			pPostMessageW.Call(app.mainHwnd, wmQuitApp, 0, 0)
		}
	}()

	var msg winMsg
	for {
		ret, _, _ := pGetMessageW.Call(uintptr(unsafe.Pointer(&msg)), 0, 0, 0)
		if int32(ret) <= 0 {
			break
		}
		// Allow pressing Enter inside the command input box to submit immediately.
		if msg.Message == 0x0100 && msg.WParam == 0x0D && msg.Hwnd == app.edCommand {
			cmd := getWindowTextStr(app.edCommand)
			if cmd != "" {
				setWindowTextStr(app.edCommand, "")
				app.sendTextCommand(cmd)
			}
			continue
		}
		pTranslateMessage.Call(uintptr(unsafe.Pointer(&msg)))
		pDispatchMessageW.Call(uintptr(unsafe.Pointer(&msg)))
	}
	app.stopService()
	app.removeTray()
	return nil
}

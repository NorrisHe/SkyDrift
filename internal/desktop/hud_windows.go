package desktop

import (
	"context"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	hudUser32 = windows.NewLazySystemDLL("user32.dll")
	hudGdi32  = windows.NewLazySystemDLL("gdi32.dll")
	hudKernel = windows.NewLazySystemDLL("kernel32.dll")

	pRegisterClassExW         = hudUser32.NewProc("RegisterClassExW")
	pCreateWindowExW          = hudUser32.NewProc("CreateWindowExW")
	pDestroyWindow            = hudUser32.NewProc("DestroyWindow")
	pShowWindow               = hudUser32.NewProc("ShowWindow")
	pSetWindowPos             = hudUser32.NewProc("SetWindowPos")
	pSetWindowRgn             = hudUser32.NewProc("SetWindowRgn")
	pSetLayeredWindowAttrs    = hudUser32.NewProc("SetLayeredWindowAttributes")
	pSetWindowDisplayAffinity = hudUser32.NewProc("SetWindowDisplayAffinity")
	pDefWindowProcW           = hudUser32.NewProc("DefWindowProcW")
	pGetMessageW              = hudUser32.NewProc("GetMessageW")
	pTranslateMessage         = hudUser32.NewProc("TranslateMessage")
	pDispatchMessageW         = hudUser32.NewProc("DispatchMessageW")
	pPostQuitMessage          = hudUser32.NewProc("PostQuitMessage")
	pPostMessageW             = hudUser32.NewProc("PostMessageW")
	pSendMessageW             = hudUser32.NewProc("SendMessageW")
	pInvalidateRect           = hudUser32.NewProc("InvalidateRect")
	pBeginPaint               = hudUser32.NewProc("BeginPaint")
	pEndPaint                 = hudUser32.NewProc("EndPaint")
	pDrawTextW                = hudUser32.NewProc("DrawTextW")
	pSetTimer                 = hudUser32.NewProc("SetTimer")
	pKillTimer                = hudUser32.NewProc("KillTimer")
	pLoadCursorW              = hudUser32.NewProc("LoadCursorW")
	pReleaseCapture           = hudUser32.NewProc("ReleaseCapture")
	pGetSystemMetrics         = hudUser32.NewProc("GetSystemMetrics")
	pGetModuleHandleW         = hudKernel.NewProc("GetModuleHandleW")
	pCreateCompatibleDC       = hudGdi32.NewProc("CreateCompatibleDC")
	pCreateCompatibleBitmap   = hudGdi32.NewProc("CreateCompatibleBitmap")
	pSelectObject             = hudGdi32.NewProc("SelectObject")
	pDeleteObject             = hudGdi32.NewProc("DeleteObject")
	pDeleteDC                 = hudGdi32.NewProc("DeleteDC")
	pBitBlt                   = hudGdi32.NewProc("BitBlt")
	pCreateSolidBrush         = hudGdi32.NewProc("CreateSolidBrush")
	pCreatePen                = hudGdi32.NewProc("CreatePen")
	pRoundRect                = hudGdi32.NewProc("RoundRect")
	pEllipse                  = hudGdi32.NewProc("Ellipse")
	pCreateRoundRectRgn       = hudGdi32.NewProc("CreateRoundRectRgn")
	pCreateFontW              = hudGdi32.NewProc("CreateFontW")
	pSetBkMode                = hudGdi32.NewProc("SetBkMode")
	pSetTextColor             = hudGdi32.NewProc("SetTextColor")
)

const (
	hudWidth        = 580
	hudCompactH     = 54
	hudExpandedH    = 456
	hudCompactRad   = 27
	hudExpandedRad  = 16
	hudTimerID      = 1
	hudTimerMs      = 50
	wmDestroy       = 0x0002
	wmPaint         = 0x000F
	wmClose         = 0x0010
	wmEraseBkgnd    = 0x0014
	wmMouseActivate = 0x0021
	wmNCLButtonDown = 0x00A1
	wmTimer         = 0x0113
	wmMouseMove     = 0x0200
	wmLButtonDown   = 0x0201
	htCaption       = 2
	maNoActivate    = 3
	swShowNA        = 8
	swpNoActivate   = 0x0010
	swpNoZOrder     = 0x0004
	swpNoMove       = 0x0002
	wsPopup         = 0x80000000
	wsExTopmost     = 0x00000008
	wsExToolWindow  = 0x00000080
	wsExLayered     = 0x00080000
	wsExNoActivate  = 0x08000000
	lwaAlpha        = 0x00000002
	wdaExcludeCap   = 0x00000011
	dtLeft          = 0x00000000
	dtCenter        = 0x00000001
	dtRight         = 0x00000002
	dtVCenter       = 0x00000004
	dtSingleLine    = 0x00000020
	dtEndEllipsis   = 0x00008000
	srcCopy         = 0x00CC0020
	transparentBk   = 1
	psSolid         = 0
	psNull          = 5
)

type winRect struct {
	Left, Top, Right, Bottom int32
}

type winPoint struct {
	X, Y int32
}

type winMsg struct {
	Hwnd    uintptr
	Message uint32
	WParam  uintptr
	LParam  uintptr
	Time    uint32
	Pt      winPoint
}

type winPaintStruct struct {
	Hdc        uintptr
	FErase     int32
	RcPaint    winRect
	FRestore   int32
	FIncUpdate int32
	Rgb        [32]byte
}

type winWndClassEx struct {
	CbSize        uint32
	Style         uint32
	LpfnWndProc   uintptr
	CbClsExtra    int32
	CbWndExtra    int32
	HInstance     uintptr
	HIcon         uintptr
	HCursor       uintptr
	HbrBackground uintptr
	LpszMenuName  *uint16
	LpszClassName *uint16
	HIconSm       uintptr
}

func rgb(r, g, b byte) uintptr {
	return uintptr(uint32(r) | uint32(g)<<8 | uint32(b)<<16)
}

type hudSeg struct {
	ms    float64
	color uintptr
}

type hudBar struct {
	label string
	segs  []hudSeg
	total float64
}

type hudHitBox struct {
	id   string
	rect winRect
}

type hudSnapshot struct {
	phase       string
	statusText  string
	accentColor uintptr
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
	expanded    bool
	hoverID     string
	dirty       bool
	waterfall   []hudBar
	logs        []string
}

type hudState struct {
	mu sync.Mutex
	hudSnapshot
}

func newHUDState() *hudState {
	return &hudState{
		hudSnapshot: hudSnapshot{
			phase:       "IDLE",
			statusText:  "待命 · 监听中",
			accentColor: rgb(94, 234, 212),
			intent:      "IDLE",
			dirty:       true,
		},
	}
}

func (s *hudState) recordMic(rms float64, voiced bool) {
	s.mu.Lock()
	s.rms = rms
	s.voiced = voiced
	level := math.Min(1.0, rms/1200.0)
	s.bars[s.barIdx] = level
	s.barIdx = (s.barIdx + 1) % len(s.bars)
	s.dirty = true
	s.mu.Unlock()
}

func (s *hudState) pushLog(line string) {
	ts := time.Now().Format("15:04:05")
	s.logs = append([]string{ts + "  " + line}, s.logs...)
	if len(s.logs) > 24 {
		s.logs = s.logs[:24]
	}
}

func (s *hudState) pushBar(b hudBar) {
	s.waterfall = append([]hudBar{b}, s.waterfall...)
	if len(s.waterfall) > 12 {
		s.waterfall = s.waterfall[:12]
	}
}

func numVal(m map[string]any, key string) float64 {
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

func (s *hudState) applyEvent(m map[string]any) {
	kind, _ := m["type"].(string)
	s.mu.Lock()
	defer s.mu.Unlock()
	s.dirty = true
	switch kind {
	case "session.created":
		s.statusText = "已连接 · 等待语音"
		s.pushLog("会话已建立")
	case "input_audio_buffer.speech_started":
		s.phase = "SPEAKING"
		s.accentColor = rgb(52, 211, 153)
		s.statusText = "正在聆听…（预编码画面）"
		s.pushLog("检测到语音输入")
	case "input_audio_buffer.discarded":
		s.phase = "IDLE"
		s.accentColor = rgb(94, 234, 212)
		s.statusText = "短杂音已忽略"
	case "input_audio_buffer.speech_stopped":
		dur := numVal(m, "duration_ms")
		s.vadMs = numVal(m, "vad_ms")
		s.phase = "ROUTING"
		s.accentColor = rgb(167, 139, 250)
		s.statusText = fmt.Sprintf("语音结束 %.0fms · 判定意图中", dur)
	case "input_audio_buffer.committed":
		intent, _ := m["intent"].(string)
		s.intent = intent
		s.intentMs = numVal(m, "intent_ms")
		if v := numVal(m, "vad_ms"); v > 0 {
			s.vadMs = v
		}
		if intent == "TASK" {
			s.phase = "ACTING"
			s.accentColor = rgb(56, 189, 248)
			s.statusText = "意图 TASK · 推理动作中"
		} else {
			s.phase = "IDLE"
			s.accentColor = rgb(94, 234, 212)
			s.statusText = fmt.Sprintf("意图 %s", intent)
		}
		s.pushBar(hudBar{
			label: "Intent · " + intent,
			segs: []hudSeg{
				{ms: s.vadMs, color: rgb(100, 116, 139)},
				{ms: s.intentMs, color: rgb(167, 139, 250)},
			},
			total: s.vadMs + s.intentMs,
		})
		s.pushLog(fmt.Sprintf("意图=%s  VAD=%.0fms  Intent=%.0fms", intent, s.vadMs, s.intentMs))
	case "response.created":
		if r, ok := m["response"].(*response); ok && r != nil {
			s.activeID = r.ID
		}
		s.steps = 0
		s.phase = "ACTING"
		s.accentColor = rgb(56, 189, 248)
		s.statusText = "执行任务中…"
	case "response.progress":
		step := int(numVal(m, "step"))
		s.steps = step
		act, _ := m["action"].(string)
		tool, _ := m["tool"].(string)
		capMs := numVal(m, "capture_ms")
		rpcMs := numVal(m, "rpc_ms")
		execMs := numVal(m, "exec_ms")
		totMs := numVal(m, "total_ms")
		if t1 := numVal(m, "t1_ms"); t1 > 0 {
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
		s.pushBar(hudBar{
			label: fmt.Sprintf("#%d %s", step, tool),
			segs: []hudSeg{
				{ms: capMs, color: rgb(251, 191, 36)},
				{ms: rpcMs, color: rgb(56, 189, 248)},
				{ms: execMs, color: rgb(52, 211, 153)},
			},
			total: totMs,
		})
		s.pushLog(fmt.Sprintf("#%d %s  RPC=%.0fms Exec=%.0fms%s", step, act, rpcMs, execMs, tag))
	case "response.done":
		s.activeID = ""
		if t2 := numVal(m, "t2_ms"); t2 > 0 {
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
			s.accentColor = rgb(52, 211, 153)
			s.statusText = fmt.Sprintf("完成 · %d 步 · %.0fms", s.steps, s.t2Ms)
		case "paused", "cancelled":
			s.phase = "PAUSED"
			s.accentColor = rgb(251, 191, 36)
			s.statusText = fmt.Sprintf("已暂停 · %s", reason)
		default:
			s.phase = "IDLE"
			s.accentColor = rgb(248, 113, 113)
			s.statusText = fmt.Sprintf("%s · %s", status, reason)
		}
		s.pushLog(fmt.Sprintf("结束 status=%s reason=%s T2=%.0fms", status, reason, s.t2Ms))
	case "error":
		msg, _ := m["message"].(string)
		s.phase = "ERROR"
		s.accentColor = rgb(248, 113, 113)
		s.statusText = "错误: " + msg
		s.pushLog("错误: " + msg)
	}
}

type hudWindow struct {
	hwnd     uintptr
	state    *hudState
	muted    *atomic.Bool
	onStop   func()
	onClose  func()
	buttons  []hudHitBox
	fontMain uintptr
	fontBold uintptr
	fontSm   uintptr
	fontMono uintptr
}

var (
	activeHUDMu sync.Mutex
	activeHUD   *hudWindow
)

func (h *hudWindow) height() int32 {
	if h.state.expanded {
		return hudExpandedH
	}
	return hudCompactH
}

func (h *hudWindow) radius() int32 {
	if h.state.expanded {
		return hudExpandedRad
	}
	return hudCompactRad
}

func (h *hudWindow) applyRegion() {
	ht := h.height()
	rad := h.radius()
	rgn, _, _ := pCreateRoundRectRgn.Call(0, 0, uintptr(hudWidth+1), uintptr(ht+1), uintptr(rad), uintptr(rad))
	if rgn != 0 {
		pSetWindowRgn.Call(h.hwnd, rgn, 1)
	}
}

func (h *hudWindow) resize() {
	ht := h.height()
	pSetWindowPos.Call(h.hwnd, 0, 0, 0, uintptr(hudWidth), uintptr(ht), swpNoMove|swpNoZOrder|swpNoActivate)
	h.applyRegion()
	pInvalidateRect.Call(h.hwnd, 0, 0)
}

func createHUDFont(px int32, weight int32, face string) uintptr {
	name, _ := syscall.UTF16PtrFromString(face)
	f, _, _ := pCreateFontW.Call(
		uintptr(uint32(-px)), 0, 0, 0, uintptr(weight),
		0, 0, 0, 1, 0, 0, 5, 0,
		uintptr(unsafe.Pointer(name)),
	)
	return f
}

func fillRounded(dc uintptr, r winRect, rad int32, fillColor, borderColor uintptr) {
	brush, _, _ := pCreateSolidBrush.Call(fillColor)
	var pen uintptr
	if borderColor == 0 {
		pen, _, _ = pCreatePen.Call(psNull, 0, 0)
	} else {
		pen, _, _ = pCreatePen.Call(psSolid, 1, borderColor)
	}
	oldB, _, _ := pSelectObject.Call(dc, brush)
	oldP, _, _ := pSelectObject.Call(dc, pen)
	pRoundRect.Call(dc, uintptr(r.Left), uintptr(r.Top), uintptr(r.Right), uintptr(r.Bottom), uintptr(rad), uintptr(rad))
	pSelectObject.Call(dc, oldB)
	pSelectObject.Call(dc, oldP)
	pDeleteObject.Call(brush)
	pDeleteObject.Call(pen)
}

func drawCircle(dc uintptr, cx, cy, rad int32, color uintptr) {
	brush, _, _ := pCreateSolidBrush.Call(color)
	pen, _, _ := pCreatePen.Call(psNull, 0, 0)
	oldB, _, _ := pSelectObject.Call(dc, brush)
	oldP, _, _ := pSelectObject.Call(dc, pen)
	pEllipse.Call(dc, uintptr(cx-rad), uintptr(cy-rad), uintptr(cx+rad), uintptr(cy+rad))
	pSelectObject.Call(dc, oldB)
	pSelectObject.Call(dc, oldP)
	pDeleteObject.Call(brush)
	pDeleteObject.Call(pen)
}

func drawText(dc, font uintptr, text string, r winRect, color uintptr, flags uintptr) {
	u16, err := syscall.UTF16FromString(text)
	if err != nil || len(u16) <= 1 {
		return
	}
	oldF, _, _ := pSelectObject.Call(dc, font)
	pSetTextColor.Call(dc, color)
	pDrawTextW.Call(dc, uintptr(unsafe.Pointer(&u16[0])), uintptr(len(u16)-1), uintptr(unsafe.Pointer(&r)), flags)
	pSelectObject.Call(dc, oldF)
}

func (h *hudWindow) paint(hdc uintptr) {
	h.state.mu.Lock()
	snap := h.state.hudSnapshot
	wf := append([]hudBar(nil), h.state.waterfall...)
	logs := append([]string(nil), h.state.logs...)
	h.state.dirty = false
	h.state.mu.Unlock()

	ht := int32(hudCompactH)
	rad := int32(hudCompactRad)
	if snap.expanded {
		ht = hudExpandedH
		rad = hudExpandedRad
	}

	memDC, _, _ := pCreateCompatibleDC.Call(hdc)
	bmp, _, _ := pCreateCompatibleBitmap.Call(hdc, uintptr(hudWidth), uintptr(ht))
	oldBmp, _, _ := pSelectObject.Call(memDC, bmp)
	pSetBkMode.Call(memDC, transparentBk)

	// Main surface
	fillRounded(memDC, winRect{0, 0, hudWidth, ht}, rad, rgb(16, 21, 28), rgb(48, 62, 82))

	// Top capsule bar (0..54)
	drawCircle(memDC, 24, 27, 6, snap.accentColor)
	drawText(memDC, h.fontBold, "SkyDrift", winRect{38, 12, 108, 42}, rgb(238, 244, 250), dtLeft|dtVCenter|dtSingleLine)
	drawText(memDC, h.fontMain, snap.statusText, winRect{112, 12, 312, 42}, rgb(176, 192, 210), dtLeft|dtVCenter|dtSingleLine|dtEndEllipsis)

	// 8-bar live audio equalizer (318..366)
	for i := range 8 {
		v := snap.bars[(snap.barIdx+i)%8]
		if snap.muted {
			v = 0.05
		}
		barH := max(int32(3), int32(v*22))
		x := int32(318 + i*6)
		barCol := rgb(71, 85, 105)
		if !snap.muted && snap.voiced {
			barCol = rgb(52, 211, 153)
		} else if !snap.muted && v > 0.15 {
			barCol = rgb(56, 189, 248)
		}
		fillRounded(memDC, winRect{x, 27 - barH/2, x + 4, 27 + (barH+1)/2}, 2, barCol, 0)
	}

	// Interactive buttons on capsule
	micLabel := "麦开"
	micFill := rgb(24, 58, 52)
	micText := rgb(110, 231, 183)
	if snap.muted {
		micLabel = "静音"
		micFill = rgb(36, 44, 56)
		micText = rgb(160, 174, 192)
	}
	expLabel := "时序 ▾"
	if snap.expanded {
		expLabel = "收起 ▴"
	}

	h.buttons = []hudHitBox{
		{id: "mic", rect: winRect{376, 13, 424, 41}},
		{id: "stop", rect: winRect{430, 13, 476, 41}},
		{id: "expand", rect: winRect{482, 13, 538, 41}},
		{id: "close", rect: winRect{544, 13, 568, 41}},
	}
	drawBtn := func(id, label string, r winRect, bg, fg uintptr) {
		if snap.hoverID == id {
			bg = rgb(52, 66, 84)
		}
		fillRounded(memDC, r, 10, bg, rgb(62, 78, 98))
		drawText(memDC, h.fontSm, label, r, fg, dtCenter|dtVCenter|dtSingleLine)
	}
	drawBtn("mic", micLabel, h.buttons[0].rect, micFill, micText)
	drawBtn("stop", "急停", h.buttons[1].rect, rgb(64, 28, 36), rgb(252, 165, 165))
	drawBtn("expand", expLabel, h.buttons[2].rect, rgb(28, 38, 52), rgb(147, 197, 253))
	drawBtn("close", "×", h.buttons[3].rect, rgb(28, 34, 44), rgb(148, 163, 184))

	if snap.expanded {
		// Divider
		fillRounded(memDC, winRect{16, 54, hudWidth - 16, 55}, 0, rgb(40, 52, 68), 0)

		// KPI strip (64..114)
		fmtMs := func(v float64) string {
			if v <= 0 {
				return "--"
			}
			return fmt.Sprintf("%.0fms", v)
		}
		kpis := []struct {
			title, val string
			col        uintptr
		}{
			{"T1 首动作", fmtMs(snap.t1Ms), rgb(110, 231, 183)},
			{"T2 总耗时", fmtMs(snap.t2Ms), rgb(124, 196, 250)},
			{"SSIM 命中", fmt.Sprintf("%d/%d", snap.ssimHits, snap.ssimTotal), rgb(251, 191, 36)},
			{"最近意图", snap.intent, rgb(196, 181, 253)},
			{"执行步数", fmt.Sprintf("%d", snap.steps), rgb(226, 232, 240)},
		}
		cardW := int32(104)
		for i, k := range kpis {
			x0 := int32(16) + int32(i)*(cardW+7)
			fillRounded(memDC, winRect{x0, 64, x0 + cardW, 114}, 10, rgb(23, 31, 42), rgb(44, 56, 72))
			drawText(memDC, h.fontSm, k.title, winRect{x0 + 8, 69, x0 + cardW - 6, 86}, rgb(143, 161, 181), dtLeft|dtSingleLine)
			drawText(memDC, h.fontBold, k.val, winRect{x0 + 8, 88, x0 + cardW - 6, 110}, k.col, dtLeft|dtSingleLine)
		}

		// Timing Waterfall section (124..288)
		fillRounded(memDC, winRect{16, 124, hudWidth - 16, 288}, 10, rgb(20, 27, 36), rgb(42, 54, 70))
		drawText(memDC, h.fontBold, "交互时序瀑布 (VAD · Intent · Cap/SSIM · VLM · Exec)", winRect{26, 132, 460, 150}, rgb(195, 208, 224), dtLeft|dtSingleLine)
		if len(wf) == 0 {
			drawText(memDC, h.fontSm, "发起语音指令后，这里实时展示各阶段毫秒耗时", winRect{26, 190, hudWidth - 26, 215}, rgb(120, 138, 158), dtCenter|dtSingleLine)
		} else {
			maxRows := min(6, len(wf))
			for i := range maxRows {
				row := wf[i]
				y := int32(156 + i*21)
				drawText(memDC, h.fontMono, row.label, winRect{26, y, 160, y + 17}, rgb(210, 222, 236), dtLeft|dtVCenter|dtSingleLine|dtEndEllipsis)
				trackX, trackW := int32(166), int32(332)
				fillRounded(memDC, winRect{trackX, y + 2, trackX + trackW, y + 15}, 4, rgb(13, 18, 25), rgb(36, 46, 60))
				scale := math.Max(1200.0, row.total)
				curX := trackX + 1
				for _, seg := range row.segs {
					if seg.ms <= 0 {
						continue
					}
					w := max(int32(4), int32((seg.ms/scale)*float64(trackW-2)))
					if curX+w > trackX+trackW-1 {
						w = trackX + trackW - 1 - curX
					}
					if w > 0 {
						fillRounded(memDC, winRect{curX, y + 3, curX + w, y + 14}, 3, seg.color, 0)
						curX += w
					}
				}
				drawText(memDC, h.fontMono, fmt.Sprintf("%.0fms", row.total), winRect{504, y, hudWidth - 24, y + 17}, rgb(160, 176, 196), dtRight|dtVCenter|dtSingleLine)
			}
		}

		// Live Event Log section (298..442)
		fillRounded(memDC, winRect{16, 298, hudWidth - 16, 442}, 10, rgb(20, 27, 36), rgb(42, 54, 70))
		drawText(memDC, h.fontBold, "实时交互明细", winRect{26, 306, 220, 324}, rgb(195, 208, 224), dtLeft|dtSingleLine)
		if len(logs) == 0 {
			drawText(memDC, h.fontSm, "等待事件…", winRect{26, 360, hudWidth - 26, 385}, rgb(120, 138, 158), dtCenter|dtSingleLine)
		} else {
			maxLogs := min(6, len(logs))
			for i := range maxLogs {
				y := int32(328 + i*18)
				drawText(memDC, h.fontMono, logs[i], winRect{26, y, hudWidth - 26, y + 17}, rgb(168, 184, 204), dtLeft|dtVCenter|dtSingleLine|dtEndEllipsis)
			}
		}
	}

	pBitBlt.Call(hdc, 0, 0, uintptr(hudWidth), uintptr(ht), memDC, 0, 0, srcCopy)
	pSelectObject.Call(memDC, oldBmp)
	pDeleteObject.Call(bmp)
	pDeleteDC.Call(memDC)
}

func hitTest(buttons []hudHitBox, x, y int32) string {
	for _, b := range buttons {
		if x >= b.rect.Left && x <= b.rect.Right && y >= b.rect.Top && y <= b.rect.Bottom {
			return b.id
		}
	}
	return ""
}

func hudWndProc(hwnd uintptr, msg uint32, wParam, lParam uintptr) uintptr {
	activeHUDMu.Lock()
	h := activeHUD
	activeHUDMu.Unlock()
	if h == nil {
		r, _, _ := pDefWindowProcW.Call(hwnd, uintptr(msg), wParam, lParam)
		return r
	}
	switch msg {
	case wmMouseActivate:
		return maNoActivate
	case wmEraseBkgnd:
		return 1
	case wmTimer:
		h.state.mu.Lock()
		dirty := h.state.dirty
		h.state.mu.Unlock()
		if dirty {
			pInvalidateRect.Call(hwnd, 0, 0)
		}
		return 0
	case wmMouseMove:
		x := int32(int16(lParam & 0xFFFF))
		y := int32(int16((lParam >> 16) & 0xFFFF))
		id := hitTest(h.buttons, x, y)
		h.state.mu.Lock()
		changed := h.state.hoverID != id
		h.state.hoverID = id
		h.state.mu.Unlock()
		if changed {
			pInvalidateRect.Call(hwnd, 0, 0)
		}
		return 0
	case wmLButtonDown:
		x := int32(int16(lParam & 0xFFFF))
		y := int32(int16((lParam >> 16) & 0xFFFF))
		switch hitTest(h.buttons, x, y) {
		case "mic":
			next := !h.muted.Load()
			h.muted.Store(next)
			h.state.mu.Lock()
			h.state.muted = next
			if next {
				h.state.statusText = "麦克风已静音"
			} else {
				h.state.statusText = "待命 · 监听中"
			}
			h.state.dirty = true
			h.state.mu.Unlock()
			pInvalidateRect.Call(hwnd, 0, 0)
		case "stop":
			if h.onStop != nil {
				h.onStop()
			}
		case "expand":
			h.state.mu.Lock()
			h.state.expanded = !h.state.expanded
			h.state.dirty = true
			h.state.mu.Unlock()
			h.resize()
		case "close":
			if h.onClose != nil {
				h.onClose()
			}
			pDestroyWindow.Call(hwnd)
		default:
			pReleaseCapture.Call()
			pSendMessageW.Call(hwnd, wmNCLButtonDown, htCaption, 0)
		}
		return 0
	case wmPaint:
		var ps winPaintStruct
		hdc, _, _ := pBeginPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
		if hdc != 0 {
			h.paint(hdc)
			pEndPaint.Call(hwnd, uintptr(unsafe.Pointer(&ps)))
		}
		return 0
	case wmDestroy:
		pKillTimer.Call(hwnd, hudTimerID)
		pPostQuitMessage.Call(0)
		return 0
	}
	r, _, _ := pDefWindowProcW.Call(hwnd, uintptr(msg), wParam, lParam)
	return r
}

// ServeHUD runs SkyDrift in realtime mode with a native Windows topmost floating HUD.
// The HUD uses WS_EX_NOACTIVATE (never steals focus) and WDA_EXCLUDEFROMCAPTURE
// (invisible to desktop screenshots and H.264 screen capture).
func (o Options) ServeHUD(parent context.Context, mic, speak bool) error {
	ctx, cancel := context.WithCancel(parent)
	defer cancel()

	state := newHUDState()
	var muted atomic.Bool
	o.micMuted = &muted
	o.onMic = state.recordMic
	o.onEvent = state.applyEvent

	pr, pw := io.Pipe()
	var writeMu sync.Mutex
	sendJSONL := func(v map[string]any) {
		data, err := json.Marshal(v)
		if err != nil {
			return
		}
		writeMu.Lock()
		_, _ = pw.Write(append(data, '\n'))
		writeMu.Unlock()
	}

	rtDone := make(chan error, 1)
	go func() {
		rtDone <- o.Realtime(ctx, mic, false, speak, pr, nil)
	}()

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	className, _ := syscall.UTF16PtrFromString("SkyDriftNativeHUD")
	title, _ := syscall.UTF16PtrFromString("SkyDrift")
	hInst, _, _ := pGetModuleHandleW.Call(0)
	cursorArrow, _, _ := pLoadCursorW.Call(0, 32512)

	wc := winWndClassEx{
		CbSize:        uint32(unsafe.Sizeof(winWndClassEx{})),
		LpfnWndProc:   syscall.NewCallback(hudWndProc),
		HInstance:     hInst,
		HCursor:       cursorArrow,
		LpszClassName: className,
	}
	pRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc)))

	screenW, _, _ := pGetSystemMetrics.Call(0)
	posX := max(int32(16), (int32(screenW)-hudWidth)/2)
	posY := int32(18)

	hwnd, _, err := pCreateWindowExW.Call(
		wsExTopmost|wsExToolWindow|wsExLayered|wsExNoActivate,
		uintptr(unsafe.Pointer(className)),
		uintptr(unsafe.Pointer(title)),
		wsPopup,
		uintptr(posX), uintptr(posY), uintptr(hudWidth), uintptr(hudCompactH),
		0, 0, hInst, 0,
	)
	if hwnd == 0 {
		cancel()
		_ = pw.Close()
		return fmt.Errorf("create native HUD window failed: %w", err)
	}

	hud := &hudWindow{
		hwnd:     hwnd,
		state:    state,
		muted:    &muted,
		fontMain: createHUDFont(14, 400, "Microsoft YaHei UI"),
		fontBold: createHUDFont(14, 700, "Microsoft YaHei UI"),
		fontSm:   createHUDFont(12, 500, "Microsoft YaHei UI"),
		fontMono: createHUDFont(12, 400, "Consolas"),
		onStop: func() {
			state.mu.Lock()
			id := state.activeID
			state.mu.Unlock()
			if id != "" {
				sendJSONL(map[string]any{
					"type":        "response.pause",
					"event_id":    rand.Text(),
					"response_id": id,
				})
			}
		},
		onClose: func() {
			cancel()
			_ = pw.Close()
		},
	}
	defer func() {
		pDeleteObject.Call(hud.fontMain)
		pDeleteObject.Call(hud.fontBold)
		pDeleteObject.Call(hud.fontSm)
		pDeleteObject.Call(hud.fontMono)
	}()

	activeHUDMu.Lock()
	activeHUD = hud
	activeHUDMu.Unlock()
	defer func() {
		activeHUDMu.Lock()
		activeHUD = nil
		activeHUDMu.Unlock()
	}()

	pSetLayeredWindowAttrs.Call(hwnd, 0, 240, lwaAlpha)
	pSetWindowDisplayAffinity.Call(hwnd, wdaExcludeCap)
	hud.applyRegion()
	pShowWindow.Call(hwnd, swShowNA)
	pSetTimer.Call(hwnd, hudTimerID, hudTimerMs, 0)

	go func() {
		select {
		case <-ctx.Done():
		case <-rtDone:
			cancel()
		}
		_ = pw.Close()
		pPostMessageW.Call(hwnd, wmClose, 0, 0)
	}()

	var msg winMsg
	for {
		ret, _, _ := pGetMessageW.Call(uintptr(unsafe.Pointer(&msg)), 0, 0, 0)
		if int32(ret) <= 0 {
			break
		}
		pTranslateMessage.Call(uintptr(unsafe.Pointer(&msg)))
		pDispatchMessageW.Call(uintptr(unsafe.Pointer(&msg)))
	}
	cancel()
	_ = pw.Close()
	select {
	case rtErr := <-rtDone:
		return rtErr
	default:
		return nil
	}
}

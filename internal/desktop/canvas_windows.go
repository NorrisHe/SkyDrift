package desktop

import (
	"math"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	uiUser32  = windows.NewLazySystemDLL("user32.dll")
	uiGdi32   = windows.NewLazySystemDLL("gdi32.dll")
	uiKernel  = windows.NewLazySystemDLL("kernel32.dll")
	uiShell32 = windows.NewLazySystemDLL("shell32.dll")
	uiDwmapi  = windows.NewLazySystemDLL("dwmapi.dll")

	pSetProcessDpiAwarenessCtx = uiUser32.NewProc("SetProcessDpiAwarenessContext")
	pGetDpiForWindow           = uiUser32.NewProc("GetDpiForWindow")
	pGetDpiForSystem           = uiUser32.NewProc("GetDpiForSystem")
	pRegisterClassExW          = uiUser32.NewProc("RegisterClassExW")
	pCreateWindowExW           = uiUser32.NewProc("CreateWindowExW")
	pDestroyWindow             = uiUser32.NewProc("DestroyWindow")
	pShowWindow                = uiUser32.NewProc("ShowWindow")
	pSetForegroundWindow       = uiUser32.NewProc("SetForegroundWindow")
	pIsWindowVisible           = uiUser32.NewProc("IsWindowVisible")
	pSetWindowPos              = uiUser32.NewProc("SetWindowPos")
	pUpdateLayeredWindow       = uiUser32.NewProc("UpdateLayeredWindow")
	pSetWindowDisplayAffinity  = uiUser32.NewProc("SetWindowDisplayAffinity")
	pDefWindowProcW            = uiUser32.NewProc("DefWindowProcW")
	pCallWindowProcW           = uiUser32.NewProc("CallWindowProcW")
	pGetWindowLongPtrW         = uiUser32.NewProc("GetWindowLongPtrW")
	pSetWindowLongPtrW         = uiUser32.NewProc("SetWindowLongPtrW")
	pGetMessageW               = uiUser32.NewProc("GetMessageW")
	pTranslateMessage          = uiUser32.NewProc("TranslateMessage")
	pDispatchMessageW          = uiUser32.NewProc("DispatchMessageW")
	pPostQuitMessage           = uiUser32.NewProc("PostQuitMessage")
	pPostMessageW              = uiUser32.NewProc("PostMessageW")
	pSendMessageW              = uiUser32.NewProc("SendMessageW")
	pInvalidateRect            = uiUser32.NewProc("InvalidateRect")
	pBeginPaint                = uiUser32.NewProc("BeginPaint")
	pEndPaint                  = uiUser32.NewProc("EndPaint")
	pDrawTextW                 = uiUser32.NewProc("DrawTextW")
	pSetTimer                  = uiUser32.NewProc("SetTimer")
	pKillTimer                 = uiUser32.NewProc("KillTimer")
	pLoadCursorW               = uiUser32.NewProc("LoadCursorW")
	pReleaseCapture            = uiUser32.NewProc("ReleaseCapture")
	pGetSystemMetrics          = uiUser32.NewProc("GetSystemMetrics")
	pGetClientRect             = uiUser32.NewProc("GetClientRect")
	pGetWindowRect             = uiUser32.NewProc("GetWindowRect")
	pMoveWindow                = uiUser32.NewProc("MoveWindow")
	pGetWindowTextW            = uiUser32.NewProc("GetWindowTextW")
	pSetWindowTextW            = uiUser32.NewProc("SetWindowTextW")
	pGetCursorPos              = uiUser32.NewProc("GetCursorPos")
	pCreatePopupMenu           = uiUser32.NewProc("CreatePopupMenu")
	pAppendMenuW               = uiUser32.NewProc("AppendMenuW")
	pTrackPopupMenu            = uiUser32.NewProc("TrackPopupMenu")
	pDestroyMenu               = uiUser32.NewProc("DestroyMenu")
	pCreateIconIndirect        = uiUser32.NewProc("CreateIconIndirect")
	pDestroyIcon               = uiUser32.NewProc("DestroyIcon")
	pGetDC                     = uiUser32.NewProc("GetDC")
	pReleaseDC                 = uiUser32.NewProc("ReleaseDC")
	pGetModuleHandleW          = uiKernel.NewProc("GetModuleHandleW")
	pCreateCompatibleDC        = uiGdi32.NewProc("CreateCompatibleDC")
	pCreateDIBSection          = uiGdi32.NewProc("CreateDIBSection")
	pCreateBitmap              = uiGdi32.NewProc("CreateBitmap")
	pSelectObject              = uiGdi32.NewProc("SelectObject")
	pDeleteObject              = uiGdi32.NewProc("DeleteObject")
	pDeleteDC                  = uiGdi32.NewProc("DeleteDC")
	pBitBlt                    = uiGdi32.NewProc("BitBlt")
	pCreateSolidBrush          = uiGdi32.NewProc("CreateSolidBrush")
	pCreateFontW               = uiGdi32.NewProc("CreateFontW")
	pSetBkMode                 = uiGdi32.NewProc("SetBkMode")
	pSetBkColor                = uiGdi32.NewProc("SetBkColor")
	pSetTextColor              = uiGdi32.NewProc("SetTextColor")
	pGdiFlush                  = uiGdi32.NewProc("GdiFlush")
	pShellNotifyIconW          = uiShell32.NewProc("Shell_NotifyIconW")
	pDwmSetWindowAttribute     = uiDwmapi.NewProc("DwmSetWindowAttribute")
)

type rgbaColor struct{ R, G, B, A uint8 }

func colRGB(r, g, b uint8) rgbaColor     { return rgbaColor{r, g, b, 255} }
func colRGBA(r, g, b, a uint8) rgbaColor { return rgbaColor{r, g, b, a} }
func (c rgbaColor) colorRef() uintptr    { return uintptr(uint32(c.R) | uint32(c.G)<<8 | uint32(c.B)<<16) }

type winRect struct {
	Left, Top, Right, Bottom int32
}

type winPoint struct {
	X, Y int32
}

type winSize struct {
	CX, CY int32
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

type bitmapInfoHeader struct {
	BiSize          uint32
	BiWidth         int32
	BiHeight        int32
	BiPlanes        uint16
	BiBitCount      uint16
	BiCompression   uint32
	BiSizeImage     uint32
	BiXPelsPerMeter int32
	BiYPelsPerMeter int32
	BiClrUsed       uint32
	BiClrImportant  uint32
}

type blendFunction struct {
	BlendOp             byte
	BlendFlags          byte
	SourceConstantAlpha byte
	AlphaFormat         byte
}

type iconInfo struct {
	FIcon    int32
	XHotspot uint32
	YHotspot uint32
	HbmMask  uintptr
	HbmColor uintptr
}

func enablePerMonitorDPI() {
	// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (HANDLE)-4
	const perMonitorV2 = ^uintptr(3)
	if pSetProcessDpiAwarenessCtx.Find() == nil {
		pSetProcessDpiAwarenessCtx.Call(perMonitorV2)
	}
}

func windowDPI(hwnd uintptr) int32 {
	if hwnd != 0 && pGetDpiForWindow.Find() == nil {
		if d, _, _ := pGetDpiForWindow.Call(hwnd); d >= 96 {
			return int32(d)
		}
	}
	if pGetDpiForSystem.Find() == nil {
		if d, _, _ := pGetDpiForSystem.Call(); d >= 96 {
			return int32(d)
		}
	}
	return 96
}

func dip(v int32, dpi int32) int32 {
	return int32(math.Round(float64(v) * float64(dpi) / 96.0))
}

func dipRect(l, t, r, b, dpi int32) winRect {
	return winRect{dip(l, dpi), dip(t, dpi), dip(r, dpi), dip(b, dpi)}
}

func enableDarkTitleBar(hwnd uintptr) {
	if pDwmSetWindowAttribute.Find() != nil {
		return
	}
	val := int32(1)
	// DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Windows 11 / 10 20H1+)
	pDwmSetWindowAttribute.Call(hwnd, 20, uintptr(unsafe.Pointer(&val)), unsafe.Sizeof(val))
}

func makeFont(px int32, dpi int32, weight int32, face string) uintptr {
	name, _ := syscall.UTF16PtrFromString(face)
	h := -dip(px, dpi)
	f, _, _ := pCreateFontW.Call(
		uintptr(uint32(h)), 0, 0, 0, uintptr(weight),
		0, 0, 0, 1, 0, 0, 5, 0, // CLEARTYPE_QUALITY = 5
		uintptr(unsafe.Pointer(name)),
	)
	return f
}

// dibCanvas is a native-DPI 32-bit BGRA offscreen surface combining analytical
// SDF anti-aliased shapes with native ClearType GDI text rendering.
type dibCanvas struct {
	w, h   int
	dc     uintptr
	bmp    uintptr
	oldBmp uintptr
	pix    []byte
}

func newDIBCanvas(refDC uintptr, w, h int) *dibCanvas {
	if w < 1 {
		w = 1
	}
	if h < 1 {
		h = 1
	}
	dc, _, _ := pCreateCompatibleDC.Call(refDC)
	hdr := bitmapInfoHeader{
		BiSize:     uint32(unsafe.Sizeof(bitmapInfoHeader{})),
		BiWidth:    int32(w),
		BiHeight:   -int32(h), // top-down
		BiPlanes:   1,
		BiBitCount: 32,
	}
	var bits unsafe.Pointer
	bmp, _, _ := pCreateDIBSection.Call(dc, uintptr(unsafe.Pointer(&hdr)), 0, uintptr(unsafe.Pointer(&bits)), 0, 0)
	if bmp == 0 || bits == nil {
		pDeleteDC.Call(dc)
		return nil
	}
	old, _, _ := pSelectObject.Call(dc, bmp)
	pSetBkMode.Call(dc, 1) // TRANSPARENT
	return &dibCanvas{
		w: w, h: h, dc: dc, bmp: bmp, oldBmp: old,
		pix: unsafe.Slice((*byte)(bits), w*h*4),
	}
}

func (c *dibCanvas) close() {
	if c == nil {
		return
	}
	pSelectObject.Call(c.dc, c.oldBmp)
	pDeleteObject.Call(c.bmp)
	pDeleteDC.Call(c.dc)
}

func (c *dibCanvas) clear(col rgbaColor) {
	for i := 0; i < len(c.pix); i += 4 {
		c.pix[i] = col.B
		c.pix[i+1] = col.G
		c.pix[i+2] = col.R
		c.pix[i+3] = col.A
	}
}

func (c *dibCanvas) blendPixel(x, y int, col rgbaColor, cov float64) {
	if x < 0 || y < 0 || x >= c.w || y >= c.h || cov <= 0 {
		return
	}
	a := (float64(col.A) / 255.0) * cov
	if a <= 0.001 {
		return
	}
	off := (y*c.w + x) * 4
	if a >= 0.999 {
		c.pix[off] = col.B
		c.pix[off+1] = col.G
		c.pix[off+2] = col.R
		c.pix[off+3] = 255
		return
	}
	inv := 1.0 - a
	c.pix[off] = uint8(float64(col.B)*a + float64(c.pix[off])*inv)
	c.pix[off+1] = uint8(float64(col.G)*a + float64(c.pix[off+1])*inv)
	c.pix[off+2] = uint8(float64(col.R)*a + float64(c.pix[off+2])*inv)
	c.pix[off+3] = 255
}

func sdfRoundRect(px, py, cx, cy, hx, hy, r float64) float64 {
	qx := math.Abs(px-cx) - (hx - r)
	qy := math.Abs(py-cy) - (hy - r)
	ox := math.Max(qx, 0)
	oy := math.Max(qy, 0)
	return math.Hypot(ox, oy) + math.Min(math.Max(qx, qy), 0) - r
}

func (c *dibCanvas) roundRect(r winRect, radius float64, fill rgbaColor, border rgbaColor, borderW float64) {
	w := float64(r.Right - r.Left)
	h := float64(r.Bottom - r.Top)
	if w <= 0 || h <= 0 {
		return
	}
	rad := math.Min(radius, math.Min(w, h)/2.0)
	cx := float64(r.Left) + w/2.0
	cy := float64(r.Top) + h/2.0
	hx, hy := w/2.0, h/2.0

	x0 := max(0, int(r.Left)-1)
	y0 := max(0, int(r.Top)-1)
	x1 := min(c.w, int(r.Right)+2)
	y1 := min(c.h, int(r.Bottom)+2)

	for y := y0; y < y1; y++ {
		py := float64(y) + 0.5
		for x := x0; x < x1; x++ {
			px := float64(x) + 0.5
			d := sdfRoundRect(px, py, cx, cy, hx, hy, rad)
			if d > 1.0 {
				continue
			}
			cov := math.Max(0, math.Min(1, 0.5-d))
			if fill.A > 0 {
				c.blendPixel(x, y, fill, cov)
			}
			if border.A > 0 && borderW > 0 {
				innerCov := math.Max(0, math.Min(1, 0.5-(d+borderW)))
				ringCov := cov - innerCov
				if ringCov > 0 {
					c.blendPixel(x, y, border, ringCov)
				}
			}
		}
	}
}

func (c *dibCanvas) circle(cx, cy, rad float64, col rgbaColor) {
	x0 := max(0, int(math.Floor(cx-rad-1)))
	y0 := max(0, int(math.Floor(cy-rad-1)))
	x1 := min(c.w, int(math.Ceil(cx+rad+2)))
	y1 := min(c.h, int(math.Ceil(cy+rad+2)))
	for y := y0; y < y1; y++ {
		dy := float64(y) + 0.5 - cy
		for x := x0; x < x1; x++ {
			dx := float64(x) + 0.5 - cx
			d := math.Hypot(dx, dy) - rad
			if d < 1.0 {
				cov := math.Max(0, math.Min(1, 0.5-d))
				c.blendPixel(x, y, col, cov)
			}
		}
	}
}

func (c *dibCanvas) ring(cx, cy, rad, thickness float64, col rgbaColor) {
	outer := rad + thickness/2.0
	inner := math.Max(0, rad-thickness/2.0)
	x0 := max(0, int(math.Floor(cx-outer-1)))
	y0 := max(0, int(math.Floor(cy-outer-1)))
	x1 := min(c.w, int(math.Ceil(cx+outer+2)))
	y1 := min(c.h, int(math.Ceil(cy+outer+2)))
	for y := y0; y < y1; y++ {
		dy := float64(y) + 0.5 - cy
		for x := x0; x < x1; x++ {
			dx := float64(x) + 0.5 - cx
			r := math.Hypot(dx, dy)
			distOut := r - outer
			distIn := inner - r
			d := math.Max(distOut, distIn)
			if d < 1.0 {
				cov := math.Max(0, math.Min(1, 0.5-d))
				c.blendPixel(x, y, col, cov)
			}
		}
	}
}

// roundRectShimmer draws a subtle traveling specular highlight along the border
// of a rounded capsule to convey active inference or listening state.
func (c *dibCanvas) roundRectShimmer(r winRect, radius, borderW, sweepX, sweepW float64, col rgbaColor) {
	w := float64(r.Right - r.Left)
	h := float64(r.Bottom - r.Top)
	if w <= 0 || h <= 0 || sweepW <= 0 {
		return
	}
	rad := math.Min(radius, math.Min(w, h)/2.0)
	cx := float64(r.Left) + w/2.0
	cy := float64(r.Top) + h/2.0
	hx, hy := w/2.0, h/2.0

	x0 := max(0, int(math.Floor(sweepX-sweepW)))
	x1 := min(c.w, int(math.Ceil(sweepX+sweepW)))
	y0 := max(0, int(r.Top)-1)
	y1 := min(c.h, int(r.Bottom)+2)
	for y := y0; y < y1; y++ {
		py := float64(y) + 0.5
		for x := x0; x < x1; x++ {
			px := float64(x) + 0.5
			d := sdfRoundRect(px, py, cx, cy, hx, hy, rad)
			if d > 1.0 || d < -borderW-1.0 {
				continue
			}
			cov := math.Max(0, math.Min(1, 0.5-d))
			innerCov := math.Max(0, math.Min(1, 0.5-(d+borderW)))
			ringCov := cov - innerCov
			if ringCov <= 0 {
				continue
			}
			falloff := 1.0 - math.Abs(px-sweepX)/sweepW
			if falloff > 0 {
				c.blendPixel(x, y, col, ringCov*falloff*falloff)
			}
		}
	}
}

func (c *dibCanvas) line(x0, y0, x1, y1, thickness float64, col rgbaColor) {
	half := thickness / 2.0
	dx, dy := x1-x0, y1-y0
	lenSq := dx*dx + dy*dy
	minX := max(0, int(math.Floor(math.Min(x0, x1)-half-1)))
	maxX := min(c.w, int(math.Ceil(math.Max(x0, x1)+half+2)))
	minY := max(0, int(math.Floor(math.Min(y0, y1)-half-1)))
	maxY := min(c.h, int(math.Ceil(math.Max(y0, y1)+half+2)))
	for y := minY; y < maxY; y++ {
		py := float64(y) + 0.5
		for x := minX; x < maxX; x++ {
			px := float64(x) + 0.5
			t := 0.0
			if lenSq > 1e-6 {
				t = math.Max(0, math.Min(1, ((px-x0)*dx+(py-y0)*dy)/lenSq))
			}
			d := math.Hypot(px-(x0+t*dx), py-(y0+t*dy)) - half
			if d < 1.0 {
				cov := math.Max(0, math.Min(1, 0.5-d))
				c.blendPixel(x, y, col, cov)
			}
		}
	}
}

func (c *dibCanvas) drawMicIcon(cx, cy, sc float64, muted bool, col rgbaColor) {
	// Capsule body
	r := winRect{
		int32(math.Round(cx - 2.6*sc)), int32(math.Round(cy - 6.0*sc)),
		int32(math.Round(cx + 2.6*sc)), int32(math.Round(cy + 1.2*sc)),
	}
	c.roundRect(r, 2.6*sc, col, colRGBA(0, 0, 0, 0), 0)
	// U-cradle (bottom arc approximated with crisp thick segments)
	c.line(cx-4.6*sc, cy-1.2*sc, cx-4.6*sc, cy+1.0*sc, 1.4*sc, col)
	c.line(cx+4.6*sc, cy-1.2*sc, cx+4.6*sc, cy+1.0*sc, 1.4*sc, col)
	c.line(cx-4.5*sc, cy+1.0*sc, cx-2.2*sc, cy+3.4*sc, 1.4*sc, col)
	c.line(cx+4.5*sc, cy+1.0*sc, cx+2.2*sc, cy+3.4*sc, 1.4*sc, col)
	c.line(cx-2.2*sc, cy+3.4*sc, cx+2.2*sc, cy+3.4*sc, 1.4*sc, col)
	// Stand + base
	c.line(cx, cy+3.4*sc, cx, cy+6.0*sc, 1.4*sc, col)
	c.line(cx-2.8*sc, cy+6.0*sc, cx+2.8*sc, cy+6.0*sc, 1.4*sc, col)
	if muted {
		c.line(cx-5.8*sc, cy-5.5*sc, cx+5.8*sc, cy+5.8*sc, 1.8*sc, colRGB(255, 84, 104))
	}
}

func (c *dibCanvas) drawStopIcon(cx, cy, sc float64, col rgbaColor) {
	h := 4.3 * sc
	r := winRect{
		int32(math.Round(cx - h)), int32(math.Round(cy - h)),
		int32(math.Round(cx + h)), int32(math.Round(cy + h)),
	}
	c.roundRect(r, 2.2*sc, col, colRGBA(0, 0, 0, 0), 0)
}

func (c *dibCanvas) drawGridIcon(cx, cy, sc float64, col rgbaColor) {
	gap := 1.4 * sc
	sz := 4.2 * sc
	for _, ox := range []float64{-gap - sz, gap} {
		for _, oy := range []float64{-gap - sz, gap} {
			r := winRect{
				int32(math.Round(cx + ox)), int32(math.Round(cy + oy)),
				int32(math.Round(cx + ox + sz)), int32(math.Round(cy + oy + sz)),
			}
			c.roundRect(r, 1.2*sc, col, colRGBA(0, 0, 0, 0), 0)
		}
	}
}

func (c *dibCanvas) drawHideIcon(cx, cy, sc float64, col rgbaColor) {
	c.line(cx-4.5*sc, cy, cx+4.5*sc, cy, 1.7*sc, col)
}

func (c *dibCanvas) drawText(font uintptr, text string, r winRect, col rgbaColor, flags uintptr) {
	u16, err := syscall.UTF16FromString(text)
	if err != nil || len(u16) <= 1 {
		return
	}
	oldF, _, _ := pSelectObject.Call(c.dc, font)
	pSetTextColor.Call(c.dc, col.colorRef())
	pDrawTextW.Call(c.dc, uintptr(unsafe.Pointer(&u16[0])), uintptr(len(u16)-1), uintptr(unsafe.Pointer(&r)), flags)
	pSelectObject.Call(c.dc, oldF)
}

// finalizeLayeredMask applies a smooth anti-aliased rounded-rect alpha mask
// (with subtle drop shadow) and premultiplies BGRA for UpdateLayeredWindow.
func (c *dibCanvas) finalizeLayeredMask(box winRect, radius float64, bodyAlpha uint8) {
	pGdiFlush.Call()
	w := float64(box.Right - box.Left)
	h := float64(box.Bottom - box.Top)
	rad := math.Min(radius, math.Min(w, h)/2.0)
	cx := float64(box.Left) + w/2.0
	cy := float64(box.Top) + h/2.0
	hx, hy := w/2.0, h/2.0
	alphaScale := float64(bodyAlpha) / 255.0

	for y := 0; y < c.h; y++ {
		py := float64(y) + 0.5
		for x := 0; x < c.w; x++ {
			px := float64(x) + 0.5
			d := sdfRoundRect(px, py, cx, cy, hx, hy, rad)
			off := (y*c.w + x) * 4
			if d <= 0.5 {
				cov := math.Max(0, math.Min(1, 0.5-d)) * alphaScale
				a := uint8(math.Round(cov * 255.0))
				c.pix[off] = uint8((uint32(c.pix[off]) * uint32(a)) / 255)
				c.pix[off+1] = uint8((uint32(c.pix[off+1]) * uint32(a)) / 255)
				c.pix[off+2] = uint8((uint32(c.pix[off+2]) * uint32(a)) / 255)
				c.pix[off+3] = a
			} else {
				// Soft drop shadow outside the pill.
				ds := sdfRoundRect(px, py-2.0, cx, cy, hx, hy, rad)
				if ds > 0 && ds < 10.0 {
					t := 1.0 - ds/10.0
					sa := uint8(math.Round(t * t * 90.0))
					c.pix[off] = 0
					c.pix[off+1] = 0
					c.pix[off+2] = 0
					c.pix[off+3] = sa
				} else {
					c.pix[off] = 0
					c.pix[off+1] = 0
					c.pix[off+2] = 0
					c.pix[off+3] = 0
				}
			}
		}
	}
}

// createTrayIcon builds a crisp 32x32 native HICON for the Windows system tray.
func createTrayIcon(running bool) uintptr {
	const sz = 32
	screenDC, _, _ := pGetDC.Call(0)
	defer pReleaseDC.Call(0, screenDC)
	cv := newDIBCanvas(screenDC, sz, sz)
	if cv == nil {
		return 0
	}
	defer cv.close()
	cv.clear(colRGBA(0, 0, 0, 0))
	ringCol := colRGB(94, 234, 212)
	dotCol := colRGB(52, 211, 153)
	if !running {
		ringCol = colRGB(100, 116, 139)
		dotCol = colRGB(148, 163, 184)
	}
	cv.roundRect(winRect{2, 2, sz - 2, sz - 2}, 9, colRGB(16, 22, 31), ringCol, 2.2)
	cv.circle(16, 16, 6.2, dotCol)
	cv.circle(16, 16, 2.6, colRGB(16, 22, 31))
	// Preserve alpha inside the rounded icon box.
	for y := 0; y < sz; y++ {
		for x := 0; x < sz; x++ {
			d := sdfRoundRect(float64(x)+0.5, float64(y)+0.5, 16, 16, 14, 14, 9)
			off := (y*sz + x) * 4
			if d > 0.5 {
				cv.pix[off+3] = 0
			} else {
				cov := math.Max(0, math.Min(1, 0.5-d))
				cv.pix[off+3] = uint8(math.Round(cov * 255))
			}
		}
	}
	mask, _, _ := pCreateBitmap.Call(sz, sz, 1, 1, 0)
	defer pDeleteObject.Call(mask)
	info := iconInfo{FIcon: 1, HbmMask: mask, HbmColor: cv.bmp}
	icon, _, _ := pCreateIconIndirect.Call(uintptr(unsafe.Pointer(&info)))
	return icon
}

package desktop

import (
	"image"
	"math"
	"runtime"
	"strconv"
	"sync"
	"syscall"
	"unsafe"
)

const (
	wmOverlayUpdate = 0x8000 + 21
	wmOverlayClose  = 0x8000 + 22
	dtWordBreak     = 0x00000010
	dtCalcRect      = 0x00000400
	maxAnnotations  = 24
)

type renderedAnnotation struct {
	Shape  string
	Points []image.Point // physical screen coordinates
	Label  string
	Color  rgbaColor
	Bg     rgbaColor
}

type annotationOverlay struct {
	mu           sync.Mutex
	started      bool
	ready        chan struct{}
	hwnd         uintptr
	font         uintptr
	dpi          int32
	items        []renderedAnnotation
	defaultColor rgbaColor
	defaultBg    rgbaColor
}

var screenOverlay = &annotationOverlay{
	defaultColor: colRGB(56, 189, 248), // #38BDF8 sky cyan
	defaultBg:    colRGB(15, 23, 42),   // #0F172A deep slate
}

func parseHexRGBA(hex string, fallback rgbaColor) rgbaColor {
	if len(hex) != 7 || hex[0] != '#' {
		return fallback
	}
	v, err := strconv.ParseUint(hex[1:], 16, 32)
	if err != nil {
		return fallback
	}
	return colRGB(uint8(v>>16), uint8(v>>8), uint8(v))
}

func applyAnnotation(a Annotation, pts []image.Point, size image.Point, screen image.Rectangle) error {
	screenOverlay.ensureStarted()

	screenOverlay.mu.Lock()
	if a.Clear {
		screenOverlay.items = nil
	}
	col := screenOverlay.defaultColor
	if a.Color != "" {
		col = parseHexRGBA(a.Color, col)
	}
	bg := screenOverlay.defaultBg
	if a.Bg != "" {
		bg = parseHexRGBA(a.Bg, bg)
	}
	if a.Shape == "style" {
		if a.Color != "" {
			screenOverlay.defaultColor = col
		}
		if a.Bg != "" {
			screenOverlay.defaultBg = bg
		}
		for i := range screenOverlay.items {
			if a.Color != "" {
				screenOverlay.items[i].Color = col
			}
			if a.Bg != "" {
				screenOverlay.items[i].Bg = bg
			}
		}
	} else {
		phys := make([]image.Point, len(pts))
		for i, p := range pts {
			phys[i] = physical(p, size, screen)
		}
		item := renderedAnnotation{
			Shape:  a.Shape,
			Points: phys,
			Label:  a.Label,
			Color:  col,
			Bg:     bg,
		}
		screenOverlay.items = append(screenOverlay.items, item)
		if len(screenOverlay.items) > maxAnnotations {
			screenOverlay.items = screenOverlay.items[len(screenOverlay.items)-maxAnnotations:]
		}
	}
	hwnd := screenOverlay.hwnd
	screenOverlay.mu.Unlock()

	if hwnd != 0 {
		pPostMessageW.Call(hwnd, wmOverlayUpdate, 0, 0)
	}
	return nil
}

func clearAnnotations() error {
	screenOverlay.mu.Lock()
	screenOverlay.items = nil
	hwnd := screenOverlay.hwnd
	screenOverlay.mu.Unlock()
	if hwnd != 0 {
		pPostMessageW.Call(hwnd, wmOverlayUpdate, 0, 0)
	}
	return nil
}

func closeAnnotations() {
	screenOverlay.mu.Lock()
	screenOverlay.items = nil
	hwnd := screenOverlay.hwnd
	screenOverlay.mu.Unlock()
	if hwnd != 0 {
		pPostMessageW.Call(hwnd, wmOverlayClose, 0, 0)
	}
}

func annotationCount() int {
	screenOverlay.mu.Lock()
	defer screenOverlay.mu.Unlock()
	return len(screenOverlay.items)
}

func (o *annotationOverlay) ensureStarted() {
	o.mu.Lock()
	if o.started {
		ready := o.ready
		o.mu.Unlock()
		<-ready
		return
	}
	o.started = true
	o.ready = make(chan struct{})
	ready := o.ready
	o.mu.Unlock()

	go o.runLoop(ready)
	<-ready
}

func (o *annotationOverlay) runLoop(ready chan struct{}) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	enablePerMonitorDPI()

	hInst, _, _ := pGetModuleHandleW.Call(0)
	clsName, _ := syscall.UTF16PtrFromString("SkyDriftAnnotationOverlay")
	title, _ := syscall.UTF16PtrFromString("SkyDrift Overlay")
	wc := winWndClassEx{
		CbSize:        uint32(unsafe.Sizeof(winWndClassEx{})),
		LpfnWndProc:   syscall.NewCallback(overlayWndProc),
		HInstance:     hInst,
		LpszClassName: clsName,
	}
	pRegisterClassExW.Call(uintptr(unsafe.Pointer(&wc)))

	b := bounds()
	if b.Empty() {
		b = image.Rect(0, 0, 1280, 720)
	}
	hwnd, _, _ := pCreateWindowExW.Call(
		wsExTopmost|wsExToolWindow|wsExLayered|wsExTransparent|wsExNoActivate,
		uintptr(unsafe.Pointer(clsName)),
		uintptr(unsafe.Pointer(title)),
		wsPopup,
		uintptr(int32(b.Min.X)), uintptr(int32(b.Min.Y)),
		uintptr(int32(b.Dx())), uintptr(int32(b.Dy())),
		0, 0, hInst, 0,
	)

	o.mu.Lock()
	o.hwnd = hwnd
	o.dpi = windowDPI(hwnd)
	o.font = makeFont(14, o.dpi, 600, "Segoe UI")
	o.mu.Unlock()

	if hwnd != 0 {
		pSetWindowDisplayAffinity.Call(hwnd, wdaExcludeCap)
	}
	close(ready)

	if hwnd == 0 {
		o.mu.Lock()
		o.started = false
		o.mu.Unlock()
		return
	}

	var msg winMsg
	for {
		r, _, _ := pGetMessageW.Call(uintptr(unsafe.Pointer(&msg)), 0, 0, 0)
		if int32(r) <= 0 {
			break
		}
		pTranslateMessage.Call(uintptr(unsafe.Pointer(&msg)))
		pDispatchMessageW.Call(uintptr(unsafe.Pointer(&msg)))
	}

	o.mu.Lock()
	if o.font != 0 {
		pDeleteObject.Call(o.font)
		o.font = 0
	}
	o.hwnd = 0
	o.started = false
	o.mu.Unlock()
}

func overlayWndProc(hwnd uintptr, msg uint32, wParam, lParam uintptr) uintptr {
	switch msg {
	case wmNCHitTest:
		return htTransparent
	case wmMouseActivate:
		return maNoActivate
	case wmEraseBkgnd:
		return 1
	case wmOverlayUpdate:
		screenOverlay.render()
		return 0
	case wmOverlayClose:
		pDestroyWindow.Call(hwnd)
		return 0
	case wmDestroy:
		pPostQuitMessage.Call(0)
		return 0
	}
	r, _, _ := pDefWindowProcW.Call(hwnd, uintptr(msg), wParam, lParam)
	return r
}

func (o *annotationOverlay) render() {
	o.mu.Lock()
	hwnd := o.hwnd
	font := o.font
	dpi := o.dpi
	items := append([]renderedAnnotation(nil), o.items...)
	o.mu.Unlock()

	if hwnd == 0 {
		return
	}
	if len(items) == 0 {
		pShowWindow.Call(hwnd, swHide)
		return
	}

	b := bounds()
	if b.Empty() {
		return
	}
	w, h := b.Dx(), b.Dy()
	screenDC, _, _ := pGetDC.Call(0)
	if screenDC == 0 {
		return
	}
	defer pReleaseDC.Call(0, screenDC)

	cv := newDIBCanvas(screenDC, w, h)
	if cv == nil {
		return
	}
	defer cv.close()
	cv.clear(colRGBA(0, 0, 0, 0))

	scale := float64(dpi) / 96.0
	if scale < 1 {
		scale = 1
	}

	for _, it := range items {
		local := make([]image.Point, len(it.Points))
		for i, p := range it.Points {
			local[i] = p.Sub(b.Min)
		}
		anchor := drawAnnotationItem(cv, screenDC, font, scale, it, local)
		if it.Label != "" {
			drawAnnotationLabel(cv, screenDC, font, scale, it.Label, anchor, it.Color, it.Bg)
		}
	}

	pGdiFlush.Call()
	ptDst := winPoint{int32(b.Min.X), int32(b.Min.Y)}
	ptSrc := winPoint{0, 0}
	sz := winSize{int32(w), int32(h)}
	blend := blendFunction{BlendOp: acSrcOver, SourceConstantAlpha: 255, AlphaFormat: acSrcAlpha}

	pShowWindow.Call(hwnd, swShowNA)
	pUpdateLayeredWindow.Call(
		hwnd, screenDC,
		uintptr(unsafe.Pointer(&ptDst)),
		uintptr(unsafe.Pointer(&sz)),
		cv.dc,
		uintptr(unsafe.Pointer(&ptSrc)),
		0,
		uintptr(unsafe.Pointer(&blend)),
		ulwAlpha,
	)
	pSetWindowDisplayAffinity.Call(hwnd, wdaExcludeCap)
}

// premulOver blends a straight-alpha color with fractional coverage onto a
// premultiplied BGRA DIB surface using Porter-Duff source-over.
func (c *dibCanvas) premulOver(x, y int, col rgbaColor, cov float64) {
	if x < 0 || y < 0 || x >= c.w || y >= c.h || cov <= 0 {
		return
	}
	sa := (float64(col.A) / 255.0) * cov
	if sa <= 0.001 {
		return
	}
	if sa > 1 {
		sa = 1
	}
	off := (y*c.w + x) * 4
	inv := 1.0 - sa
	sb := float64(col.B) * sa
	sg := float64(col.G) * sa
	sr := float64(col.R) * sa
	outB := sb + float64(c.pix[off])*inv
	outG := sg + float64(c.pix[off+1])*inv
	outR := sr + float64(c.pix[off+2])*inv
	outA := sa*255.0 + float64(c.pix[off+3])*inv
	c.pix[off] = uint8(min(255, math.Round(outB)))
	c.pix[off+1] = uint8(min(255, math.Round(outG)))
	c.pix[off+2] = uint8(min(255, math.Round(outR)))
	c.pix[off+3] = uint8(min(255, math.Round(outA)))
}

func (c *dibCanvas) compositePremul(src *dibCanvas, dstX, dstY int) {
	if src == nil {
		return
	}
	for y := 0; y < src.h; y++ {
		dy := dstY + y
		if dy < 0 || dy >= c.h {
			continue
		}
		for x := 0; x < src.w; x++ {
			dx := dstX + x
			if dx < 0 || dx >= c.w {
				continue
			}
			soff := (y*src.w + x) * 4
			saByte := src.pix[soff+3]
			if saByte == 0 {
				continue
			}
			doff := (dy*c.w + dx) * 4
			if saByte == 255 {
				c.pix[doff] = src.pix[soff]
				c.pix[doff+1] = src.pix[soff+1]
				c.pix[doff+2] = src.pix[soff+2]
				c.pix[doff+3] = 255
				continue
			}
			inv := 1.0 - float64(saByte)/255.0
			c.pix[doff] = uint8(min(255, math.Round(float64(src.pix[soff])+float64(c.pix[doff])*inv)))
			c.pix[doff+1] = uint8(min(255, math.Round(float64(src.pix[soff+1])+float64(c.pix[doff+1])*inv)))
			c.pix[doff+2] = uint8(min(255, math.Round(float64(src.pix[soff+2])+float64(c.pix[doff+2])*inv)))
			c.pix[doff+3] = uint8(min(255, math.Round(float64(saByte)+float64(c.pix[doff+3])*inv)))
		}
	}
}

func (c *dibCanvas) overlayLine(x0, y0, x1, y1, thickness float64, col rgbaColor) {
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
				c.premulOver(x, y, col, math.Max(0, math.Min(1, 0.5-d)))
			}
		}
	}
}

func (c *dibCanvas) overlayEllipseRing(cx, cy, rx, ry, thickness float64, col rgbaColor) {
	if rx < 4 {
		rx = 4
	}
	if ry < 4 {
		ry = 4
	}
	half := thickness / 2.0
	minX := max(0, int(math.Floor(cx-rx-half-2)))
	maxX := min(c.w, int(math.Ceil(cx+rx+half+2)))
	minY := max(0, int(math.Floor(cy-ry-half-2)))
	maxY := min(c.h, int(math.Ceil(cy+ry+half+2)))
	for y := minY; y < maxY; y++ {
		dy := float64(y) + 0.5 - cy
		for x := minX; x < maxX; x++ {
			dx := float64(x) + 0.5 - cx
			// Gradient-normalized approximate Euclidean distance to ellipse boundary.
			nx, ny := dx/rx, dy/ry
			k := math.Hypot(nx, ny)
			if k < 1e-6 {
				continue
			}
			gx, gy := dx/(rx*rx), dy/(ry*ry)
			grad := math.Hypot(gx, gy)
			if grad < 1e-9 {
				continue
			}
			dist := math.Abs((k-1.0)*k/grad) - half
			if dist < 1.0 {
				c.premulOver(x, y, col, math.Max(0, math.Min(1, 0.5-dist)))
			}
		}
	}
}

func (c *dibCanvas) overlayRoundBox(r winRect, radius, borderW float64, fill, border rgbaColor) {
	w := float64(r.Right - r.Left)
	h := float64(r.Bottom - r.Top)
	if w <= 0 || h <= 0 {
		return
	}
	rad := math.Min(radius, math.Min(w, h)/2.0)
	cx := float64(r.Left) + w/2.0
	cy := float64(r.Top) + h/2.0
	hx, hy := w/2.0, h/2.0

	x0 := max(0, int(r.Left)-2)
	y0 := max(0, int(r.Top)-2)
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
				c.premulOver(x, y, fill, cov)
			}
			if border.A > 0 && borderW > 0 {
				innerCov := math.Max(0, math.Min(1, 0.5-(d+borderW)))
				ringCov := cov - innerCov
				if ringCov > 0 {
					c.premulOver(x, y, border, ringCov)
				}
			}
		}
	}
}

func (c *dibCanvas) overlayTriangle(ax, ay, bx, by, cx, cy float64, col rgbaColor) {
	minX := max(0, int(math.Floor(math.Min(ax, math.Min(bx, cx))-1)))
	maxX := min(c.w, int(math.Ceil(math.Max(ax, math.Max(bx, cx))+2)))
	minY := max(0, int(math.Floor(math.Min(ay, math.Min(by, cy))-1)))
	maxY := min(c.h, int(math.Ceil(math.Max(ay, math.Max(by, cy))+2)))
	edge := func(x0, y0, x1, y1, px, py float64) float64 {
		return (px-x0)*(y1-y0) - (py-y0)*(x1-x0)
	}
	area := edge(ax, ay, bx, by, cx, cy)
	if math.Abs(area) < 1e-3 {
		return
	}
	sign := 1.0
	if area < 0 {
		sign = -1.0
	}
	e1Len := math.Hypot(bx-ax, by-ay)
	e2Len := math.Hypot(cx-bx, cy-by)
	e3Len := math.Hypot(ax-cx, ay-cy)
	for y := minY; y < maxY; y++ {
		py := float64(y) + 0.5
		for x := minX; x < maxX; x++ {
			px := float64(x) + 0.5
			d1 := sign * edge(ax, ay, bx, by, px, py) / e1Len
			d2 := sign * edge(bx, by, cx, cy, px, py) / e2Len
			d3 := sign * edge(cx, cy, ax, ay, px, py) / e3Len
			d := math.Min(d1, math.Min(d2, d3))
			if d > -1.0 {
				c.premulOver(x, y, col, math.Max(0, math.Min(1, 0.5+d)))
			}
		}
	}
}

func drawAnnotationItem(cv *dibCanvas, _ uintptr, _ uintptr, scale float64, it renderedAnnotation, pts []image.Point) image.Point {
	if len(pts) == 0 {
		return image.Pt(cv.w/2, cv.h/2)
	}
	halo := colRGBA(10, 14, 22, 165)
	stroke := 3.6 * scale
	haloStroke := stroke + 3.2*scale

	switch it.Shape {
	case "circle":
		if len(pts) == 1 {
			cx, cy := float64(pts[0].X), float64(pts[0].Y)
			r := 34.0 * scale
			cv.overlayEllipseRing(cx, cy, r, r, haloStroke, halo)
			cv.overlayEllipseRing(cx, cy, r, r, stroke, it.Color)
			return image.Pt(pts[0].X, pts[0].Y-int(r)-int(8*scale))
		}
		x0, y0 := min(pts[0].X, pts[1].X), min(pts[0].Y, pts[1].Y)
		x1, y1 := max(pts[0].X, pts[1].X), max(pts[0].Y, pts[1].Y)
		rx, ry := float64(x1-x0)/2.0, float64(y1-y0)/2.0
		if rx < 12*scale && ry < 12*scale {
			r := math.Max(28*scale, math.Hypot(float64(pts[1].X-pts[0].X), float64(pts[1].Y-pts[0].Y)))
			cv.overlayEllipseRing(float64(pts[0].X), float64(pts[0].Y), r, r, haloStroke, halo)
			cv.overlayEllipseRing(float64(pts[0].X), float64(pts[0].Y), r, r, stroke, it.Color)
			return image.Pt(pts[0].X, pts[0].Y-int(r)-int(8*scale))
		}
		cx, cy := float64(x0)+rx, float64(y0)+ry
		cv.overlayEllipseRing(cx, cy, rx, ry, haloStroke, halo)
		cv.overlayEllipseRing(cx, cy, rx, ry, stroke, it.Color)
		return image.Pt(int(cx), y0-int(8*scale))

	case "box":
		var r winRect
		if len(pts) == 1 {
			hw, hh := int32(72*scale), int32(28*scale)
			r = winRect{int32(pts[0].X) - hw, int32(pts[0].Y) - hh, int32(pts[0].X) + hw, int32(pts[0].Y) + hh}
		} else {
			x0, y0 := min(pts[0].X, pts[1].X), min(pts[0].Y, pts[1].Y)
			x1, y1 := max(pts[0].X, pts[1].X), max(pts[0].Y, pts[1].Y)
			if x1-x0 < int(16*scale) {
				x0 -= int(20 * scale)
				x1 += int(20 * scale)
			}
			if y1-y0 < int(16*scale) {
				y0 -= int(14 * scale)
				y1 += int(14 * scale)
			}
			r = winRect{int32(x0), int32(y0), int32(x1), int32(y1)}
		}
		tint := colRGBA(it.Color.R, it.Color.G, it.Color.B, 34)
		outer := winRect{r.Left - int32(2*scale), r.Top - int32(2*scale), r.Right + int32(2*scale), r.Bottom + int32(2*scale)}
		cv.overlayRoundBox(outer, 12*scale, haloStroke, colRGBA(0, 0, 0, 0), halo)
		cv.overlayRoundBox(r, 10*scale, stroke, tint, it.Color)
		return image.Pt(int(r.Left+r.Right)/2, int(r.Top)-int(8*scale))

	case "arrow":
		p0, p1 := pts[0], pts[len(pts)-1]
		x0, y0, x1, y1 := float64(p0.X), float64(p0.Y), float64(p1.X), float64(p1.Y)
		dx, dy := x1-x0, y1-y0
		dist := math.Hypot(dx, dy)
		if dist < 2 {
			cv.overlayEllipseRing(x0, y0, 12*scale, 12*scale, stroke, it.Color)
			return p0
		}
		ux, uy := dx/dist, dy/dist
		headLen := math.Min(20*scale, dist*0.45)
		headHalfW := headLen * 0.56
		bx, by := x1-ux*headLen, y1-uy*headLen
		px, py := -uy*headHalfW, ux*headHalfW

		cv.overlayLine(x0, y0, bx, by, haloStroke, halo)
		cv.overlayTriangle(x1+ux*2*scale, y1+uy*2*scale, bx+px*1.25-ux*1.5*scale, by+py*1.25-uy*1.5*scale, bx-px*1.25-ux*1.5*scale, by-py*1.25-uy*1.5*scale, halo)
		cv.overlayLine(x0, y0, bx, by, stroke, it.Color)
		cv.overlayTriangle(x1, y1, bx+px, by+py, bx-px, by-py, it.Color)
		return image.Pt(p0.X, p0.Y-int(10*scale))

	case "path":
		for i := 1; i < len(pts); i++ {
			cv.overlayLine(float64(pts[i-1].X), float64(pts[i-1].Y), float64(pts[i].X), float64(pts[i].Y), haloStroke, halo)
		}
		for i := 1; i < len(pts); i++ {
			cv.overlayLine(float64(pts[i-1].X), float64(pts[i-1].Y), float64(pts[i].X), float64(pts[i].Y), stroke, it.Color)
		}
		return image.Pt(pts[0].X, pts[0].Y-int(10*scale))

	default: // "text"
		return pts[0]
	}
}

func drawAnnotationLabel(dst *dibCanvas, screenDC, font uintptr, scale float64, label string, anchor image.Point, fg, bg rgbaColor) {
	u16, err := syscall.UTF16FromString(label)
	if err != nil || len(u16) <= 1 {
		return
	}
	// Measure single- or multi-line text dimensions via a lightweight offscreen DC.
	padX := int32(math.Round(14 * scale))
	padY := int32(math.Round(9 * scale))
	margin := int32(math.Round(10 * scale))
	maxTextW := int32(math.Round(460 * scale))
	rc := winRect{0, 0, maxTextW, 0}
	oldF, _, _ := pSelectObject.Call(dst.dc, font)
	pDrawTextW.Call(dst.dc, uintptr(unsafe.Pointer(&u16[0])), uintptr(len(u16)-1), uintptr(unsafe.Pointer(&rc)), dtCalcRect|dtLeft|dtWordBreak)
	pSelectObject.Call(dst.dc, oldF)

	textW := min(maxTextW, max(int32(32*scale), rc.Right-rc.Left+int32(6*scale)))
	textH := min(int32(math.Round(520*scale)), max(int32(20*scale), rc.Bottom-rc.Top+int32(4*scale)))
	pillW := textW + padX*2
	pillH := textH + padY*2
	bufW := int(pillW + margin*2)
	bufH := int(pillH + margin*2)

	pillCV := newDIBCanvas(screenDC, bufW, bufH)
	if pillCV == nil {
		return
	}
	defer pillCV.close()
	pillCV.clear(bg)

	pillRect := winRect{margin, margin, margin + pillW, margin + pillH}
	rad := 10.0 * scale
	pillCV.roundRect(pillRect, rad, bg, fg, 1.6*scale)
	// Crisp accent bar on the left edge inside the callout card.
	bar := winRect{pillRect.Left + int32(3*scale), pillRect.Top + int32(6*scale), pillRect.Left + int32(6*scale), pillRect.Bottom - int32(6*scale)}
	pillCV.roundRect(bar, 2.0*scale, fg, colRGBA(0, 0, 0, 0), 0)

	textRect := winRect{pillRect.Left + padX, pillRect.Top + padY, pillRect.Right - padX + int32(4*scale), pillRect.Bottom - padY}
	pillCV.drawText(font, label, textRect, fg, dtLeft|dtWordBreak)
	pillCV.finalizeLayeredMask(pillRect, rad, 238)

	dstX := anchor.X - bufW/2
	dstY := anchor.Y - bufH + int(margin)
	if dstY < 6 {
		dstY = anchor.Y + int(16*scale)
	}
	if dstX < 6 {
		dstX = 6
	}
	if dstX+bufW > dst.w-6 {
		dstX = max(6, dst.w-bufW-6)
	}
	if dstY+bufH > dst.h-6 {
		dstY = max(6, dst.h-bufH-6)
	}
	dst.compositePremul(pillCV, dstX, dstY)
}

package desktop

import (
	"bytes"
	"errors"
	"fmt"
	"image"
	"image/png"
	"math"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"

	w "github.com/zzl/go-win32api/v2/win32"
	"golang.org/x/sys/windows"
)

type window struct {
	Handle w.HWND
	PID    uint32
	Title  string
}

func foreground() window {
	h := w.GetForegroundWindow()
	var pid uint32
	w.GetWindowThreadProcessId(h, &pid)
	buf := make([]uint16, 1024)
	w.GetWindowTextW(h, &buf[0], int32(len(buf)))
	return window{h, pid, strings.TrimSpace(strings.TrimLeft(syscall.UTF16ToString(buf), "* "))}
}

func cursor() image.Point {
	var p w.POINT
	if ok, _ := w.GetCursorPos(&p); ok == 0 {
		return image.Pt(math.MinInt32, math.MinInt32)
	}
	return image.Pt(int(p.X), int(p.Y))
}

func bounds() image.Rectangle {
	x, y := int(w.GetSystemMetrics(76)), int(w.GetSystemMetrics(77))
	return image.Rect(x, y, x+int(w.GetSystemMetrics(78)), y+int(w.GetSystemMetrics(79)))
}

func grab(b image.Rectangle, video bool) (*image.RGBA, error) {
	size := image.Point{}
	fail := errors.New("desktop capture failed")
	if b.Empty() {
		return nil, fail
	}
	scale := min(1., 1280./float64(b.Dx()), 960./float64(b.Dy()))
	size = image.Pt(max(1, int(math.Round(float64(b.Dx())*scale))), max(1, int(math.Round(float64(b.Dy())*scale))))
	if video {
		size.X = max(32, size.X/32*32)
		size.Y = max(32, size.Y/32*32)
	}
	dc := w.GetDC(0)
	if dc == 0 {
		return nil, fail
	}
	defer w.ReleaseDC(0, dc)
	dest := w.CreateCompatibleDC(dc)
	if dest == 0 {
		return nil, fail
	}
	defer w.DeleteDC(dest)
	x, y := int32(size.X), int32(size.Y)
	info := w.BITMAPINFO{}
	info.BmiHeader = w.BITMAPINFOHEADER{BiSize: 40, BiWidth: x, BiHeight: -y, BiPlanes: 1, BiBitCount: 32}
	var pixels *byte
	bm, _ := w.CreateDIBSection(dest, &info, 0, unsafe.Pointer(&pixels), 0, 0)
	if bm == 0 || pixels == nil {
		return nil, fail
	}
	defer w.DeleteObject(w.HGDIOBJ(bm))
	old := w.SelectObject(dest, w.HGDIOBJ(bm))
	if old == 0 {
		return nil, fail
	}
	defer w.SelectObject(dest, old)
	w.SetStretchBltMode(dest, w.HALFTONE)
	if w.StretchBlt(dest, 0, 0, x, y, dc, int32(b.Min.X), int32(b.Min.Y), int32(b.Dx()), int32(b.Dy()), w.SRCCOPY) == 0 {
		return nil, fail
	}
	w.GdiFlush()
	img := image.NewRGBA(image.Rectangle{Max: size})
	copy(img.Pix, unsafe.Slice(pixels, len(img.Pix)))
	var anyColor byte
	for i := 0; i < len(img.Pix); i += 4 {
		p := img.Pix[i : i+4]
		anyColor |= p[0] | p[1] | p[2]
		p[0], p[2], p[3] = p[2], p[0], 255
	}
	if anyColor == 0 || bounds() != b {
		return nil, fail
	}
	return img, nil
}

type visualMemory struct {
	last, previous *image.RGBA
	handle         w.HWND
}

func (m *visualMemory) capture(b image.Rectangle, win window) ([]byte, image.Point, error) {
	img, err := grab(b, false)
	if err != nil {
		return nil, image.Point{}, err
	}
	if m.handle != win.Handle && m.last != nil {
		m.previous = m.last
	}
	m.handle, m.last = win.Handle, img
	size := img.Bounds().Size()
	if m.previous != nil {
		img = withMemory(img, m.previous)
	}
	var buf bytes.Buffer
	enc := png.Encoder{CompressionLevel: png.BestSpeed}
	err = enc.Encode(&buf, img)
	return buf.Bytes(), size, err
}

// Keep normalized coordinates relative to the active image, excluding the memory strip.
func withMemory(current, old *image.RGBA) *image.RGBA {
	w, h := current.Rect.Dx(), min(660, current.Rect.Dy())
	w = max(1, w*h/current.Rect.Dy())
	mh := min(956-h, old.Rect.Dy(), old.Rect.Dy()*w/old.Rect.Dx())
	mw := max(1, old.Rect.Dx()*mh/old.Rect.Dy())
	out := image.NewRGBA(image.Rect(0, 0, w, h+4+mh))
	for y := 0; y < out.Rect.Dy(); y++ {
		for x := 0; x < w; x++ {
			if y < h {
				out.SetRGBA(x, y, current.RGBAAt(x*current.Rect.Dx()/w, y*current.Rect.Dy()/h))
			} else if y < h+4 {
				i := out.PixOffset(x, y)
				out.Pix[i], out.Pix[i+1], out.Pix[i+3] = 255, 102, 255
			} else if x < mw {
				out.SetRGBA(x, y, old.RGBAAt(x*old.Rect.Dx()/mw, (y-h-4)*old.Rect.Dy()/mh))
			}
		}
	}
	return out
}

type ui struct {
	api        *w.IUIAutomation
	walker     *w.IUIAutomationTreeWalker
	lastHandle w.HWND
	lastTitle  string
	lastBounds image.Rectangle
	lastAt     time.Time
	lastTree   string
}

func automation() (*ui, error) {
	var u ui
	cls := syscall.GUID{Data1: 0xff48dba4, Data2: 0x60ef, Data3: 0x4201, Data4: [8]byte{0xaa, 0x87, 0x54, 0x10, 0x3e, 0xef, 0x59, 0x4e}}
	if w.CoCreateInstance(&cls, nil, w.CLSCTX_INPROC_SERVER, &w.IID_IUIAutomation, unsafe.Pointer(&u.api)) < 0 {
		return nil, errors.New("UI Automation unavailable")
	}
	if u.api.Get_ControlViewWalker(&u.walker) < 0 {
		u.api.Release()
		return nil, errors.New("UI Automation walker unavailable")
	}
	return &u, nil
}

func (u *ui) close() { u.walker.Release(); u.api.Release() }
func label(el *w.IUIAutomationElement) (string, bool) {
	var password w.BOOL
	var s w.BSTR
	if el.Get_CurrentIsPassword(&password) < 0 || password != 0 || el.Get_CurrentName(&s) < 0 {
		return "", false
	}
	return w.BstrToStrAndFree(s), true
}

func restrictedProcess(exe string) bool {
	switch strings.ToLower(filepath.Base(exe)) {
	case "cmd.exe", "powershell.exe", "powershell_ise.exe", "pwsh.exe", "windowsterminal.exe", "windowsterminalpreview.exe", "conhost.exe", "openconsole.exe", "wsl.exe", "bash.exe", "regedit.exe", "sechealthui.exe", "mmc.exe":
		return true
	}
	return false
}

func inspectProcess(pid uint32) error {
	h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, pid)
	if err != nil {
		return errors.New("target process unavailable")
	}
	defer windows.CloseHandle(h)
	var path [1024]uint16
	n := uint32(len(path))
	if err := windows.QueryFullProcessImageName(h, 0, &path[0], &n); err != nil {
		return errors.New("target process unavailable")
	}
	if restrictedProcess(windows.UTF16ToString(path[:n])) {
		return fmt.Errorf("%w (restricted application)", errManual)
	}
	return nil
}

func (u *ui) inspect(win window, p *image.Point, activate bool) error {
	if err := inspectProcess(win.PID); err != nil {
		return err
	}
	if win.Title == "运行" || strings.EqualFold(win.Title, "Run") {
		return fmt.Errorf("%w (Run)", errManual)
	}
	var el *w.IUIAutomationElement
	if p == nil {
		u.api.GetFocusedElement(&el)
	} else {
		u.api.ElementFromPoint(w.POINT{X: int32(p.X), Y: int32(p.Y)}, &el)
	}
	if el == nil {
		return errors.New("target unavailable")
	}
	defer el.Release()
	var pid int32
	if el.Get_CurrentProcessId(&pid) < 0 || pid <= 0 {
		return errors.New("target process unavailable")
	}
	if uint32(pid) != win.PID {
		if err := inspectProcess(uint32(pid)); err != nil {
			return err
		}
	}
	name, ok := label(el)
	if !ok {
		return errors.New("private or inaccessible target")
	}
	context := win.Title
	var parent *w.IUIAutomationElement
	if u.walker.GetParentElement(el, &parent) >= 0 && parent != nil {
		defer parent.Release()
		s, _ := label(parent)
		context += " " + s
		var child *w.IUIAutomationElement
		u.walker.GetFirstChildElement(parent, &child)
		for i := 0; child != nil; i++ {
			s, _ = label(child)
			context += " " + s
			var next *w.IUIAutomationElement
			if i < 15 {
				u.walker.GetNextSiblingElement(child, &next)
			}
			child.Release()
			child = next
		}
	}
	if cat := targetRisk(name, context, activate); cat != "" {
		return fmt.Errorf("%w (%s)", errManual, cat)
	}
	return nil
}

func (u *ui) invalidate() {
	u.lastTree = ""
	u.lastAt = time.Time{}
}

func (u *ui) snapshot(win window, b image.Rectangle) string {
	var text strings.Builder
	var focused *w.IUIAutomationElement
	if u.api.GetFocusedElement(&focused) >= 0 && focused != nil {
		defer focused.Release()
		var rect w.RECT
		if name, ok := label(focused); ok && name != "" && len(name) < 160 && focused.Get_CurrentBoundingRectangle(&rect) >= 0 && rect.Right > rect.Left && rect.Bottom > rect.Top {
			fmt.Fprintf(&text, "Focused control: %q\n", name)
		}
	}
	now := time.Now()
	isPaint := strings.Contains(strings.ToLower(win.Title), "paint") || strings.Contains(win.Title, "画图")
	// Only reuse cached ribbon controls on Paint (invalidated on clicks/keys/scrolls);
	// browsers and general apps always walk fresh controls within the 25ms budget.
	if isPaint && u.lastTree != "" && u.lastHandle == win.Handle && u.lastTitle == win.Title && u.lastBounds == b && now.Sub(u.lastAt) < 1500*time.Millisecond {
		text.WriteString(u.lastTree)
		return text.String()
	}
	var root *w.IUIAutomationElement
	if u.api.ElementFromHandle(win.Handle, &root) < 0 || root == nil {
		return text.String()
	}
	defer root.Release()
	var tree strings.Builder
	deadline := now.Add(25 * time.Millisecond)
	var walk func(*w.IUIAutomationElement, int)
	walk = func(el *w.IUIAutomationElement, depth int) {
		if depth > 8 {
			return
		}
		var child *w.IUIAutomationElement
		u.walker.GetFirstChildElement(el, &child)
		for child != nil {
			if time.Now().After(deadline) || tree.Len() > 1400 {
				child.Release()
				return
			}
			var r w.RECT
			if child.Get_CurrentBoundingRectangle(&r) >= 0 && r.Right > r.Left && r.Bottom > r.Top {
				if name, ok := label(child); ok && name != "" && len(name) < 160 {
					p := image.Pt(int(r.Left+r.Right)/2, int(r.Top+r.Bottom)/2)
					if p.In(b) {
						fmt.Fprintf(&tree, "%q (%d,%d)\n", name, (p.X-b.Min.X)*1000/b.Dx(), (p.Y-b.Min.Y)*1000/b.Dy())
					}
				}
			}
			walk(child, depth+1)
			var next *w.IUIAutomationElement
			u.walker.GetNextSiblingElement(child, &next)
			child.Release()
			child = next
		}
	}
	walk(root, 0)
	if isPaint {
		u.lastHandle, u.lastTitle, u.lastBounds, u.lastAt, u.lastTree = win.Handle, win.Title, b, now, tree.String()
	} else {
		u.invalidate()
	}
	text.WriteString(tree.String())
	return text.String()
}

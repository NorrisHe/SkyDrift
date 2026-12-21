package app

import (
	"context"
	"errors"
	"image"
	"image/draw"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

var user = syscall.NewLazyDLL("user32.dll")
var gdi = syscall.NewLazyDLL("gdi32.dll")

type rect struct{ left, top, right, bottom int32 }
type paint struct {
	hwnd   uintptr
	title  string
	bounds rect
}

func init() { openPaint = launchPaint; reserveDesktop = lockPaint }

func lockPaint() (func(), error) {
	name, _ := syscall.UTF16PtrFromString("Local\\SkyDrift.Paint")
	handle, _, err := syscall.NewLazyDLL("kernel32.dll").NewProc("CreateMutexW").Call(0, 0, uintptr(unsafe.Pointer(name)))
	if handle == 0 {
		return nil, err
	}
	release := func() { syscall.CloseHandle(syscall.Handle(handle)) }
	if err == syscall.ERROR_ALREADY_EXISTS {
		release()
		return nil, errors.New("Paint task already active")
	}
	return release, nil
}

func launchPaint(ctx context.Context, dir string) (paintWindow, error) {
	user.NewProc("SetProcessDPIAware").Call()
	original, _, _ := user.NewProc("GetForegroundWindow").Call()
	var class [128]uint16
	user.NewProc("GetClassNameW").Call(original, uintptr(unsafe.Pointer(&class[0])), uintptr(len(class)))
	if original == 0 || syscall.UTF16ToString(class[:]) == "Shell_SystemDialog" {
		return nil, errors.New("desktop unavailable or system dialog in foreground")
	}
	name := filepath.Base(dir)
	file, err := filepath.Abs(filepath.Join(dir, name+".png"))
	if err != nil {
		return nil, err
	}
	f, err := os.OpenFile(file, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return nil, err
	}
	blank := image.NewRGBA(image.Rect(0, 0, 900, 540))
	draw.Draw(blank, blank.Bounds(), image.White, image.Point{}, draw.Src)
	err = png.Encode(f, blank)
	if closeErr := f.Close(); err != nil {
		return nil, err
	} else if closeErr != nil {
		return nil, closeErr
	}
	cmd := exec.Command("mspaint.exe", file)
	if err = cmd.Start(); err != nil {
		return nil, err
	}
	go cmd.Wait()
	activated := false
	for i := 0; i < 100; i++ {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
		hwnd, _, _ := user.NewProc("GetForegroundWindow").Call()
		title := windowTitle(hwnd)
		if !strings.HasPrefix(title, name+".png - ") && !strings.HasPrefix(title, name+" - ") {
			if !activated && i >= 11 && hwnd == original {
				for _, suffix := range []string{" - 画图", " - Paint"} {
					s, _ := syscall.UTF16PtrFromString(name + ".png" + suffix)
					target, _, _ := user.NewProc("FindWindowW").Call(0, uintptr(unsafe.Pointer(s)))
					if target != 0 {
						user.NewProc("SetForegroundWindow").Call(target)
						activated = true
						break
					}
				}
			}
			continue
		}
		time.Sleep(600 * time.Millisecond)
		w := &paint{hwnd: hwnd, title: title}
		if err = w.check(); err != nil {
			return nil, err
		}
		return w, nil
	}
	return nil, errors.New("new Paint window not in foreground")
}

func windowTitle(hwnd uintptr) string {
	var b [512]uint16
	user.NewProc("GetWindowTextW").Call(hwnd, uintptr(unsafe.Pointer(&b[0])), uintptr(len(b)))
	return syscall.UTF16ToString(b[:])
}

func (w *paint) check() error {
	hwnd, _, _ := user.NewProc("GetForegroundWindow").Call()
	var r rect
	title := strings.TrimPrefix(windowTitle(w.hwnd), "*")
	if title != w.title {
		return errors.New("Paint document changed")
	}
	if hwnd != w.hwnd {
		return errBackground
	}
	ok, _, _ := user.NewProc("GetWindowRect").Call(w.hwnd, uintptr(unsafe.Pointer(&r)))
	if ok == 0 || (w.bounds != rect{} && w.bounds != r) {
		return errors.New("Paint layout changed")
	}
	w.bounds = r
	return nil
}

// Print only the new document window, even if another window overlaps it.
func (w *paint) capture() (*image.RGBA, error) {
	if err := w.check(); err != nil {
		return nil, err
	}
	r := w.bounds
	width, height := int(r.right-r.left), int(r.bottom-r.top)
	if width < 480 || height < 360 || width*height > 4096*2160 {
		return nil, errors.New("invalid window size")
	}
	dc, _, _ := gdi.NewProc("CreateCompatibleDC").Call(0)
	if dc == 0 {
		return nil, errors.New("cannot create Paint DC")
	}
	defer gdi.NewProc("DeleteDC").Call(dc)
	info := [11]uint32{40, uint32(width), uint32(-height), 32<<16 | 1}
	var pixels *byte
	bitmap, _, _ := gdi.NewProc("CreateDIBSection").Call(dc, uintptr(unsafe.Pointer(&info)), 0, uintptr(unsafe.Pointer(&pixels)), 0, 0)
	if bitmap == 0 {
		return nil, errors.New("cannot create Paint bitmap")
	}
	defer gdi.NewProc("DeleteObject").Call(bitmap)
	old, _, _ := gdi.NewProc("SelectObject").Call(dc, bitmap)
	defer gdi.NewProc("SelectObject").Call(dc, old)
	ok, _, _ := user.NewProc("PrintWindow").Call(w.hwnd, dc, 2)
	if ok == 0 {
		return nil, errors.New("Paint capture failed")
	}
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	copy(img.Pix, unsafe.Slice(pixels, len(img.Pix)))
	for i := 0; i < len(img.Pix); i += 4 {
		img.Pix[i], img.Pix[i+2], img.Pix[i+3] = img.Pix[i+2], img.Pix[i], 255
	}
	return img, nil
}

func (w *paint) stroke(ctx context.Context, path []image.Point) error {
	mouse := user.NewProc("mouse_event")
	metric := func(i uintptr) int { v, _, _ := user.NewProc("GetSystemMetrics").Call(i); return int(int32(v)) }
	origin := image.Pt(metric(76), metric(77))
	size := image.Pt(metric(78), metric(79))
	key := user.NewProc("GetAsyncKeyState")
	offset := image.Pt(int(w.bounds.left), int(w.bounds.top))
	previous := image.Point{}
	down := false
	defer func() {
		if down {
			mouse.Call(4, 0, 0, 0, 0)
		}
	}()
	for i, b := range path[1:] {
		a := path[i]
		d := a.Sub(b)
		steps := d.X*d.X + d.Y*d.Y
		n := 1
		for n*n*64 < steps {
			n++
		}
		for j := 0; j <= n; j++ {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := w.check(); err != nil {
				return err
			}
			esc, _, _ := key.Call(27)
			left, _, _ := key.Call(1)
			var cursor struct{ x, y int32 }
			user.NewProc("GetCursorPos").Call(uintptr(unsafe.Pointer(&cursor)))
			if esc&0x8000 != 0 || (!down && left&0x8000 != 0) || (down && image.Pt(int(cursor.x), int(cursor.y)) != previous) {
				return errors.New("Paint interrupted")
			}
			q := a.Mul(n - j).Add(b.Mul(j)).Div(n).Add(offset)
			v := q.Sub(origin)
			if !v.In(image.Rectangle{Max: size}) {
				return errors.New("offscreen stroke")
			}
			// Paint consumes pointer motion events, not cursor warps.
			mouse.Call(0xc001, uintptr((v.X*65536+32768)/size.X), uintptr((v.Y*65536+32768)/size.Y), 0, 0)
			previous = q
			if !down {
				hit, _, _ := user.NewProc("WindowFromPoint").Call(uintptr(uint32(q.X)) | uintptr(uint32(q.Y))<<32)
				root, _, _ := user.NewProc("GetAncestor").Call(hit, 2)
				if root != w.hwnd {
					return errors.New("Paint covered")
				}
				mouse.Call(2, 0, 0, 0, 0)
				down = true
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	mouse.Call(4, 0, 0, 0, 0)
	down = false
	time.Sleep(400 * time.Millisecond)
	return nil
}

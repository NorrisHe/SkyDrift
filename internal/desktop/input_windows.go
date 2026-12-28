package desktop

import (
	"context"
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf16"
	"unsafe"

	w "github.com/zzl/go-win32api/v2/win32"
)

type guard struct {
	video  *videoSource
	freeze *atomic.Bool
	win    window
	point  image.Point
	screen image.Rectangle
}

func cursorMoved(a, b image.Point) bool {
	dx, dy := a.X-b.X, a.Y-b.Y
	if dx < 0 {
		dx = -dx
	}
	if dy < 0 {
		dy = -dy
	}
	return dx > 12 || dy > 12
}

func waitUserRelease(ctx context.Context, maxWait time.Duration) {
	deadline := time.Now().Add(maxWait)
	for time.Now().Before(deadline) {
		held := false
		for _, k := range []int32{1, 2, 13, 16, 17, 18, 91, 92} {
			if w.GetAsyncKeyState(k) < 0 {
				held = true
				break
			}
		}
		if !held {
			return
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(15 * time.Millisecond):
		}
	}
}

func (g guard) check(ctx context.Context) error {
	for g.freeze != nil && g.freeze.Load() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(10 * time.Millisecond):
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if g.video != nil {
		if err := g.video.check(); err != nil {
			return err
		}
	}
	cur := foreground()
	if g.win.Handle == 0 {
		return errors.New("desktop changed: no foreground window")
	}
	if cur.Handle != g.win.Handle || cur.PID != g.win.PID {
		return fmt.Errorf("desktop changed: foreground (%q pid=%d -> %q pid=%d)", g.win.Title, g.win.PID, cur.Title, cur.PID)
	}
	curPt := cursor()
	if cursorMoved(curPt, g.point) {
		return fmt.Errorf("desktop changed: cursor moved (%d,%d -> %d,%d)", g.point.X, g.point.Y, curPt.X, curPt.Y)
	}
	if bounds() != g.screen {
		return errors.New("desktop changed: display bounds changed")
	}
	if w.GetAsyncKeyState(27)&-32767 != 0 {
		return errors.New("interrupted: Escape key pressed")
	}
	for _, k := range []int32{1, 2, 16, 17, 18, 91, 92} {
		if w.GetAsyncKeyState(k) < 0 {
			return fmt.Errorf("user input active (vk=%d)", k)
		}
	}
	return nil
}

func (g guard) wait(ctx context.Context, d time.Duration) error {
	end := time.Now().Add(d)
	for {
		if err := g.check(ctx); err != nil {
			return err
		}
		if time.Now().After(end) {
			return nil
		}
		time.Sleep(min(25*time.Millisecond, time.Until(end)))
	}
}

func key(vk, scan uint16, flags w.KEYBD_EVENT_FLAGS) error {
	e := w.INPUT{Type_: w.INPUT_KEYBOARD}
	*e.Ki() = w.KEYBDINPUT{WVk: w.VIRTUAL_KEY(vk), WScan: scan, DwFlags: flags}
	if n, _ := w.SendInput(1, &e, int32(unsafe.Sizeof(e))); n != 1 {
		return errors.New("Windows blocked keyboard input")
	}
	return nil
}

var keys = map[string]uint16{"ctrl": 17, "shift": 16, "alt": 18, "enter": 13, "tab": 9, "backspace": 8, "escape": 27, "esc": 27, "space": 32, "left": 37, "up": 38, "right": 39, "down": 40, "home": 36, "end": 35, "pageup": 33, "pagedown": 34, "delete": 46}

func init() {
	for c := 'A'; c <= 'Z'; c++ {
		keys[strings.ToLower(string(c))] = uint16(c)
	}
	for c := '0'; c <= '9'; c++ {
		keys[string(c)] = uint16(c)
	}
	for i := 1; i <= 12; i++ {
		keys[fmt.Sprint("f", i)] = uint16(111 + i)
	}
}

func checkShortcut(combo string) error {
	parts := strings.Split(combo, "+")
	if len(parts) > 3 {
		return invalid
	}
	for i, name := range parts {
		if keys[name] == 0 || i < len(parts)-1 && name != "ctrl" && name != "alt" && name != "shift" {
			return invalid
		}
	}
	last := parts[len(parts)-1]
	if strings.Contains(combo, "alt") && (last == "f4" || last == "s") ||
		strings.Contains(combo, "shift") && last == "delete" ||
		strings.Contains(combo, "ctrl") && last == "enter" ||
		len(parts) > 1 && keys[last] == 27 {
		return errManual
	}
	return nil
}

func shortcut(combo string) (err error) {
	if err := checkShortcut(combo); err != nil {
		return err
	}
	parts := strings.Split(combo, "+")
	for _, name := range parts {
		k := keys[name]
		if err = key(k, 0, 0); err != nil {
			return err
		}
		defer func() { err = errors.Join(err, key(k, 0, w.KEYEVENTF_KEYUP)) }()
	}
	return nil
}

func firstExisting(paths ...string) string {
	for _, p := range paths {
		if p != "" && filepath.IsAbs(p) {
			if _, err := os.Stat(p); err == nil {
				return p
			}
		}
	}
	return ""
}

// resolveSystemApp locates built-in Windows apps across both classic System32
// and Windows 11 Microsoft Store App Execution Aliases (e.g. mspaint.exe).
func resolveSystemApp(exeName string) string {
	system := filepath.Join(os.Getenv("SystemRoot"), "System32")
	winApps := filepath.Join(os.Getenv("LocalAppData"), "Microsoft", "WindowsApps")
	if p := firstExisting(filepath.Join(system, exeName), filepath.Join(winApps, exeName)); p != "" {
		return p
	}
	if p, err := exec.LookPath(exeName); err == nil && filepath.IsAbs(p) {
		return p
	}
	return ""
}

func launch(ctx context.Context, name string) error {
	name = strings.ToLower(strings.TrimSpace(name))
	office := filepath.Join(os.Getenv("ProgramFiles"), "Microsoft Office", "root", "Office16")
	edge := firstExisting(
		filepath.Join(os.Getenv("ProgramFiles(x86)"), "Microsoft", "Edge", "Application", "msedge.exe"),
		filepath.Join(os.Getenv("ProgramFiles"), "Microsoft", "Edge", "Application", "msedge.exe"),
	)
	chrome := firstExisting(
		filepath.Join(os.Getenv("ProgramFiles"), "Google", "Chrome", "Application", "chrome.exe"),
		filepath.Join(os.Getenv("ProgramFiles(x86)"), "Google", "Chrome", "Application", "chrome.exe"),
		filepath.Join(os.Getenv("LocalAppData"), "Google", "Chrome", "Application", "chrome.exe"),
	)
	firefox := firstExisting(
		filepath.Join(os.Getenv("ProgramFiles"), "Mozilla Firefox", "firefox.exe"),
		filepath.Join(os.Getenv("ProgramFiles(x86)"), "Mozilla Firefox", "firefox.exe"),
	)
	vscode := firstExisting(
		filepath.Join(os.Getenv("LocalAppData"), "Programs", "Microsoft VS Code", "Code.exe"),
		filepath.Join(os.Getenv("ProgramFiles"), "Microsoft VS Code", "Code.exe"),
	)
	explorer := filepath.Join(os.Getenv("SystemRoot"), "explorer.exe")
	browserArgs := []string{edge, "--new-window"}
	if chrome != "" {
		browserArgs = []string{chrome, "--new-window"}
	}
	choices := map[string][]string{
		"excel":      {filepath.Join(office, "EXCEL.EXE"), "/x"},
		"word":       {filepath.Join(office, "WINWORD.EXE"), "/w"},
		"powerpoint": {filepath.Join(office, "POWERPNT.EXE"), "/n"},
		"edge":       {edge, "--new-window"},
		"chrome":     {chrome, "--new-window"},
		"firefox":    {firefox, "-new-window"},
		"browser":    browserArgs,
		"vscode":     {vscode},
		"code":       {vscode},
		"explorer":   {explorer},
		"paint":      {resolveSystemApp("mspaint.exe")},
		"calculator": {resolveSystemApp("calc.exe")},
		"notepad":    {resolveSystemApp("notepad.exe")},
	}
	args := choices[name]
	if len(args) == 0 || !filepath.IsAbs(args[0]) {
		return invalid
	}
	var doc string
	if name == "notepad" {
		dir := filepath.Join(os.TempDir(), "skydrift")
		if err := os.MkdirAll(dir, 0700); err != nil {
			return err
		}
		f, err := os.CreateTemp(dir, "sky-*.txt")
		if err != nil {
			return err
		}
		if err = f.Close(); err != nil {
			return err
		}
		doc = strings.TrimSuffix(filepath.Base(f.Name()), ".txt")
		args = append(args, f.Name())
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	prev := foreground()
	cmd := exec.Command(args[0], args[1:]...)
	if err := cmd.Start(); err != nil {
		return err
	}
	go cmd.Wait()
	deadline := time.Now().Add(4500 * time.Millisecond)
	for time.Now().Before(deadline) {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(120 * time.Millisecond):
		}
		cur := foreground()
		if doc != "" {
			if strings.Contains(cur.Title, doc) || strings.Contains(cur.Title, "Notepad") || strings.Contains(cur.Title, "记事本") {
				return nil
			}
		} else if cur.Handle != 0 && cur.Handle != prev.Handle && strings.TrimSpace(cur.Title) != "" {
			return nil
		}
	}
	if doc != "" {
		cur := foreground()
		if !strings.Contains(cur.Title, doc) && !strings.Contains(cur.Title, "Notepad") && !strings.Contains(cur.Title, "记事本") {
			return errors.New("new document did not gain focus")
		}
	}
	return nil
}

func (g guard) execute(ctx context.Context, u *ui, a Action, size image.Point, keyboard bool, sent *int) error {
	if keyboard && a.Tool != "annotate" && (len(a.Points) > 0 || len(a.Strokes) > 0 || a.Tool == "scroll") {
		return errors.New("pointer disabled")
	}
	if err := g.check(ctx); err != nil {
		return err
	}
	switch a.Tool {
	case "remember":
		return nil
	case "annotate":
		if a.Annotate == nil {
			return invalid
		}
		return applyAnnotation(*a.Annotate, a.Points, size, g.screen)
	case "clear":
		return clearAnnotations()
	case "launch":
		return launch(ctx, a.Text)
	case "wait":
		return g.wait(ctx, time.Duration(a.Number*float64(time.Second)))
	case "key":
		combo := strings.ToLower(a.Text)
		if err := u.inspect(g.win, nil, strings.HasSuffix(combo, "enter")); err != nil {
			return err
		}
		if err := g.check(ctx); err != nil {
			return err
		}
		err := shortcut(combo)
		if keys[combo] == 27 {
			w.GetAsyncKeyState(27)
		}
		return err
	case "type":
		if err := u.inspect(g.win, nil, false); err != nil {
			return err
		}
		for _, r := range a.Text {
			if err := g.check(ctx); err != nil {
				return fmt.Errorf("typing interrupted after %d characters: %w", *sent, err)
			}
			for _, unit := range utf16.Encode([]rune{r}) {
				vk, flags := uint16(0), w.KEYEVENTF_UNICODE
				if unit >= '0' && unit <= '9' {
					vk, unit, flags = unit, 0, 0
				}
				if err := key(vk, unit, flags); err != nil {
					return err
				}
				if err := key(vk, unit, flags|w.KEYEVENTF_KEYUP); err != nil {
					return err
				}
			}
			(*sent)++
		}
		return nil
	case "scroll":
		return withHUDClickThrough(func() error {
			w.Mouse_event(w.MOUSEEVENTF_WHEEL, 0, 0, int32(a.Number)*120, 0)
			return nil
		})
	case "draw":
		return withHUDClickThrough(func() error {
			physStrokes := make([][]image.Point, len(a.Strokes))
			for si, st := range a.Strokes {
				ps := make([]image.Point, len(st))
				for i, p := range st {
					ps[i] = physical(p, size, g.screen)
				}
				physStrokes[si] = ps
			}
			if len(physStrokes) == 0 || len(physStrokes[0]) < 2 {
				return invalid
			}
			for si, path := range physStrokes {
				for _, p := range []image.Point{path[0], path[len(path)-1]} {
					if err := u.inspect(g.win, &p, false); err != nil {
						return err
					}
				}
				if err := g.check(ctx); err != nil {
					return err
				}
				smooth := smoothStroke(path)
				first := smooth[0]
				if err := sendMouse(first, 0); err != nil {
					return err
				}
				g.point = cursor()
				time.Sleep(15 * time.Millisecond)
				if err := g.check(ctx); err != nil {
					return err
				}
				if err := g.stroke(ctx, smooth, w.MOUSEEVENTF_LEFTDOWN, w.MOUSEEVENTF_LEFTUP); err != nil {
					return err
				}
				g.point = cursor()
				if si+1 < len(physStrokes) {
					time.Sleep(20 * time.Millisecond)
				}
			}
			return nil
		})
	case "click", "double", "right", "drag":
		return withHUDClickThrough(func() error {
			path := make([]image.Point, len(a.Points))
			for i, p := range a.Points {
				path[i] = physical(p, size, g.screen)
				if i == 0 || i == len(path)-1 {
					if err := u.inspect(g.win, &path[i], false); err != nil {
						return err
					}
				}
			}
			if err := g.check(ctx); err != nil {
				return err
			}
			first := path[0]
			if err := sendMouse(first, 0); err != nil {
				return err
			}
			g.point = cursor()
			time.Sleep(15 * time.Millisecond)
			down, up := w.MOUSEEVENTF_LEFTDOWN, w.MOUSEEVENTF_LEFTUP
			if a.Tool == "right" {
				down, up = w.MOUSEEVENTF_RIGHTDOWN, w.MOUSEEVENTF_RIGHTUP
			}
			count := 1
			if a.Tool == "double" {
				count++
			}
			for i := range count {
				if i > 0 {
					if err := u.inspect(g.win, &first, false); err != nil {
						return err
					}
				}
				if err := g.check(ctx); err != nil {
					return err
				}
				if err := g.stroke(ctx, path, down, up); err != nil {
					return err
				}
			}
			return nil
		})
	}
	return invalid
}

// sendMouse injects an OS-level absolute pointer event via SendInput so WinUI 3
// / DirectInk apps (such as Windows 11 Paint) receive genuine hover, click, and
// stroke input after interacting with ribbon controls.
func sendMouse(pt image.Point, flags w.MOUSE_EVENT_FLAGS) error {
	vx := int(w.GetSystemMetrics(w.SM_XVIRTUALSCREEN))
	vy := int(w.GetSystemMetrics(w.SM_YVIRTUALSCREEN))
	vw := max(1, int(w.GetSystemMetrics(w.SM_CXVIRTUALSCREEN)))
	vh := max(1, int(w.GetSystemMetrics(w.SM_CYVIRTUALSCREEN)))
	dx := int32(math.Round(float64(pt.X-vx) * 65535.0 / float64(max(1, vw-1))))
	dy := int32(math.Round(float64(pt.Y-vy) * 65535.0 / float64(max(1, vh-1))))
	e := w.INPUT{Type_: w.INPUT_MOUSE}
	*e.Mi() = w.MOUSEINPUT{
		Dx:      dx,
		Dy:      dy,
		DwFlags: flags | w.MOUSEEVENTF_MOVE | w.MOUSEEVENTF_ABSOLUTE | w.MOUSEEVENTF_VIRTUALDESK,
	}
	if n, _ := w.SendInput(1, &e, int32(unsafe.Sizeof(e))); n != 1 {
		return errors.New("pointer blocked")
	}
	return nil
}

func (g guard) stroke(ctx context.Context, path []image.Point, down, up w.MOUSE_EVENT_FLAGS) error {
	last := path[0]
	if err := sendMouse(last, down); err != nil {
		return err
	}
	defer func() {
		if len(path) == 1 {
			time.Sleep(20 * time.Millisecond)
		} else {
			time.Sleep(12 * time.Millisecond)
		}
		_ = sendMouse(last, up)
	}()
	if len(path) > 1 {
		time.Sleep(15 * time.Millisecond)
	}
	stepPx := 5
	delay := 4 * time.Millisecond
	if len(path) > 2 {
		stepPx = 8
		delay = 3 * time.Millisecond
	}
	for i, to := range path[1:] {
		from := path[i]
		delta := to.Sub(from)
		steps := max(delta.X, -delta.X, delta.Y, -delta.Y)/stepPx + 1
		for j := 1; j <= steps; j++ {
			cur := foreground()
			switch {
			case ctx.Err() != nil:
				return errors.New("drag interrupted: canceled")
			case g.freeze != nil && g.freeze.Load():
				return errors.New("drag interrupted: paused")
			case cursorMoved(cursor(), last):
				return errors.New("drag interrupted: cursor moved")
			case cur.Handle != g.win.Handle || cur.PID != g.win.PID:
				return errors.New("drag interrupted: foreground changed")
			case w.GetAsyncKeyState(27)&-32767 != 0:
				return errors.New("drag interrupted: Escape pressed")
			case bounds() != g.screen:
				return errors.New("drag interrupted: display changed")
			}
			last = from.Add(delta.Mul(j).Div(steps))
			if err := sendMouse(last, 0); err != nil {
				return errors.New("drag failed")
			}
			time.Sleep(delay)
		}
	}
	return nil
}

// smoothStroke densifies multi-point drawing polylines with Catmull-Rom
// interpolation so coarse VLM control points render as smooth organic curves.
func smoothStroke(pts []image.Point) []image.Point {
	n := len(pts)
	if n < 3 {
		return pts
	}
	dx, dy := pts[0].X-pts[n-1].X, pts[0].Y-pts[n-1].Y
	closed := dx*dx+dy*dy <= 16
	at := func(i int) image.Point {
		if closed {
			m := n - 1
			if m <= 0 {
				return pts[0]
			}
			return pts[((i%m)+m)%m]
		}
		if i < 0 {
			return pts[0]
		}
		if i >= n {
			return pts[n-1]
		}
		return pts[i]
	}
	const subs = 4
	out := make([]image.Point, 0, (n-1)*subs+1)
	out = append(out, pts[0])
	for i := 0; i < n-1; i++ {
		p0, p1, p2, p3 := at(i-1), at(i), at(i+1), at(i+2)
		for s := 1; s <= subs; s++ {
			t := float64(s) / float64(subs)
			t2 := t * t
			t3 := t2 * t
			interp := func(a, b, c, d int) int {
				v := 0.5 * (2*float64(b) +
					(-float64(a)+float64(c))*t +
					(2*float64(a)-5*float64(b)+4*float64(c)-float64(d))*t2 +
					(-float64(a)+3*float64(b)-3*float64(c)+float64(d))*t3)
				if v >= 0 {
					return int(v + 0.5)
				}
				return int(v - 0.5)
			}
			pt := image.Pt(interp(p0.X, p1.X, p2.X, p3.X), interp(p0.Y, p1.Y, p2.Y, p3.Y))
			if pt != out[len(out)-1] {
				out = append(out, pt)
			}
		}
	}
	return out
}

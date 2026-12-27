package desktop

import (
	"context"
	"errors"
	"fmt"
	"image"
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

func shortcut(combo string) (err error) {
	parts := strings.Split(combo, "+")
	if len(parts) > 3 {
		return invalid
	}
	for i, name := range parts {
		if keys[name] == 0 || i < len(parts)-1 && name != "ctrl" && name != "alt" && name != "shift" {
			return invalid
		}
	}
	if strings.Contains(combo, "alt") && strings.HasSuffix(combo, "+f4") || strings.Contains(combo, "shift") && strings.HasSuffix(combo, "+delete") || len(parts) > 1 && keys[parts[len(parts)-1]] == 27 {
		return invalid
	}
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
	deadline := time.Now().Add(2500 * time.Millisecond)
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
		} else if cur.Handle != 0 && cur.Handle != prev.Handle {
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
	if keyboard && a.Tool != "annotate" && (len(a.Points) > 0 || a.Tool == "scroll") {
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
		if strings.HasSuffix(combo, "enter") || strings.HasSuffix(combo, "space") {
			if err := u.inspect(g.win, nil); err != nil {
				return err
			}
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
		if err := u.inspect(g.win, nil); err != nil {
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
	case "click", "double", "right", "drag":
		return withHUDClickThrough(func() error {
			path := make([]image.Point, len(a.Points))
			for i, p := range a.Points {
				path[i] = physical(p, size, g.screen)
				if i == 0 || i == len(path)-1 {
					if err := u.inspect(g.win, &path[i]); err != nil {
						return err
					}
				}
			}
			if err := g.check(ctx); err != nil {
				return err
			}
			first := path[0]
			if ok, _ := w.SetCursorPos(int32(first.X), int32(first.Y)); ok == 0 {
				return errors.New("pointer blocked")
			}
			g.point = first
			down, up := w.MOUSEEVENTF_LEFTDOWN, w.MOUSEEVENTF_LEFTUP
			if a.Tool == "right" {
				down, up = w.MOUSEEVENTF_RIGHTDOWN, w.MOUSEEVENTF_RIGHTUP
			}
			count := 1
			if a.Tool == "double" {
				count++
			}
			for range count {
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

func (g guard) stroke(ctx context.Context, path []image.Point, down, up w.MOUSE_EVENT_FLAGS) error {
	w.Mouse_event(down, 0, 0, 0, 0)
	defer w.Mouse_event(up, 0, 0, 0, 0)
	last := path[0]
	for i, to := range path[1:] {
		from := path[i]
		delta := to.Sub(from)
		steps := max(delta.X, -delta.X, delta.Y, -delta.Y)/5 + 1
		for j := 1; j <= steps; j++ {
			cur := foreground()
			if ctx.Err() != nil || g.freeze != nil && g.freeze.Load() || cursor() != last || cur.Handle != g.win.Handle || cur.PID != g.win.PID || w.GetAsyncKeyState(27)&-32767 != 0 || bounds() != g.screen {
				return errors.New("drag interrupted")
			}
			last = from.Add(delta.Mul(j).Div(steps))
			if ok, _ := w.SetCursorPos(int32(last.X), int32(last.Y)); ok == 0 {
				return errors.New("drag failed")
			}
			time.Sleep(4 * time.Millisecond)
		}
	}
	return nil
}

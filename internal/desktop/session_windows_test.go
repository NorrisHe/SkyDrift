package desktop

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"os"
	"strings"
	"testing"
	"time"
)

func TestRepeatedInput(t *testing.T) {
	history := []string{`["type","apple"]`}
	a, err := parse(`{"action":"type","text":"apple"}`)
	if err != nil || !repeated(a, history) {
		t.Fatal("duplicate input in another format")
	}
	a.Text = "pear"
	if repeated(a, history) {
		t.Fatal("distinct input rejected")
	}
}

func TestCheckpointAndCancel(t *testing.T) {
	t.Setenv("LOCALAPPDATA", t.TempDir())
	o := Options{Session: "work", Remember: "project=Lime"}
	if err := o.Control("note"); err != nil {
		t.Fatal(err)
	}
	o.Remember = "PROJECT=Blue"
	if err := o.Control("note"); err != nil {
		t.Fatal(err)
	}
	if err := edit("work", func(s *checkpoint) error {
		if len(s.Notes) != 1 || s.Notes[0] != "PROJECT=Blue" {
			t.Fatalf("%+v", s)
		}
		s.Owner = "first"
		s.Status = "running"
		s.PCM = []byte{1, 2}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	go watchOwner(ctx, "work", "first", cancel)
	if err := o.Control("pause"); err != nil {
		t.Fatal(err)
	}
	select {
	case <-ctx.Done():
	case <-time.After(2 * time.Second):
		t.Fatal("stale owner")
	}
	if err := o.Control("cancel"); err != nil {
		t.Fatal(err)
	}
	if err := edit("work", func(s *checkpoint) error {
		if s.Status != "cancelled" || len(s.PCM) != 0 || len(s.Notes) != 1 {
			t.Fatalf("%+v", s)
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if edit("../other", nil) == nil {
		t.Fatal("invalid session name")
	}
}

func TestMemory(t *testing.T) {
	now := image.NewRGBA(image.Rect(0, 0, 1280, 800))
	old := image.NewRGBA(now.Rect)
	old.SetRGBA(0, 0, color.RGBA{B: 255, A: 255})
	memory := withMemory(now, old)
	if memory.Rect.Dy() > 960 || memory.RGBAAt(0, 664).B != 255 {
		t.Fatal("memory strip")
	}
}

func TestEventInput(t *testing.T) {
	var out bytes.Buffer
	err := (Options{Live: true, Session: "work"}).Realtime(t.Context(), false, false, false, strings.NewReader("{\"type\":\"response.create\",\"event_id\":\"x\"}\n"), &out)
	if err != nil || !strings.Contains(out.String(), "invalid input") {
		t.Fatal(err, out.String())
	}
}

func TestInvalidKeys(t *testing.T) {
	for _, name := range []string{"shift+delete", "alt+f4", "ctrl+shift+escape", "win+r", "x+y"} {
		if shortcut(name) == nil {
			t.Fatal(name)
		}
	}
}

func TestTerminalResults(t *testing.T) {
	for _, tool := range []string{"refused", "failed"} {
		a, err := parse(`["` + tool + `"]`)
		if err != nil || a.Tool != tool {
			t.Fatal(tool, err)
		}
		var ui uiState
		ui.applyEvent(message{"type": "response.done", "response": &response{Status: tool}})
		if ui.phase == "DONE" || resultText(tool) == "" || !strings.Contains(ui.statusText, resultText(tool)) {
			t.Fatal(ui.statusText)
		}
	}
}

func TestClickLoops(t *testing.T) {
	a, _ := parse(`["click",587,211]`)
	b := `["click",644,211]`
	c := `["click",588,211]`
	for _, tc := range []struct {
		history []string
		block   bool
	}{
		{[]string{c, c}, false},
		{[]string{c, c, `["click",589,210]`}, true},
		{[]string{b, c, `["click",645,209]`}, true},
		{[]string{b, c, `["click",655,211]`}, false},
		{[]string{b, `["key","tab"]`, b}, false},
	} {
		if repeated(a, tc.history) != tc.block {
			t.Fatal(tc.history)
		}
	}
}

func TestIrregularClickRecovery(t *testing.T) {
	history := []string{`["launch","paint"]`, `["click",587,208]`, `["click",587,208]`, `["click",644,208]`, `["click",586,161]`}
	click, _ := parse(`["click",587,208]`)
	if repeated(click, history[:3]) || !repeated(click, history) {
		t.Fatal("expected recovery on return to the earlier target")
	}
	inst := nextInstruction(nil, guard{win: window{PID: uint32(os.Getpid())}}, checkpoint{History: history}, true, 0)
	if !strings.Contains(inst, "The duplicate action was blocked.") || !strings.Contains(inst, "use it now") {
		t.Fatal("missing worker recovery signal or selection context")
	}
	draw, err := parse(`["draw",[[[300,400],[320,420]]]]`)
	if err != nil || repeated(draw, history) || repeated(click, append(history, `["draw","2 strokes"]`, history[1])) {
		t.Fatal("a stroke must break the click sequence", err)
	}
}

func TestClientPolicy(t *testing.T) {
	for _, exe := range []string{`C:\Windows\System32\CMD.EXE`, "pwsh.exe", "WindowsTerminal.exe", "regedit.exe"} {
		if !restrictedProcess(exe) {
			t.Error(exe)
		}
	}
	if restrictedProcess("notepad.exe") {
		t.Fatal("editor blocked")
	}
	for _, combo := range []string{"ctrl+enter", "alt+s", "shift+delete", "alt+f4", "ctrl+shift+enter"} {
		if checkShortcut(combo) != errManual {
			t.Error(combo)
		}
	}
	for _, combo := range []string{"ctrl+s", "ctrl+h", "enter", "shift+left"} {
		if checkShortcut(combo) != nil {
			t.Error(combo)
		}
	}
}

package desktop

import (
	"bytes"
	"context"
	"image"
	"image/color"
	"os"
	"path/filepath"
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

func TestLegacySession(t *testing.T) {
	base := t.TempDir()
	t.Setenv("LOCALAPPDATA", base)
	t.Chdir(base)
	dir := filepath.Join(base, "SkyDrift", "sessions")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "session-work.json")
	old := `{"status":"paused","keyboard":true,"window":[1,2,"Editor"],"typing":"hello","notes":["key=value"],"history":[["type","hi"]],"facts":["one"],"audio":[null,"bin/desktop-1/goal.pcm"]}`
	if err := os.WriteFile(path, []byte(old), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll("bin/desktop-1", 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("bin/desktop-1/goal.pcm", []byte{1, 2}, 0600); err != nil {
		t.Fatal(err)
	}
	if err := edit("work", func(s *checkpoint) error {
		if s.Window != (window{1, 2, "Editor"}) || !s.Keyboard || s.Typed != -1 || s.Typing != "hello" || s.History[0] != `["type","hi"]` || s.Facts[0] != "one" || s.Notes[0] != "key=value" {
			t.Fatal("lost legacy context")
		}
		return s.resumeAudio()
	}); err != nil {
		t.Fatal(err)
	}
	if err := edit("work", func(s *checkpoint) error {
		if !bytes.Equal(s.PCM, []byte{1, 2}) || s.LegacyPCM != "" {
			t.Fatal("recording not migrated")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(path); err != nil || string(b) != old {
		t.Fatal("legacy file changed")
	}
	if err := (&checkpoint{LegacyPCM: "../goal.pcm"}).resumeAudio(); err == nil {
		t.Fatal("accepted external file")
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

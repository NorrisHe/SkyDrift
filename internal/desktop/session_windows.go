package desktop

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"golang.org/x/sys/windows"
)

type checkpoint struct {
	Status     string
	Notes      []string
	History    []string
	Facts      []string
	LegacyGoal string `json:",omitempty"`
	LegacyPCM  string `json:",omitempty"`
	Window     window
	Goal       string `json:",omitempty"`
	PCM        []byte
	Keyboard   bool
	Owner      string
	Typing     string
	Writer     string
	Typed      int
}

type StepMetrics struct {
	Step      int     `json:"step"`
	Action    string  `json:"action"`
	Tool      string  `json:"tool,omitempty"`
	Points    []int   `json:"points,omitempty"`
	CaptureMs float64 `json:"capture_ms"`
	SSIMMs    float64 `json:"ssim_ms,omitempty"`
	SSIMHit   bool    `json:"ssim_hit,omitempty"`
	RPCMs     float64 `json:"rpc_ms"`
	ExecMs    float64 `json:"exec_ms"`
	TotalMs   float64 `json:"total_ms"`
	Pipeline  bool    `json:"pipeline,omitempty"`
}

type Options struct {
	video                                          *videoSource
	control                                        *controlPool
	freeze                                         *atomic.Bool
	micMuted                                       *atomic.Bool
	onMic                                          func(rms float64, voiced bool)
	onEvent                                        func(map[string]any)
	onVideo                                        func(*videoSource)
	Network                                        Network
	Goal, PCM, Session, Start, Remember, ForgetKey string
	Audio                                          []byte
	Live, Keyboard, Resume, Video                  bool
	Steps, Delay                                   int
	Progress                                       func(string)
	OnStep                                         func(StepMetrics)
}

var validName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)
var validKey = regexp.MustCompile(`^[\pL\pN_.-]{1,48}$`)

func noteKey(note string) string {
	k, _, ok := strings.Cut(note, "=")
	k = strings.TrimSpace(k)
	if ok && validKey.MatchString(k) {
		return strings.ToLower(k)
	}
	return ""
}

func (s *checkpoint) note(text, forget string) error {
	key := noteKey(text)
	if forget != "" {
		if !validKey.MatchString(forget) {
			return errors.New("invalid note key")
		}
		key = strings.ToLower(forget)
	} else if strings.TrimSpace(text) == "" || utf8.RuneCountInString(text) > 200 || key != "" && strings.TrimSpace(strings.SplitN(text, "=", 2)[1]) == "" {
		return errors.New("invalid note")
	}
	if key != "" {
		n := len(s.Notes)
		s.Notes = slices.DeleteFunc(s.Notes, func(v string) bool { return noteKey(v) == key })
		if forget != "" && len(s.Notes) == n {
			return errors.New("unknown note key")
		}
	}
	if forget == "" {
		s.Notes = append(s.Notes, text)
		s.Notes = s.Notes[max(0, len(s.Notes)-12):]
	}
	return nil
}

func readLegacy(path string, s *checkpoint) error {
	data, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	var old struct {
		Status, Typing      string
		Typed               *int
		Keyboard            bool
		Notes, Facts, Audio []string
		History, Window     []json.RawMessage
	}
	if err := json.Unmarshal(data, &old); err != nil {
		return err
	}
	s.Status, s.Notes, s.Keyboard, s.Facts = old.Status, old.Notes, old.Keyboard, old.Facts
	if s.Status == "running" {
		s.Status = "paused"
	}
	s.Typing = old.Typing
	if old.Typed != nil {
		s.Typed = *old.Typed
	} else if s.Typing != "" {
		s.Typed = -1
	}
	for _, action := range old.History {
		s.History = append(s.History, string(action))
	}
	if len(old.Audio) == 2 {
		s.LegacyGoal, s.LegacyPCM = old.Audio[0], old.Audio[1]
	}
	if len(old.Window) == 3 {
		for i, dst := range []any{&s.Window.Handle, &s.Window.PID, &s.Window.Title} {
			if err := json.Unmarshal(old.Window[i], dst); err != nil {
				return err
			}
		}
	}
	return nil
}

func (s *checkpoint) resumeAudio() error {
	if s.Goal != "" && len(s.PCM) == 0 && s.LegacyGoal == "" && s.LegacyPCM == "" {
		return nil
	}
	var err error
	if s.LegacyGoal != "" {
		s.PCM, err = synth(s.LegacyGoal)
	} else if s.LegacyPCM != "" {
		// Legacy recordings must stay inside the local run directory.
		root, e := os.OpenRoot("bin")
		if e != nil {
			return e
		}
		defer root.Close()
		base, e := filepath.Abs("bin")
		if e != nil {
			return e
		}
		path, e := filepath.Abs(s.LegacyPCM)
		if e != nil {
			return e
		}
		rel, e := filepath.Rel(base, path)
		if e != nil || !strings.HasPrefix(rel, "desktop-") || filepath.Base(rel) != "goal.pcm" {
			return errors.New("expected a local desktop recording under bin")
		}
		s.PCM, err = root.ReadFile(rel)
	}
	if err != nil {
		return err
	}
	if len(s.PCM) == 0 || len(s.PCM) > 960000 || len(s.PCM)%2 != 0 {
		return errors.New("missing or invalid session audio")
	}
	s.LegacyGoal, s.LegacyPCM = "", ""
	return nil
}

func edit(name string, fn func(*checkpoint) error) error {
	if !validName.MatchString(name) {
		return errors.New("invalid session name")
	}
	base, err := os.UserCacheDir()
	if err != nil {
		return err
	}
	dir := filepath.Join(base, "SkyDrift", "sessions")
	if err = os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	path := filepath.Join(dir, "desktop-"+name)
	lock, err := os.OpenFile(path+".lock", os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return err
	}
	defer lock.Close()
	var ov windows.Overlapped
	if err = windows.LockFileEx(windows.Handle(lock.Fd()), windows.LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov); err != nil {
		return err
	}
	defer windows.UnlockFileEx(windows.Handle(lock.Fd()), 0, 1, 0, &ov)
	var s checkpoint
	data, err := os.ReadFile(path + ".json")
	if err == nil {
		if err = json.Unmarshal(data, &s); err != nil {
			return err
		}
	} else if os.IsNotExist(err) {
		if err := readLegacy(filepath.Join(dir, "session-"+name+".json"), &s); err != nil {
			return err
		}
	} else {
		return err
	}
	if err = fn(&s); err != nil {
		if err == readOnly {
			return nil
		}
		return err
	}
	out, err := json.Marshal(&s)
	if err != nil {
		return err
	}
	if string(data) == string(out) {
		return nil
	}
	if err = os.WriteFile(path+".tmp", out, 0600); err != nil {
		return err
	}
	return os.Rename(path+".tmp", path+".json")
}

// Poll the small owner field without repeatedly decoding the audio payload.
func watchOwner(ctx context.Context, name, owner string, cancel context.CancelFunc) {
	base, err := os.UserCacheDir()
	if err != nil {
		cancel()
		return
	}
	path := filepath.Join(base, "SkyDrift", "sessions", "desktop-"+name+".json")
	var last time.Time
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-tick.C:
			info, err := os.Stat(path)
			if err != nil {
				cancel()
				return
			}
			if info.ModTime() == last {
				continue
			}
			last = info.ModTime()
			data, err := os.ReadFile(path)
			var state struct{ Owner string }
			if err != nil || json.Unmarshal(data, &state) != nil || state.Owner != owner {
				cancel()
				return
			}
		}
	}
}

var readOnly = errors.New("read only")

func (o Options) Control(command string) error {
	return edit(o.Session, func(s *checkpoint) error {
		switch command {
		case "status":
			fmt.Println(s.Status, len(s.Notes), "notes")
			return readOnly
		case "forget":
			*s = checkpoint{}
		case "cancel":
			*s = checkpoint{Notes: s.Notes, Status: "cancelled"}
		case "pause":
			if s.Status != "running" {
				return errors.New("no active task")
			}
			s.Status = "paused"
		case "note":
			if err := s.note(o.Remember, o.ForgetKey); err != nil {
				return err
			}
			if s.Status == "running" {
				s.Status = "paused"
			}
		default:
			return errors.New("unknown command")
		}
		s.Owner = ""
		return nil
	})
}

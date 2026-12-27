// Command skydrift runs the Windows desktop agent.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"

	"golang.org/x/sys/windows"
	"skydrift/internal/desktop"
)

// attachParentConsole reattaches stdout/stderr when a windowsgui binary is
// invoked with CLI flags from PowerShell or cmd, while keeping double-click
// GUI launches completely console-free.
func attachParentConsole() {
	const attachParent = ^uintptr(0)
	if r, _, _ := windows.NewLazySystemDLL("kernel32.dll").NewProc("AttachConsole").Call(attachParent); r != 0 {
		if f, err := os.OpenFile("CONOUT$", os.O_WRONLY, 0); err == nil {
			os.Stdout = f
			os.Stderr = f
			log.SetOutput(f)
		}
		if in, err := os.OpenFile("CONIN$", os.O_RDONLY, 0); err == nil {
			os.Stdin = in
		}
	}
}

func main() {
	var o desktop.Options
	flag.StringVar(&o.Network.Local, "ip", "127.0.0.1", "local Tailscale IPv4 or loopback")
	flag.StringVar(&o.Network.Peer, "peer", "127.0.0.1", "trusted gateway IPv4")
	flag.IntVar(&o.Network.Port, "port", 18935, "KCP signaling port")
	flag.StringVar(&o.Goal, "goal", "", "spoken goal synthesized by Windows")
	flag.StringVar(&o.PCM, "pcm", "", "16 kHz mono PCM16LE file")
	flag.StringVar(&o.Session, "session", "", "named local task")
	flag.StringVar(&o.Remember, "remember", "", "save a note or key=value")
	flag.StringVar(&o.ForgetKey, "forget-key", "", "remove a named note")
	flag.StringVar(&o.Start, "start", "", "launch an allowlisted app before a live task")
	flag.BoolVar(&o.Live, "live", false, "enable desktop input")
	flag.BoolVar(&o.Keyboard, "keyboard-only", false, "disable pointer input")
	flag.BoolVar(&o.Resume, "resume", false, "resume a paused task")
	flag.IntVar(&o.Delay, "delay", 0, "seconds to focus the target window")
	flag.IntVar(&o.Steps, "steps", 12, "maximum decisions (1-50)")
	flag.BoolVar(&o.Video, "video", false, "stream the entire display continuously using H.264")
	realtime := flag.Bool("realtime", false, "read JSONL events on stdin")
	ui := flag.Bool("ui", false, "launch native desktop UI (main window, tray, and floating HUD)")
	mic := flag.Bool("microphone", false, "listen to the default microphone")
	audio := flag.Bool("audio-input", false, "accept PCM via JSONL")
	speak := flag.Bool("speak", false, "speak replies using Windows SAPI")
	controls := map[string]*bool{}
	for _, cmd := range []string{"pause", "cancel", "forget", "status"} {
		controls[cmd] = flag.Bool(cmd, false, cmd+" named task")
	}
	flag.Parse()
	if flag.NArg() != 0 {
		log.Fatal("unexpected positional arguments")
	}
	command := ""
	sources := 0
	for _, set := range []bool{o.Goal != "", o.PCM != "", o.Resume, *realtime || *mic || *audio} {
		if set {
			sources++
		}
	}
	for cmd, set := range controls {
		if *set {
			command = cmd
			sources++
		}
	}
	if o.Remember != "" || o.ForgetKey != "" {
		command = "note"
		sources++
	}
	if *ui || (sources == 0 && command == "") {
		ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
		defer stop()
		autoStart := o.Network.Peer != "127.0.0.1" || *mic || o.Video
		if err := o.ServeDesktopApp(ctx, *mic, *speak, autoStart); err != nil && ctx.Err() == nil {
			log.Fatal(err)
		}
		return
	}
	attachParentConsole()
	if sources != 1 || o.Remember != "" && o.ForgetKey != "" {
		log.Fatal("choose one input or session command")
	}
	if command != "" {
		if err := o.Control(command); err != nil {
			log.Fatal(err)
		}
		return
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if *mic || *audio || *realtime {
		if err := o.Realtime(ctx, *mic, *audio, *speak, os.Stdin, os.Stdout); err != nil {
			log.Fatal(err)
		}
		return
	}
	if *speak {
		log.Fatal("--speak requires realtime mode")
	}
	o.Progress = func(raw string) { fmt.Println(raw) }
	status, err := o.Run(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(status)
}

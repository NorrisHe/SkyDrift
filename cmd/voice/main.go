package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/netip"
	"os"
	"os/signal"
	"time"

	"github.com/xtaci/kcp-go/v5"

	"skydrift/app"
	"skydrift/inference"
	p "skydrift/protocol"
	"skydrift/server"
	"skydrift/transport"
	"skydrift/transport/media"
)

var (
	listen  = flag.Bool("serve", false, "run model gateway")
	omni    = flag.Bool("omni", false, "native audio + Paint window mode (both peers)")
	replay  = flag.String("paint-replay", "", "replay before.png and after.png from a Paint run without desktop input")
	ip      = flag.String("ip", "127.0.0.1", "local Tailscale IPv4 or loopback")
	peer    = flag.String("peer", "127.0.0.1", "other Tailscale IPv4 or loopback")
	port    = flag.String("port", "18933", "KCP port")
	pcm     = flag.String("pcm", "", "mono PCM16LE at 16 kHz")
	out     = flag.String("out", ".", "existing output parent")
	asr     = flag.String("asr", "ws://127.0.0.1:18931/v1/realtime?intent=transcription", "SGLang-Omni ASR")
	planner = flag.String("planner", "http://127.0.0.1:18932/next", "planner endpoint")
)

func main() {
	flag.Parse()
	if *replay != "" && (!*omni || *listen) {
		log.Fatal("-paint-replay requires an Omni client")
	}
	for _, s := range []string{*ip, *peer} {
		a, err := netip.ParseAddr(s)
		if err != nil || !a.Is4() || (!a.IsLoopback() && !netip.MustParsePrefix("100.64.0.0/10").Contains(a)) {
			log.Fatal("use a trusted Tailscale IPv4 or loopback")
		}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if *listen {
		l, err := kcp.ListenWithOptions(net.JoinHostPort(*ip, *port), nil, 0, 0)
		if err != nil {
			log.Fatal(err)
		}
		defer l.Close()
		context.AfterFunc(ctx, func() { l.Close() })
		log.Print("KCP ", l.Addr())
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			host, _, _ := net.SplitHostPort(c.RemoteAddr().String())
			if host != *peer {
				c.Close()
				continue
			}
			go func() {
				if err := serve(ctx, transport.Wrap(c)); err != nil {
					log.Print(err)
				}
			}()
		}
	}
	if err := client(ctx); err != nil {
		log.Fatal(err)
	}
}

func serve(parent context.Context, l *transport.Link) error {
	defer l.Close()
	ctx, cancel := context.WithTimeout(parent, 100*time.Second)
	defer cancel()
	e, err := l.Receive()
	if err != nil {
		return err
	}
	if e.Kind != p.Hello || e.Epoch != 1 {
		return server.ErrProtocol
	}
	pc, err := media.NewPeer(net.ParseIP(*ip), false)
	if err != nil {
		return err
	}
	defer pc.Close()
	if err = pc.Negotiate(ctx, l, 0); err != nil {
		return err
	}
	if *omni {
		return server.Omni(ctx, l, pc.PCM, "http://127.0.0.1:18934/next")
	}
	return server.Voice(ctx, l, inference.Realtime{URL: *asr, PCM: pc.PCM}, inference.Qwen{URL: *planner})
}

func client(parent context.Context) error {
	ctx, cancel := context.WithTimeout(parent, 90*time.Second)
	defer cancel()
	b, err := os.ReadFile(*pcm)
	if err != nil {
		return err
	}
	n := (len(b) + media.FrameBytes - 1) / media.FrameBytes
	if n == 0 || n > media.MaxFrames || len(b)%2 != 0 {
		return errors.New("expected 0-30s PCM16LE")
	}
	l, err := transport.Dial("kcp", net.JoinHostPort(*peer, *port))
	if err != nil {
		return err
	}
	defer l.Close()
	stop := context.AfterFunc(ctx, func() { l.Close() })
	defer stop()
	pc, err := media.NewPeer(net.ParseIP(*ip), true)
	if err != nil {
		return err
	}
	defer pc.Close()
	if err = pc.Negotiate(ctx, l, n); err != nil {
		return err
	}
	go func() {
		if err := pc.SendPCM(ctx, b); err != nil {
			log.Print(err)
			cancel()
		}
	}()
	if *omni {
		return app.Paint(ctx, l, *out, *replay)
	}
	notes, err := app.NewNotes(*out)
	if err != nil {
		return err
	}
	fmt.Printf("Pion L16 %d frames, KCP control, workspace %s\n", n, notes.Root)
	return notes.Run(ctx, l)
}

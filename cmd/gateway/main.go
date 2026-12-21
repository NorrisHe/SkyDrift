// Command gateway accepts desktop requests from one trusted WebRTC peer.
package main

import (
	"context"
	"flag"
	"log"
	"os"
	"os/signal"

	"skydrift/internal/desktop"
)

func main() {
	var n desktop.Network
	flag.StringVar(&n.Local, "ip", "127.0.0.1", "local Tailscale IPv4 or loopback")
	flag.StringVar(&n.Peer, "peer", "127.0.0.1", "trusted desktop IPv4")
	flag.IntVar(&n.Port, "port", 18935, "KCP signaling port")
	flag.Parse()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := n.Serve(ctx); err != nil && ctx.Err() == nil {
		log.Fatal(err)
	}
}

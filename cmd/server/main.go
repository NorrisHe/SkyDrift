package main

import (
	"context"
	"flag"
	"log"
	"net"

	"skydrift/inference"
	p "skydrift/protocol"
	"skydrift/server"
	"skydrift/transport"
)

func main() {
	addr := flag.String("addr", "127.0.0.1:18768", "loopback IP:port")
	mode := flag.String("net", "tcp", "tcp or kcp")
	delay := flag.Duration("delay", 0, "delay per replay chunk")
	flag.Parse()
	l, err := transport.Listen(*mode, *addr)
	if err != nil {
		log.Fatal(err)
	}
	defer l.Close()
	log.Println("SkyDrift replay", *mode, l.Addr())
	engine := inference.Replay{Delay: *delay}
	for {
		c, err := l.Accept()
		if err != nil {
			log.Fatal(err)
		}
		go func(c net.Conn) {
			link := transport.Wrap(c)
			if e, err := link.Receive(); err != nil || e.Kind != p.Hello || e.Epoch != 1 {
				link.Close()
				return
			}
			if err := server.Serve(context.Background(), link, engine); err != nil {
				log.Print(err)
			}
		}(c)
	}
}

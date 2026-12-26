package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"skydrift/internal/desktop"
	"skydrift/transport/media"
)

func check(err error) {
	if err != nil {
		panic(err)
	}
}
func main() {
	ctx := context.Background()
	n := desktop.Network{Local: os.Getenv("DESKTOP_IP"), Peer: os.Getenv("GATEWAY_IP"), Port: 18935}
	ch, err := n.Connect(ctx)
	check(err)
	defer ch.Close()
	var video *media.Channel
	in := json.NewDecoder(os.Stdin)
	out := json.NewEncoder(os.Stdout)
	var stamp, pin int64
	var stream string
	for {
		var req struct {
			Path string
			Turn desktop.Turn
		}
		if in.Decode(&req) != nil {
			return
		}
		t := req.Turn
		send := func(units [][]byte, pin int64) {
			for i, b := range units {
				stamp += 100000000
				check(video.Send(desktop.Turn{Direct: t.StepID != "", Stream: t.Stream, Frame: b, Stamp: stamp, Key: i == 0, Pin: pin}))
				var ack int64
				check(video.Receive(&ack))
				if ack != stamp {
					panic("ack")
				}
			}
		}
		switch req.Path {
		case "preencode":
			if video == nil {
				video, err = n.Connect(ctx)
				check(err)
				defer video.Close()
				stream = t.Stream
			}
			t.Stream = stream
			send(t.Units, 0)
			pin = stamp
			send(t.Units, pin)
			check(out.Encode(map[string]bool{"ok": true}))
			continue
		case "video":
			t.Stream = stream
			if t.Pin > 0 {
				t.Pin = pin
			}
			send(t.Units, t.Pin)
			t.Stamp = 0
			t.Units = nil
		case "audio":
			t.Partial = true
			t.PreviewStream = stream
			t.Pin = pin
		}
		answer, err := desktop.Ask(ctx, ch, t)
		if err != nil {
			panic(fmt.Sprint(req.Path, err))
		}
		check(out.Encode(answer))
	}
}

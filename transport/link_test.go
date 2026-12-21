package transport

import (
	"net"
	"testing"
)

func TestFrameLimit(t *testing.T) {
	a, z := net.Pipe()
	defer a.Close()
	defer z.Close()
	go z.Write([]byte{255, 255, 255, 255})
	if _, err := Wrap(a).Receive(); err != ErrSize {
		t.Fatal(err)
	}
}

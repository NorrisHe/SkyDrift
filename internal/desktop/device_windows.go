package desktop

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

var winmm = windows.NewLazySystemDLL("winmm.dll")

type waveHeader struct {
	Data           *int16
	Size, Recorded uint32
	User           uintptr
	Flags, Loops   uint32
	Next, Reserved uintptr
}

type waveBlock struct {
	header  waveHeader
	samples [160]int16
}

type device struct {
	prefix   string
	handle   uintptr
	buffers  [12]waveBlock
	prepared int
	pin      runtime.Pinner
}

func wave(name string, args ...uintptr) error {
	r, _, _ := winmm.NewProc(name).Call(args...)
	if r != 0 {
		return fmt.Errorf("%s failed (%d)", name, r)
	}
	return nil
}

func (d *device) buffer(op string, b *waveBlock) error {
	return wave(d.prefix+op, d.handle, uintptr(unsafe.Pointer(&b.header)), unsafe.Sizeof(b.header))
}

func (d *device) open(in bool) error {
	d.prefix = "waveOut"
	if in {
		d.prefix = "waveIn"
	}
	format := [9]uint16{1, 1, 16000, 0, 32000, 0, 2, 16, 0}
	d.pin.Pin(d)
	defer runtime.KeepAlive(&format)
	if err := wave(d.prefix+"Open", uintptr(unsafe.Pointer(&d.handle)), 0xffffffff, uintptr(unsafe.Pointer(&format)), 0, 0, 0); err != nil {
		return err
	}
	for i := range d.buffers {
		b := &d.buffers[i]
		b.header = waveHeader{Data: &b.samples[0], Size: 320}
		if err := d.buffer("PrepareHeader", b); err != nil {
			return err
		}
		d.prepared++
		if in {
			if err := d.buffer("AddBuffer", b); err != nil {
				return err
			}
		}
	}
	if in {
		return wave("waveInStart", d.handle)
	}
	return nil
}

func (d *device) close() {
	if d.handle != 0 {
		wave(d.prefix+"Reset", d.handle)
		for i := range d.prepared {
			d.buffer("UnprepareHeader", &d.buffers[i])
		}
		wave(d.prefix+"Close", d.handle)
	}
	d.pin.Unpin()
}

func record(ctx context.Context, blocks chan<- []byte) error {
	var d device
	defer d.close()
	if err := d.open(true); err != nil {
		return err
	}
	ticker := time.NewTicker(2 * time.Millisecond)
	defer ticker.Stop()
	last := time.Now()
	for i := 0; ; i = (i + 1) % len(d.buffers) {
		b := &d.buffers[i]
		for b.header.Flags&1 == 0 {
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-ticker.C:
			}
			if time.Since(last) > time.Second {
				return errors.New("microphone stalled")
			}
		}
		last = time.Now()
		if b.header.Recorded != 320 {
			return errors.New("audio discontinuity")
		}
		data := append([]byte(nil), unsafe.Slice((*byte)(unsafe.Pointer(&b.samples[0])), 320)...)
		select {
		case blocks <- data:
		default:
			return errors.New("microphone overrun")
		}
		if err := d.buffer("AddBuffer", b); err != nil {
			return err
		}
	}
}

// Play in short blocks so a speech interruption can reset the output queue.
func play(ctx context.Context, pcm []byte, reference chan<- []byte) error {
	var d device
	defer d.close()
	if err := d.open(false); err != nil {
		return err
	}
	ticker := time.NewTicker(2 * time.Millisecond)
	defer ticker.Stop()
	pending := 0
	for len(pcm) > 0 || pending > 0 {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		for len(pcm) > 0 && pending < 3 {
			b := &d.buffers[pending]
			clear(b.samples[:])
			n := copy(unsafe.Slice((*byte)(unsafe.Pointer(&b.samples[0])), 320), pcm)
			pcm = pcm[n:]
			if err := d.buffer("Write", b); err != nil {
				return err
			}
			pending++
		}
		for i := 0; i < pending; i++ {
			b := &d.buffers[i]
			for b.header.Flags&1 == 0 {
				select {
				case <-ctx.Done():
					return ctx.Err()
				case <-ticker.C:
				}
			}
			if reference != nil {
				data := append([]byte(nil), unsafe.Slice((*byte)(unsafe.Pointer(&b.samples[0])), 320)...)
				select {
				case reference <- data:
				default:
				}
			}
		}
		pending = 0
	}
	return nil
}

package desktop

import (
	"fmt"
	"image"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Media Foundation COM interfaces use the Windows x64 ABI.
type object struct{ table *[48]uintptr }
type hresult uint32

func (hr hresult) Error() string { return fmt.Sprintf("Media Foundation HRESULT 0x%08x", uint32(hr)) }
func checkHR(v uintptr) error {
	if int32(v) < 0 {
		return hresult(v)
	}
	return nil
}

//go:uintptrescapes
func (o *object) call(slot int, args ...uintptr) error {
	v, _, _ := syscall.SyscallN(o.table[slot], append([]uintptr{uintptr(unsafe.Pointer(o))}, args...)...)
	return checkHR(v)
}

func (o *object) release() {
	if o != nil {
		o.call(2)
	}
}

var platform = windows.NewLazySystemDLL("mfplat.dll")

//go:uintptrescapes
func mf(name string, args ...uintptr) error {
	proc := platform.NewProc(name)
	if err := proc.Find(); err != nil {
		return err
	}
	v, _, _ := proc.Call(args...)
	return checkHR(v)
}

func guid(id string) *windows.GUID {
	g, err := windows.GUIDFromString("{" + id + "}")
	if err != nil {
		panic(err)
	}
	return &g
}

type encoder struct {
	transform  *object
	size       image.Point
	outputSize uint32
	index      int
	nv12Buf    []byte
}

func (e *encoder) close() { e.transform.release(); mf("MFShutdown") }
func newEncoder(size image.Point) (*encoder, error) {
	if err := mf("MFStartup", 0x20070, 0); err != nil {
		return nil, err
	}
	e := &encoder{size: size}
	ready := false
	defer func() {
		if !ready {
			e.close()
		}
	}()
	cls := guid("6ca50344-051a-4ded-9779-a43305165e35")
	iid := guid("bf94c121-5b05-4e6f-8000-ba598961414d")
	v, _, _ := windows.NewLazySystemDLL("ole32.dll").NewProc("CoCreateInstance").Call(uintptr(unsafe.Pointer(cls)), 0, 1, uintptr(unsafe.Pointer(iid)), uintptr(unsafe.Pointer(&e.transform)))
	if err := checkHR(v); err != nil {
		return nil, err
	}
	m := e.transform
	var attrs *object
	if m.call(8, uintptr(unsafe.Pointer(&attrs))) == nil && attrs != nil {
		attrs.call(21, uintptr(unsafe.Pointer(guid("9c27891a-ed7a-40e1-88e8-b22727a024ee"))), 1)
		attrs.release()
	}
	for _, out := range []bool{true, false} {
		var typ *object
		if err := mf("MFCreateMediaType", uintptr(unsafe.Pointer(&typ))); err != nil {
			return nil, err
		}
		defer typ.release()
		subtype := "3231564e-0000-0010-8000-00aa00389b71"
		method := 15
		if out {
			subtype = "34363248-0000-0010-8000-00aa00389b71"
			method = 16
		}
		for key, value := range map[string]string{
			"48eba18e-f8c9-4687-bf11-0a74c9f96a8f": "73646976-0000-0010-8000-00aa00389b71",
			"f7e34c9a-42e8-4714-b74b-cb29d72c35e5": subtype,
		} {
			if err := typ.call(24, uintptr(unsafe.Pointer(guid(key))), uintptr(unsafe.Pointer(guid(value)))); err != nil {
				return nil, err
			}
		}
		props := []struct {
			slot  int
			key   string
			value uintptr
		}{
			{22, "1652c33d-d6b2-4012-b834-72030849a37d", uintptr(size.X)<<32 | uintptr(size.Y)},
			{22, "c459a2e8-3d2c-4e44-b132-fee5156c7bb0", 10<<32 | 1},
			{22, "c6376a1e-8d0a-4027-be45-6d9a0ad39bb6", 1<<32 | 1},
			{21, "e2724bb8-e676-4806-b4b2-a8d6efb44ccd", 2},
			{21, "20332624-fb0d-4d9e-bd0d-cbf6786c102e", 3000000},
			{21, "ad76a80b-2d5c-4e0b-b375-64e520137036", 66},
		}
		if !out {
			props = props[:4]
		}
		for _, a := range props {
			if err := typ.call(a.slot, uintptr(unsafe.Pointer(guid(a.key))), a.value); err != nil {
				return nil, err
			}
		}
		if err := m.call(method, 0, uintptr(unsafe.Pointer(typ)), 0); err != nil {
			return nil, fmt.Errorf("set video type %d: %w", method, err)
		}
	}
	var info [3]uint32
	if err := m.call(7, 0, uintptr(unsafe.Pointer(&info))); err != nil {
		return nil, err
	}
	e.outputSize = max(1<<20, info[1])
	for _, msg := range []uintptr{0x10000000, 0x10000003} {
		if err := m.call(23, msg, 0); err != nil {
			return nil, err
		}
	}
	ready = true
	return e, nil
}

func sample(size uint32, data []byte) (*object, error) {
	var buffer, s *object
	if err := mf("MFCreateMemoryBuffer", uintptr(size), uintptr(unsafe.Pointer(&buffer))); err != nil {
		return nil, err
	}
	defer buffer.release()
	if data != nil {
		var dest *byte
		if err := buffer.call(3, uintptr(unsafe.Pointer(&dest)), 0, 0); err != nil {
			return nil, err
		}
		copy(unsafe.Slice(dest, size), data)
		if err := buffer.call(4); err != nil {
			return nil, err
		}
		if err := buffer.call(6, uintptr(len(data))); err != nil {
			return nil, err
		}
	}
	if err := mf("MFCreateSample", uintptr(unsafe.Pointer(&s))); err != nil {
		return nil, err
	}
	if err := s.call(42, uintptr(unsafe.Pointer(buffer))); err != nil {
		s.release()
		return nil, err
	}
	return s, nil
}

func nv12Into(img *image.RGBA, buf []byte) []byte {
	width, height := img.Rect.Dx(), img.Rect.Dy()
	n := width * height
	need := n * 3 / 2
	if cap(buf) < need {
		buf = make([]byte, need)
	} else {
		buf = buf[:need]
	}
	for y := 0; y < height; y++ {
		row := img.Pix[y*img.Stride:]
		yOff := y * width
		uvRow := (y & 1) == 0
		uvOff := n + (y>>1)*width
		for x := 0; x < width; x++ {
			p := row[x*4:]
			r, g, b := int(p[0]), int(p[1]), int(p[2])
			buf[yOff+x] = byte(16 + ((66*r + 129*g + 25*b + 128) >> 8))
			if uvRow && (x&1) == 0 {
				buf[uvOff+x] = byte(128 + ((-38*r - 74*g + 112*b + 128) >> 8))
				buf[uvOff+x+1] = byte(128 + ((112*r - 94*g - 18*b + 128) >> 8))
			}
		}
	}
	return buf
}

func (e *encoder) encode(img *image.RGBA) ([]byte, int, error) {
	if img.Rect.Size() != e.size {
		return nil, 0, fmt.Errorf("video geometry changed")
	}
	e.nv12Buf = nv12Into(img, e.nv12Buf)
	in, err := sample(uint32(len(e.nv12Buf)), e.nv12Buf)
	if err != nil {
		return nil, 0, err
	}
	defer in.release()
	if err = in.call(36, uintptr(e.index)*1000000); err != nil {
		return nil, 0, err
	}
	if err = in.call(38, 1000000); err != nil {
		return nil, 0, err
	}
	if err = e.transform.call(24, 0, uintptr(unsafe.Pointer(in)), 0); err != nil {
		return nil, 0, err
	}
	e.index++
	out, err := sample(e.outputSize, nil)
	if err != nil {
		return nil, 0, err
	}
	defer out.release()
	output := struct {
		stream uint32
		sample *object
		status uint32
		events *object
	}{sample: out}
	var status uint32
	err = e.transform.call(25, 0, 1, uintptr(unsafe.Pointer(&output)), uintptr(unsafe.Pointer(&status)))
	output.events.release()
	if err == hresult(0xc00d6d72) {
		return nil, 0, nil
	}
	if err != nil {
		return nil, 0, err
	}
	var stamp int64
	if err = out.call(35, uintptr(unsafe.Pointer(&stamp))); err != nil {
		return nil, 0, err
	}
	var buffer *object
	if err = out.call(41, uintptr(unsafe.Pointer(&buffer))); err != nil {
		return nil, 0, err
	}
	defer buffer.release()
	var src *byte
	var n uint32
	if err = buffer.call(3, uintptr(unsafe.Pointer(&src)), 0, uintptr(unsafe.Pointer(&n))); err != nil {
		return nil, 0, err
	}
	defer buffer.call(4)
	return append([]byte(nil), unsafe.Slice(src, n)...), int(stamp / 1000000), nil
}

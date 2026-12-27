package desktop

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"runtime"
	"syscall"
	"time"
	"unsafe"

	w "github.com/zzl/go-win32api/v2/win32"
)

// Pure-Go Windows WASAPI Loopback capture for system playback AEC reference.
// Captures whatever the default Windows render endpoint is playing (music, video,
// system audio), mixes to mono, resamples to 16 kHz PCM16LE, and emits 10 ms blocks.

var (
	clsidMMDeviceEnumerator = syscall.GUID{Data1: 0xbcde0395, Data2: 0xe52f, Data3: 0x467c, Data4: [8]byte{0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e}}
	iidIMMDeviceEnumerator  = syscall.GUID{Data1: 0xa95664d2, Data2: 0x9614, Data3: 0x4f35, Data4: [8]byte{0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6}}
	iidIAudioClient         = syscall.GUID{Data1: 0x1cb9ad4c, Data2: 0xdbfa, Data3: 0x4c32, Data4: [8]byte{0xb1, 0x78, 0xc2, 0xf5, 0x68, 0xa7, 0x03, 0xb2}}
	iidIAudioCaptureClient  = syscall.GUID{Data1: 0xc8adbd64, Data2: 0xe71e, Data3: 0x48a0, Data4: [8]byte{0xa4, 0xde, 0x18, 0x5c, 0x39, 0x5c, 0xd3, 0x17}}
	ksDataFormatIEEEFloat   = syscall.GUID{Data1: 0x00000003, Data2: 0x0000, Data3: 0x0010, Data4: [8]byte{0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}}
	ksDataFormatPCM         = syscall.GUID{Data1: 0x00000001, Data2: 0x0000, Data3: 0x0010, Data4: [8]byte{0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}}
)

type comObj struct {
	vtbl *[32]uintptr
}

func comRelease(obj *comObj) {
	if obj == nil {
		return
	}
	syscall.SyscallN(obj.vtbl[2], uintptr(unsafe.Pointer(obj))) // IUnknown::Release
}

type waveFormatEx struct {
	FormatTag      uint16
	Channels       uint16
	SamplesPerSec  uint32
	AvgBytesPerSec uint32
	BlockAlign     uint16
	BitsPerSample  uint16
	Size           uint16
}

type waveFormatExtensible struct {
	Format      waveFormatEx
	ValidBits   uint16
	ChannelMask uint32
	SubFormat   syscall.GUID
}

const (
	wasapiRender         = 0 // eRender
	wasapiConsole        = 0 // eConsole
	wasapiShareShared    = 0 // AUDCLNT_SHAREMODE_SHARED
	wasapiStreamLoopback = 0x00020000
	wasapiBufFlagSilent  = 0x2
	waveFormatTagPCM     = 1
	waveFormatTagFloat   = 3
	waveFormatTagExt     = 0xFFFE
	reftimesPerSec       = 10_000_000
)

// recordSystemLoopback captures system speaker output via WASAPI loopback and
// streams 16 kHz mono 10 ms PCM16LE blocks into reference until ctx is canceled.
func recordSystemLoopback(ctx context.Context, reference chan<- []byte) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if hr := w.CoInitializeEx(nil, w.COINIT_MULTITHREADED); hr < 0 && hr != -2147417850 { // RPC_E_CHANGED_MODE
		return errors.New("loopback COM init failed")
	}
	defer w.CoUninitialize()

	var enumerator *comObj
	if hr := w.CoCreateInstance(
		(*syscall.GUID)(unsafe.Pointer(&clsidMMDeviceEnumerator)),
		nil,
		w.CLSCTX_ALL,
		(*syscall.GUID)(unsafe.Pointer(&iidIMMDeviceEnumerator)),
		unsafe.Pointer(&enumerator),
	); hr < 0 || enumerator == nil {
		return errors.New("WASAPI device enumerator unavailable")
	}
	defer comRelease(enumerator)

	// IMMDeviceEnumerator::GetDefaultAudioEndpoint (vtable index 4)
	var dev *comObj
	hr, _, _ := syscall.SyscallN(enumerator.vtbl[4], uintptr(unsafe.Pointer(enumerator)), wasapiRender, wasapiConsole, uintptr(unsafe.Pointer(&dev)))
	if int32(hr) < 0 || dev == nil {
		return errors.New("no default playback device for loopback AEC")
	}
	defer comRelease(dev)

	// IMMDevice::Activate (vtable index 3)
	var client *comObj
	hr, _, _ = syscall.SyscallN(dev.vtbl[3], uintptr(unsafe.Pointer(dev)), uintptr(unsafe.Pointer(&iidIAudioClient)), uintptr(w.CLSCTX_ALL), 0, uintptr(unsafe.Pointer(&client)))
	if int32(hr) < 0 || client == nil {
		return errors.New("IAudioClient activation failed")
	}
	defer comRelease(client)

	// IAudioClient::GetMixFormat (vtable index 8)
	var fmtPtr unsafe.Pointer
	hr, _, _ = syscall.SyscallN(client.vtbl[8], uintptr(unsafe.Pointer(client)), uintptr(unsafe.Pointer(&fmtPtr)))
	if int32(hr) < 0 || fmtPtr == nil {
		return errors.New("IAudioClient::GetMixFormat failed")
	}
	defer w.CoTaskMemFree(fmtPtr)

	wf := (*waveFormatEx)(fmtPtr)
	channels := int(wf.Channels)
	sampleRate := int(wf.SamplesPerSec)
	bits := int(wf.BitsPerSample)
	isFloat := wf.FormatTag == waveFormatTagFloat
	if wf.FormatTag == waveFormatTagExt && wf.Size >= 22 {
		ext := (*waveFormatExtensible)(fmtPtr)
		isFloat = ext.SubFormat == ksDataFormatIEEEFloat
		if !isFloat && ext.SubFormat != ksDataFormatPCM {
			return errors.New("unsupported WASAPI mix format")
		}
	} else if !isFloat && wf.FormatTag != waveFormatTagPCM {
		return errors.New("unsupported WASAPI format tag")
	}
	if channels < 1 || sampleRate < 8000 || (bits != 16 && bits != 32) {
		return errors.New("unsupported WASAPI audio parameters")
	}

	// IAudioClient::Initialize (vtable index 3): 100 ms shared loopback buffer
	bufDuration := uintptr(reftimesPerSec / 10)
	hr, _, _ = syscall.SyscallN(
		client.vtbl[3],
		uintptr(unsafe.Pointer(client)),
		wasapiShareShared,
		wasapiStreamLoopback,
		bufDuration,
		0,
		uintptr(fmtPtr),
		0,
	)
	if int32(hr) < 0 {
		return errors.New("IAudioClient::Initialize loopback failed")
	}

	// IAudioClient::GetService (vtable index 14) -> IAudioCaptureClient
	var capClient *comObj
	hr, _, _ = syscall.SyscallN(
		client.vtbl[14],
		uintptr(unsafe.Pointer(client)),
		uintptr(unsafe.Pointer(&iidIAudioCaptureClient)),
		uintptr(unsafe.Pointer(&capClient)),
	)
	if int32(hr) < 0 || capClient == nil {
		return errors.New("IAudioCaptureClient unavailable")
	}
	defer comRelease(capClient)

	// IAudioClient::Start (vtable index 10)
	hr, _, _ = syscall.SyscallN(client.vtbl[10], uintptr(unsafe.Pointer(client)))
	if int32(hr) < 0 {
		return errors.New("IAudioClient::Start loopback failed")
	}
	defer syscall.SyscallN(client.vtbl[11], uintptr(unsafe.Pointer(client))) // Stop

	step := float64(sampleRate) / 16000.0
	var phase float64
	var prevMono float64
	var out16k [audioHop]int16
	outPos := 0

	emit16k := func(sample float64) {
		if sample > 1 {
			sample = 1
		} else if sample < -1 {
			sample = -1
		}
		out16k[outPos] = int16(math.Round(sample * 32767.0))
		outPos++
		if outPos == audioHop {
			blk := make([]byte, audioHop*2)
			for i, s := range out16k {
				binary.LittleEndian.PutUint16(blk[2*i:], uint16(s))
			}
			select {
			case reference <- blk:
			default:
			}
			outPos = 0
		}
	}

	tick := time.NewTicker(5 * time.Millisecond)
	defer tick.Stop()
	capVtbl := capClient.vtbl
	capPtr := uintptr(unsafe.Pointer(capClient))

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-tick.C:
		}
		for {
			// IAudioCaptureClient::GetNextPacketSize (vtable index 5)
			var packetFrames uint32
			hr, _, _ = syscall.SyscallN(capVtbl[5], capPtr, uintptr(unsafe.Pointer(&packetFrames)))
			if int32(hr) < 0 || packetFrames == 0 {
				break
			}
			// IAudioCaptureClient::GetBuffer (vtable index 3)
			var dataPtr unsafe.Pointer
			var numFrames uint32
			var flags uint32
			hr, _, _ = syscall.SyscallN(
				capVtbl[3], capPtr,
				uintptr(unsafe.Pointer(&dataPtr)),
				uintptr(unsafe.Pointer(&numFrames)),
				uintptr(unsafe.Pointer(&flags)),
				0, 0,
			)
			if int32(hr) < 0 {
				break
			}
			n := int(numFrames)
			if n > 0 {
				silent := (flags&wasapiBufFlagSilent) != 0 || dataPtr == nil
				frameBytes := channels * (bits / 8)
				var raw []byte
				if !silent {
					raw = unsafe.Slice((*byte)(dataPtr), n*frameBytes)
				}
				mono := make([]float64, n)
				if !silent {
					invCh := 1.0 / float64(channels)
					for f := range n {
						var sum float64
						base := f * frameBytes
						for ch := range channels {
							off := base + ch*(bits/8)
							if isFloat && bits == 32 {
								sum += float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[off:])))
							} else if bits == 16 {
								sum += float64(int16(binary.LittleEndian.Uint16(raw[off:]))) / 32768.0
							} else if bits == 32 {
								sum += float64(int32(binary.LittleEndian.Uint32(raw[off:]))) / 2147483648.0
							}
						}
						mono[f] = sum * invCh
					}
				}
				for phase < float64(n) {
					idx := int(phase)
					frac := phase - float64(idx)
					var s0, s1 float64
					if idx == 0 {
						s0 = prevMono
						s1 = mono[0]
					} else {
						s0 = mono[idx-1]
						s1 = mono[idx]
					}
					emit16k(s0 + (s1-s0)*frac)
					phase += step
				}
				phase -= float64(n)
				prevMono = mono[n-1]
			}
			// IAudioCaptureClient::ReleaseBuffer (vtable index 4)
			syscall.SyscallN(capVtbl[4], capPtr, uintptr(numFrames))
		}
	}
}

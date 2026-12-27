package desktop

import (
	_ "embed"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

//go:embed models/gtcrn_simple.onnx
var embeddedGTCRNModel []byte

//go:embed models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx
var embeddedCAMPPlusModel []byte

const (
	ortAPIVersion            = 17
	ortLoggingLevelWarning   = 2
	ortEnableAll             = 99
	ortArenaAllocator        = 0
	ortMemTypeDefault        = 0
	ortTensorElemTypeFloat32 = 1

	// Exact OrtApi v1.17.1 vtable indices verified against onnxruntime_c_api.h.
	ortIdxGetErrorMessage                  = 2
	ortIdxCreateEnv                        = 3
	ortIdxCreateSessionFromArray           = 8
	ortIdxRun                              = 9
	ortIdxCreateSessionOptions             = 10
	ortIdxSetSessionGraphOptimizationLevel = 23
	ortIdxSetIntraOpNumThreads             = 24
	ortIdxSetInterOpNumThreads             = 25
	ortIdxCreateTensorWithDataAsOrtValue   = 49
	ortIdxGetTensorMutableData             = 51
	ortIdxCreateCpuMemoryInfo              = 69
	ortIdxReleaseEnv                       = 92
	ortIdxReleaseStatus                    = 93
	ortIdxReleaseMemoryInfo                = 94
	ortIdxReleaseSession                   = 95
	ortIdxReleaseValue                     = 96
	ortIdxReleaseSessionOptions            = 100
	ortVtableSize                          = 128
)

type ortAPIBase struct {
	getAPI           uintptr
	getVersionString uintptr
}

type ortRuntime struct {
	mu      sync.Mutex
	inited  bool
	initErr error
	dll     *windows.LazyDLL
	api     *[ortVtableSize]uintptr
	env     uintptr
	memInfo uintptr
}

var globalORT ortRuntime

func (r *ortRuntime) ensure() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.inited {
		return r.initErr
	}
	r.inited = true
	r.dll = windows.NewLazySystemDLL("onnxruntime.dll")
	proc := r.dll.NewProc("OrtGetApiBase")
	if err := proc.Find(); err != nil {
		r.initErr = fmt.Errorf("onnxruntime.dll unavailable: %w", err)
		return r.initErr
	}
	basePtr, _, _ := proc.Call()
	if basePtr == 0 {
		r.initErr = errors.New("OrtGetApiBase returned nil")
		return r.initErr
	}
	base := (*ortAPIBase)(ptrFromUintptr(basePtr))
	apiPtr, _, _ := syscall.SyscallN(base.getAPI, ortAPIVersion)
	if apiPtr == 0 {
		r.initErr = errors.New("onnxruntime API v17 unsupported")
		return r.initErr
	}
	r.api = (*[ortVtableSize]uintptr)(ptrFromUintptr(apiPtr))

	logID := append([]byte("SkyDrift"), 0)
	var env uintptr
	status, _, _ := syscall.SyscallN(r.api[ortIdxCreateEnv], ortLoggingLevelWarning, uintptr(unsafe.Pointer(&logID[0])), uintptr(unsafe.Pointer(&env)))
	runtime.KeepAlive(logID)
	if err := r.checkStatus(status); err != nil {
		r.initErr = err
		return err
	}
	var mem uintptr
	status, _, _ = syscall.SyscallN(r.api[ortIdxCreateCpuMemoryInfo], ortArenaAllocator, ortMemTypeDefault, uintptr(unsafe.Pointer(&mem)))
	if err := r.checkStatus(status); err != nil {
		syscall.SyscallN(r.api[ortIdxReleaseEnv], env)
		r.initErr = err
		return err
	}
	r.env = env
	r.memInfo = mem
	return nil
}

func (r *ortRuntime) checkStatus(status uintptr) error {
	if status == 0 {
		return nil
	}
	defer syscall.SyscallN(r.api[ortIdxReleaseStatus], status)
	msgPtr, _, _ := syscall.SyscallN(r.api[ortIdxGetErrorMessage], status)
	if msgPtr == 0 {
		return errors.New("onnxruntime error")
	}
	return errors.New("onnxruntime: " + cString(msgPtr))
}

// ptrFromUintptr converts an unmanaged C/COM pointer returned by a Win32 DLL
// call into an unsafe.Pointer. The address points outside the Go heap.
func ptrFromUintptr(p uintptr) unsafe.Pointer {
	return *(*unsafe.Pointer)(unsafe.Pointer(&p))
}

func cString(ptr uintptr) string {
	if ptr == 0 {
		return ""
	}
	base := ptrFromUintptr(ptr)
	var out []byte
	for i := uintptr(0); i < 512; i++ {
		b := *(*byte)(unsafe.Add(base, i))
		if b == 0 {
			break
		}
		out = append(out, b)
	}
	return string(out)
}

type ortSession struct {
	mu      sync.Mutex
	session uintptr
}

func newORTSessionFromBytes(modelData []byte, threads int) (*ortSession, error) {
	if len(modelData) == 0 {
		return nil, errors.New("empty embedded ONNX model")
	}
	if err := globalORT.ensure(); err != nil {
		return nil, err
	}
	api := globalORT.api
	var opts uintptr
	status, _, _ := syscall.SyscallN(api[ortIdxCreateSessionOptions], uintptr(unsafe.Pointer(&opts)))
	if err := globalORT.checkStatus(status); err != nil {
		return nil, err
	}
	defer syscall.SyscallN(api[ortIdxReleaseSessionOptions], opts)

	if threads < 1 {
		threads = 1
	}
	status, _, _ = syscall.SyscallN(api[ortIdxSetIntraOpNumThreads], opts, uintptr(threads))
	if err := globalORT.checkStatus(status); err != nil {
		return nil, err
	}
	status, _, _ = syscall.SyscallN(api[ortIdxSetInterOpNumThreads], opts, 1)
	if err := globalORT.checkStatus(status); err != nil {
		return nil, err
	}
	status, _, _ = syscall.SyscallN(api[ortIdxSetSessionGraphOptimizationLevel], opts, ortEnableAll)
	if err := globalORT.checkStatus(status); err != nil {
		return nil, err
	}

	var pinner runtime.Pinner
	pinner.Pin(&modelData[0])
	defer pinner.Unpin()

	var sess uintptr
	status, _, _ = syscall.SyscallN(
		api[ortIdxCreateSessionFromArray],
		globalORT.env,
		uintptr(unsafe.Pointer(&modelData[0])),
		uintptr(len(modelData)),
		opts,
		uintptr(unsafe.Pointer(&sess)),
	)
	if err := globalORT.checkStatus(status); err != nil {
		return nil, err
	}
	return &ortSession{session: sess}, nil
}

func (s *ortSession) close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.session != 0 {
		syscall.SyscallN(globalORT.api[ortIdxReleaseSession], s.session)
		s.session = 0
	}
}

func (s *ortSession) runFloat32(inNames []string, inData [][]float32, inShapes [][]int64, outNames []string, outCounts []int) ([][]float32, error) {
	if s == nil {
		return nil, errors.New("nil ONNX session")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.session == 0 {
		return nil, errors.New("closed ONNX session")
	}
	api := globalORT.api
	numInputs := len(inNames)
	numOutputs := len(outNames)
	if numInputs != len(inData) || numInputs != len(inShapes) || numOutputs != len(outCounts) {
		return nil, errors.New("mismatched ONNX tensor counts")
	}

	var pinner runtime.Pinner
	defer pinner.Unpin()

	inNameBufs := make([][]byte, numInputs)
	inNamePtrs := make([]uintptr, numInputs)
	inVals := make([]uintptr, numInputs)
	defer func() {
		for _, v := range inVals {
			if v != 0 {
				syscall.SyscallN(api[ortIdxReleaseValue], v)
			}
		}
	}()

	for i := range numInputs {
		inNameBufs[i] = append([]byte(inNames[i]), 0)
		pinner.Pin(&inNameBufs[i][0])
		inNamePtrs[i] = uintptr(unsafe.Pointer(&inNameBufs[i][0]))

		if len(inData[i]) == 0 || len(inShapes[i]) == 0 {
			return nil, fmt.Errorf("empty tensor %s", inNames[i])
		}
		pinner.Pin(&inData[i][0])
		pinner.Pin(&inShapes[i][0])
		var val uintptr
		status, _, _ := syscall.SyscallN(
			api[ortIdxCreateTensorWithDataAsOrtValue],
			globalORT.memInfo,
			uintptr(unsafe.Pointer(&inData[i][0])),
			uintptr(len(inData[i])*4),
			uintptr(unsafe.Pointer(&inShapes[i][0])),
			uintptr(len(inShapes[i])),
			ortTensorElemTypeFloat32,
			uintptr(unsafe.Pointer(&val)),
		)
		if err := globalORT.checkStatus(status); err != nil {
			return nil, err
		}
		inVals[i] = val
	}

	outNameBufs := make([][]byte, numOutputs)
	outNamePtrs := make([]uintptr, numOutputs)
	outVals := make([]uintptr, numOutputs)
	defer func() {
		for _, v := range outVals {
			if v != 0 {
				syscall.SyscallN(api[ortIdxReleaseValue], v)
			}
		}
	}()

	for i := range numOutputs {
		outNameBufs[i] = append([]byte(outNames[i]), 0)
		pinner.Pin(&outNameBufs[i][0])
		outNamePtrs[i] = uintptr(unsafe.Pointer(&outNameBufs[i][0]))
	}

	pinner.Pin(&inNamePtrs[0])
	pinner.Pin(&inVals[0])
	pinner.Pin(&outNamePtrs[0])
	pinner.Pin(&outVals[0])

	status, _, _ := syscall.SyscallN(
		api[ortIdxRun],
		s.session,
		0,
		uintptr(unsafe.Pointer(&inNamePtrs[0])),
		uintptr(unsafe.Pointer(&inVals[0])),
		uintptr(numInputs),
		uintptr(unsafe.Pointer(&outNamePtrs[0])),
		uintptr(numOutputs),
		uintptr(unsafe.Pointer(&outVals[0])),
	)
	if err := globalORT.checkStatus(status); err != nil {
		return nil, err
	}

	results := make([][]float32, numOutputs)
	for i := range numOutputs {
		var dataPtr unsafe.Pointer
		status, _, _ = syscall.SyscallN(api[ortIdxGetTensorMutableData], outVals[i], uintptr(unsafe.Pointer(&dataPtr)))
		if err := globalORT.checkStatus(status); err != nil {
			return nil, err
		}
		if dataPtr == nil {
			return nil, fmt.Errorf("nil output buffer for %s", outNames[i])
		}
		src := unsafe.Slice((*float32)(dataPtr), outCounts[i])
		dst := make([]float32, outCounts[i])
		copy(dst, src)
		results[i] = dst
	}
	return results, nil
}

package clock

import (
	"syscall"
	"time"
	"unsafe"
)

var kernel = syscall.NewLazyDLL("kernel32.dll")
var counter = kernel.NewProc("QueryPerformanceCounter")
var frequency = read(kernel.NewProc("QueryPerformanceFrequency"))
var startTicks = read(counter)

func read(proc *syscall.LazyProc) int64 {
	var v int64
	if ok, _, err := proc.Call(uintptr(unsafe.Pointer(&v))); ok == 0 {
		panic(err)
	}
	return v
}

func Now() time.Duration {
	n := read(counter) - startTicks
	return time.Duration(n/frequency)*time.Second + time.Duration(n%frequency*1e9/frequency)
}

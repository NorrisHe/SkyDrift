package desktop

import (
	"runtime"
	"testing"

	ole "github.com/go-ole/go-ole"
)

func TestSpeechAndUIAutomation(t *testing.T) {
	if testing.Short() {
		t.Skip("requires Windows desktop services")
	}
	pcm, err := synth("Hello")
	if err != nil || len(pcm) < 320 || len(pcm)%2 != 0 {
		t.Fatalf("speech: %d bytes, %v", len(pcm), err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err = ole.CoInitializeEx(0, ole.COINIT_MULTITHREADED); err != nil {
		t.Fatal(err)
	}
	defer ole.CoUninitialize()
	u, err := automation()
	if err != nil {
		t.Fatal(err)
	}
	u.close()
}

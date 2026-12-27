package desktop

import (
	"bytes"
	"context"
	"crypto/rand"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"log"
	"net"
	"net/http"
	"os/exec"
	"sync"
	"sync/atomic"
)

//go:embed ui.html
var uiHTML []byte

type uiHub struct {
	mu       sync.Mutex
	clients  map[chan []byte]struct{}
	history  [][]byte
	video    *videoSource
	activeID string
}

func newUIHub() *uiHub {
	return &uiHub{clients: map[chan []byte]struct{}{}}
}

func (h *uiHub) publish(msg map[string]any, persist bool) {
	data, err := json.Marshal(msg)
	if err != nil {
		return
	}
	h.mu.Lock()
	if persist {
		h.history = append(h.history, data)
		if len(h.history) > 200 {
			h.history = h.history[len(h.history)-200:]
		}
		if kind, _ := msg["type"].(string); kind == "response.created" {
			if r, ok := msg["response"].(*response); ok && r != nil {
				h.activeID = r.ID
			}
		} else if kind == "response.done" {
			h.activeID = ""
		}
	}
	for ch := range h.clients {
		select {
		case ch <- data:
		default:
		}
	}
	h.mu.Unlock()
}

func (h *uiHub) subscribe() (chan []byte, [][]byte) {
	ch := make(chan []byte, 64)
	h.mu.Lock()
	h.clients[ch] = struct{}{}
	hist := append([][]byte(nil), h.history...)
	h.mu.Unlock()
	return ch, hist
}

func (h *uiHub) unsubscribe(ch chan []byte) {
	h.mu.Lock()
	delete(h.clients, ch)
	h.mu.Unlock()
	close(ch)
}

func (h *uiHub) latestFrame() *image.RGBA {
	h.mu.Lock()
	v := h.video
	h.mu.Unlock()
	if v != nil {
		v.mu.Lock()
		img := v.latestImg
		v.mu.Unlock()
		if img != nil {
			return img
		}
	}
	img, err := grab(bounds(), false)
	if err != nil {
		return nil
	}
	return img
}

// ServeUI runs SkyDrift in realtime mode backed by a loopback-only web console.
func (o Options) ServeUI(ctx context.Context, addr string, mic, speak bool) error {
	host, _, err := net.SplitHostPort(addr)
	if err != nil || !net.ParseIP(host).IsLoopback() {
		return errors.New("UI must bind to a loopback address (e.g. 127.0.0.1:18936)")
	}
	hub := newUIHub()
	var muted atomic.Bool
	o.micMuted = &muted
	o.onMic = func(rms float64, voiced bool) {
		hub.publish(map[string]any{"type": "telemetry.mic", "rms": rms, "voiced": voiced}, false)
	}
	o.onEvent = func(m map[string]any) {
		hub.publish(m, true)
	}
	o.onVideo = func(v *videoSource) {
		hub.mu.Lock()
		hub.video = v
		hub.mu.Unlock()
	}

	pr, pw := io.Pipe()
	var writeMu sync.Mutex
	sendJSONL := func(v map[string]any) error {
		data, err := json.Marshal(v)
		if err != nil {
			return err
		}
		writeMu.Lock()
		defer writeMu.Unlock()
		_, err = pw.Write(append(data, '\n'))
		return err
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Write(uiHTML)
	})
	mux.HandleFunc("/events", func(w http.ResponseWriter, r *http.Request) {
		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "streaming unsupported", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		ch, hist := hub.subscribe()
		defer hub.unsubscribe(ch)
		for _, item := range hist {
			fmt.Fprintf(w, "data: %s\n\n", item)
		}
		fmt.Fprintf(w, "data: {\"type\":\"telemetry.mic_state\",\"muted\":%v}\n\n", muted.Load())
		flusher.Flush()
		for {
			select {
			case <-r.Context().Done():
				return
			case <-ctx.Done():
				return
			case msg := <-ch:
				fmt.Fprintf(w, "data: %s\n\n", msg)
				flusher.Flush()
			}
		}
	})
	mux.HandleFunc("/frame.jpg", func(w http.ResponseWriter, r *http.Request) {
		img := hub.latestFrame()
		if img == nil {
			http.Error(w, "no frame", http.StatusServiceUnavailable)
			return
		}
		var buf bytes.Buffer
		if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 72}); err != nil {
			http.Error(w, "encode failed", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "image/jpeg")
		w.Header().Set("Cache-Control", "no-store")
		w.Write(buf.Bytes())
	})
	mux.HandleFunc("/api/command", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var body struct {
			Text string `json:"text"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 16384)).Decode(&body); err != nil || body.Text == "" {
			http.Error(w, "invalid command", http.StatusBadRequest)
			return
		}
		if err := sendJSONL(map[string]any{
			"type":     "response.create",
			"event_id": rand.Text(),
			"response": map[string]any{"input": body.Text, "reply": "immediate"},
		}); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("/api/stop", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		hub.mu.Lock()
		id := hub.activeID
		hub.mu.Unlock()
		if id != "" {
			_ = sendJSONL(map[string]any{
				"type":        "response.pause",
				"event_id":    rand.Text(),
				"response_id": id,
			})
		}
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("/api/mic", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var body struct {
			Muted bool `json:"muted"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1024)).Decode(&body); err != nil {
			http.Error(w, "invalid body", http.StatusBadRequest)
			return
		}
		muted.Store(body.Muted)
		hub.publish(map[string]any{"type": "telemetry.mic_state", "muted": body.Muted}, false)
		w.WriteHeader(http.StatusNoContent)
	})

	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	srv := &http.Server{Handler: mux}
	go func() {
		<-ctx.Done()
		_ = srv.Close()
		_ = pw.Close()
	}()
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Print("UI server:", err)
		}
	}()
	url := "http://" + ln.Addr().String()
	log.Println("SkyDrift UI:", url)
	_ = exec.Command("rundll32", "url.dll,FileProtocolHandler", url).Start()
	return o.Realtime(ctx, mic, false, speak, pr, nil)
}

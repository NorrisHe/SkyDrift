package inference

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/gorilla/websocket"
)

// Realtime accepts one utterance per session. PCM contains signed little-endian
// 16 kHz mono frames. A nil frame marks the end. Partial text can be revised.
type Realtime struct {
	URL string
	PCM <-chan []byte
}

func (r Realtime) Transcribe(ctx context.Context, preview func(string) error) (string, error) {
	w, _, err := websocket.DefaultDialer.DialContext(ctx, r.URL, nil)
	if err != nil {
		return "", err
	}
	defer w.Close()
	stop := context.AfterFunc(ctx, func() { w.Close() })
	defer stop()
	w.SetReadLimit(1 << 20)
	w.SetReadDeadline(time.Now().Add(60 * time.Second))
	if err = w.WriteJSON(map[string]any{"type": "session.update", "session": map[string]any{"decode_interval_ms": 500}}); err != nil {
		return "", err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	sent := make(chan error, 1)
	go func() {
		err := sendPCM(ctx, w, r.PCM)
		sent <- err
		if err != nil {
			w.Close()
		}
	}()
	for {
		var e struct {
			Type, Text string
			Error      struct{ Message string }
		}
		if err = w.ReadJSON(&e); err != nil {
			return "", err
		}
		switch e.Type {
		case "transcription.segment":
			if err := preview(e.Text); err != nil {
				return "", err
			}
		case "error":
			return "", fmt.Errorf("ASR: %s", e.Error.Message)
		case "transcription.completed":
			if e.Text == "" {
				return "", errors.New("empty transcript")
			}
			select {
			case err := <-sent:
				return e.Text, err
			case <-ctx.Done():
				return "", ctx.Err()
			}
		}
	}
}

func sendPCM(ctx context.Context, w *websocket.Conn, frames <-chan []byte) error {
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case b, ok := <-frames:
			if !ok {
				return errors.New("audio disconnected")
			}
			w.SetWriteDeadline(time.Now().Add(5 * time.Second))
			if b == nil {
				for _, kind := range []string{"input_audio_buffer.commit", "transcription.done"} {
					if err := w.WriteJSON(map[string]string{"type": kind}); err != nil {
						return err
					}
				}
				return nil
			}
			if err := w.WriteJSON(map[string]any{"type": "input_audio_buffer.append", "audio": b}); err != nil {
				return err
			}
		}
	}
}

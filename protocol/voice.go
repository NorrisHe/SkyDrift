package protocol

const (
	Preview    Kind = "preview"
	Transcript Kind = "transcript"
	Step       Kind = "step"
	Receipt    Kind = "receipt"
)

type Operation struct {
	Tool string `json:"tool"`
	Name string `json:"name,omitempty"`
	Text string `json:"text,omitempty"`
}
type Notes map[string][]string
type Observation struct {
	Goal    string      `json:"goal"`
	Notes   Notes       `json:"notes"`
	History []Operation `json:"completed_actions"`
}

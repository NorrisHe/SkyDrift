// Package protocol contains only versioned wire types. One connection carries one task.
package protocol

type Kind string

const (
	Hello   Kind = "hello.v1"
	Observe Kind = "observe"
	Delta   Kind = "delta"
	Action  Kind = "action"
	Result  Kind = "result"
	Done    Kind = "done"
	Flush   Kind = "flush"
	Freeze  Kind = "freeze"
	Ack     Kind = "flushed"
	Fault   Kind = "error"
)

// PTS is measured in microseconds from the client's monotonic origin.
// Seq identifies an observation and its single action in v1.
type Event struct {
	Kind                Kind
	Epoch, Seq, Version uint64
	PTS                 int64
	Text                string
}

func SameObservation(a, b Event) bool {
	return a.Epoch == b.Epoch && a.Seq == b.Seq && a.Version == b.Version && a.PTS == b.PTS
}

type Link interface {
	Send(Event) error
	Receive() (Event, error)
	Close() error
}

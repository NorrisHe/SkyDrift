// Package protocol contains only versioned signaling wire types.
package protocol

type Kind string

const Hello Kind = "hello.v1"

type Event struct {
	Kind  Kind
	Epoch uint64
	Text  string
}

type Link interface {
	Send(Event) error
	Receive() (Event, error)
	Close() error
}

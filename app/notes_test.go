package app

import (
	"os"
	"path/filepath"
	"testing"

	p "skydrift/protocol"
)

func TestNotesValidation(t *testing.T) {
	n, err := NewNotes(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	for _, op := range []p.Operation{{Tool: "create", Name: "../escape"}, {Tool: "delete", Name: "abc"}, {Tool: "append", Name: "absent", Text: "oops"}} {
		if n.Apply(t.Context(), op) == nil {
			t.Fatal(op)
		}
	}
	if err = n.Apply(t.Context(), p.Operation{Tool: "create", Name: "购物"}); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(filepath.Join(n.Root, "购物.txt"), []byte("changed"), 0600); err != nil {
		t.Fatal(err)
	}
	if n.Apply(t.Context(), p.Operation{Tool: "append", Name: "购物", Text: "stale"}) == nil {
		t.Fatal("stale action")
	}
}

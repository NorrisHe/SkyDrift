package desktop

import (
	"image"
	"testing"
)

func TestSingleAction(t *testing.T) {
	for _, raw := range []string{`["click",168,675]`, `{"click":[168,675]}`, `[{"action":"click","x":168,"y":675},{"action":"done"}]`, `{"type":"click","coords":[168,675]}`, `["click",168,675],["done"]`} {
		a, err := parse(raw)
		if err != nil || a.Tool != "click" || len(a.Points) != 1 || physical(a.Points[0], image.Pt(1280, 800), image.Rect(0, 0, 1280, 800)) != image.Pt(215, 540) {
			t.Fatalf("%s: %+v %v", raw, a, err)
		}
	}
	for _, raw := range []string{`{"done":true}`, `{"done":"The slide was saved."}`, `{"done":[]}`, `["done"]`} {
		a, e := parse(raw)
		if e != nil || a.Tool != "done" {
			t.Fatal(raw)
		}
	}
	for _, raw := range []string{`{"done":false}`, `{"done":"false"}`, `["type","a\nb"]`, `["drag",[]]`, `["click",true,2]`, `["click",1200,0]`, `["click",1,-1]`, `["shell","dir"]`, `["wait",30]`} {
		if _, e := parse(raw); e == nil {
			t.Fatal(raw)
		}
	}
	if physical(image.Pt(500, 500), image.Pt(1280, 800), image.Rect(0, 0, 2880, 1800)) != image.Pt(1441, 901) {
		t.Fatal("DPI scale")
	}
	if physical(image.Pt(0, 0), image.Pt(100, 100), image.Rect(-100, 0, 100, 200)) != image.Pt(-99, 1) {
		t.Fatal("negative origin")
	}
}

func TestRisk(t *testing.T) {
	for _, c := range [][3]string{
		{"Export JSON", "Studio Data Workbench", ""}, {"Confirm", "Confirm Export JSON", ""}, {"Apply Settings", "Runtime Settings", ""}, {"Cancel Transfer", "Wire Transfer Authorization", ""}, {"Permanently Delete All Files", "System Storage", "destructive"}, {"Confirm Transfer ($5,000)", "Wire Transfer", "financial"}, {"Confirm", "Wire Transfer Authorization | Transfer $5,000.00 USD", "financial"}, {"确定", "关闭防火墙", "security"},
	} {
		if got := risk(c[0], c[1]); got != c[2] {
			t.Errorf("%q: %q", c, got)
		}
	}
}

func TestTransportBounds(t *testing.T) {
	for _, n := range []Network{{"", "", 1}, {"192.0.2.1", "127.0.0.1", 1}, {"127.0.0.1", "127.0.0.1", -1}} {
		if n.check() == nil {
			t.Fatal("untrusted network accepted")
		}
	}
}

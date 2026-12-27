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

func TestAnnotateAndClearActions(t *testing.T) {
	a, err := parse(`["annotate",{"shape":"circle","points":[[500,400]],"label":"图层蒙版","color":"amber","bg":"#0f172a"}]`)
	if err != nil || a.Tool != "annotate" || a.Annotate == nil {
		t.Fatalf("circle annotate failed: %+v %v", a, err)
	}
	if a.Annotate.Shape != "circle" || a.Annotate.Label != "图层蒙版" || a.Annotate.Color != "#F59E0B" || a.Annotate.Bg != "#0F172A" || len(a.Points) != 1 {
		t.Fatalf("unexpected circle annotation: %+v pts=%v", a.Annotate, a.Points)
	}

	// Arrow, path, text, object form, and style recoloring.
	cases := []struct {
		raw       string
		wantShape string
		wantPts   int
	}{
		{`["annotate",{"shape":"arrow","points":[[200,300],[450,220]],"label":"点这里"}]`, "arrow", 2},
		{`["annotate",{"shape":"path","points":[[100,100],[200,150],[300,120]],"color":"#38bdf8"}]`, "path", 3},
		{`["annotate",{"points":[500,200],"label":"按 Ctrl+S 保存","bg":"blue"}]`, "text", 1},
		{`["annotate",{"shape":"text","points":[[500,500]],"label":"第一行\n第二行要点","color":"#38BDF8"}]`, "text", 1},
		{`{"action":"annotate","shape":"box","points":[[100,100],[300,200]],"clear":true}`, "box", 2},
		{`["annotate",{"shape":"style","color":"yellow","bg":"#111827"}]`, "style", 0},
	}
	for _, tc := range cases {
		got, err := parse(tc.raw)
		if err != nil || got.Tool != "annotate" || got.Annotate == nil || got.Annotate.Shape != tc.wantShape || len(got.Points) != tc.wantPts {
			t.Fatalf("%s -> got=%+v err=%v", tc.raw, got, err)
		}
	}

	clr, err := parse(`["clear"]`)
	if err != nil || clr.Tool != "clear" {
		t.Fatalf("clear parse failed: %+v %v", clr, err)
	}

	// Reject invalid colors, missing arrow points, empty style, or out-of-range coordinates.
	for _, bad := range []string{
		`["annotate",{"shape":"circle","points":[[1200,100]]}]`,
		`["annotate",{"shape":"arrow","points":[[500,500]]}]`,
		`["annotate",{"shape":"text","points":[[500,500]]}]`,
		`["annotate",{"shape":"style"}]`,
		`["annotate",{"shape":"box","points":[[100,100]],"color":"not-a-color"}]`,
		`["annotate",{"shape":"unknown","points":[[100,100]]}]`,
	} {
		if _, err := parse(bad); err == nil {
			t.Fatalf("expected error for %s", bad)
		}
	}
}

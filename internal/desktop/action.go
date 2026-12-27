package desktop

import (
	"encoding/json"
	"errors"
	"image"
	"math"
	"regexp"
	"strings"
	"unicode/utf8"
)

type Annotation struct {
	Shape string
	Label string
	Color string
	Bg    string
	Clear bool
}

type Action struct {
	Tool     string
	Text     string
	Number   float64
	Points   []image.Point
	Strokes  [][]image.Point
	Annotate *Annotation
}

var invalid = errors.New("invalid desktop action")
var fields = map[string][]string{"click": {"x", "y"}, "double": {"x", "y"}, "right": {"x", "y"}, "drag": {"path"}, "draw": {"strokes"}, "launch": {"app"}, "key": {"key"}, "type": {"text"}, "remember": {"text"}, "scroll": {"notches"}, "wait": {"seconds"}, "annotate": {"spec"}, "clear": {}, "done": {}, "failed": {}, "refused": {}}

func unpack(v any) []any {
	switch a := v.(type) {
	case []any:
		if len(a) == 0 {
			return nil
		}
		if _, ok := a[0].(string); ok {
			return a
		}
		return unpack(a[0])
	case map[string]any:
		name, _ := a["action"].(string)
		if name == "" && len(a) > 1 {
			name, _ = a["type"].(string)
		}
		name = strings.ToLower(name)
		if name != "" {
			keys, ok := fields[name]
			if !ok {
				return nil
			}
			if name == "annotate" {
				if spec, ok := a["spec"].(map[string]any); ok {
					return []any{"annotate", spec}
				}
				return []any{"annotate", a}
			}
			out := []any{name}
			if len(keys) == 2 {
				for _, k := range []string{"coords", "point", "position", "coordinates"} {
					if p, ok := a[k].([]any); ok {
						return append(out, p...)
					}
				}
			}
			for _, k := range keys {
				val := a[k]
				if val == nil {
					for _, alias := range map[string][]string{"app": {"name"}, "path": {"points", "coords"}, "strokes": {"paths", "lines", "points"}, "notches": {"amount", "delta", "value"}}[k] {
						if x := a[alias]; x != nil {
							val = x
							break
						}
					}
				}
				out = append(out, val)
			}
			return out
		}
		if _, ok := a["click"]; ok {
			delete(a, "element")
		}
		if len(a) != 1 {
			return nil
		}
		for k, value := range a {
			if k == "done" || k == "refused" || k == "failed" {
				if value == true {
					return []any{k}
				}
				if s, ok := value.(string); ok {
					switch strings.ToLower(strings.TrimSpace(s)) {
					case "false", "no", "not done":
						return nil
					}
					return []any{k}
				}
			}
			if list, ok := value.([]any); ok && k != "drag" && k != "draw" {
				return append([]any{k}, list...)
			}
			return []any{k, value}
		}
	}
	return nil
}

func parse(raw string) (Action, error) {
	raw = strings.TrimSpace(raw)
	if strings.HasPrefix(raw, "```") && strings.HasSuffix(raw, "```") && len(raw) >= 6 {
		raw = strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(raw[3:len(raw)-3], "json"), "JSON"))
	}
	var v any
	if json.Unmarshal([]byte(raw), &v) != nil && json.Unmarshal([]byte("["+raw+"]"), &v) != nil {
		return Action{}, invalid
	}
	items := unpack(v)
	if len(items) == 0 {
		return Action{}, invalid
	}
	tool, _ := items[0].(string)
	spec, known := fields[tool]
	if !known || len(items) != 1+len(spec) {
		return Action{}, invalid
	}
	a := Action{Tool: tool}
	args := items[1:]
	switch tool {
	case "done", "clear", "refused", "failed":
		return a, nil
	case "annotate":
		return parseAnnotate(args[0])
	case "draw":
		rawList, ok := args[0].([]any)
		if !ok || len(rawList) == 0 {
			return a, invalid
		}
		// Allow shorthand single polyline [[x1,y1],[x2,y2],...] by wrapping as one stroke.
		if _, singlePt := parsePointPair(rawList[0]); singlePt {
			rawList = []any{rawList}
		}
		if len(rawList) > 24 {
			return a, invalid
		}
		totalPts := 0
		for _, item := range rawList {
			ptsRaw, ok := item.([]any)
			if !ok || len(ptsRaw) < 2 || len(ptsRaw) > 100 {
				return a, invalid
			}
			stroke := make([]image.Point, 0, len(ptsRaw))
			for _, ptItem := range ptsRaw {
				pt, ok := parsePointPair(ptItem)
				if !ok {
					return a, invalid
				}
				stroke = append(stroke, pt)
			}
			totalPts += len(stroke)
			if totalPts > 500 {
				return a, invalid
			}
			a.Strokes = append(a.Strokes, stroke)
		}
	case "click", "double", "right", "drag":
		path := []any{args}
		if tool == "drag" {
			path, _ = args[0].([]any)
		}
		if len(path) < 1 || len(path) > 100 {
			return a, invalid
		}
		for _, item := range path {
			xy, ok := item.([]any)
			if !ok || len(xy) != 2 {
				return a, invalid
			}
			x, xok := xy[0].(float64)
			y, yok := xy[1].(float64)
			if !xok || !yok || x < 0 || x > 1000 || y < 0 || y > 1000 {
				return a, invalid
			}
			a.Points = append(a.Points, image.Pt(int(math.RoundToEven(x)), int(math.RoundToEven(y))))
		}
	case "wait", "scroll":
		n, ok := args[0].(float64)
		if !ok || tool == "wait" && (n < 0 || n > 5) || tool == "scroll" && (math.Abs(n) > 10 || n != math.Trunc(n)) {
			return a, invalid
		}
		a.Number = n
	default:
		a.Text, _ = args[0].(string)
		if a.Text == "" || utf8.RuneCountInString(a.Text) > 1000 || tool == "remember" && utf8.RuneCountInString(a.Text) > 200 || strings.IndexFunc(a.Text, func(c rune) bool { return c < 32 }) >= 0 {
			return a, invalid
		}
	}
	return a, nil
}

var annotationColors = map[string]string{
	"red":     "#EF4444",
	"green":   "#22C55E",
	"blue":    "#3B82F6",
	"cyan":    "#38BDF8",
	"teal":    "#14B8A6",
	"yellow":  "#FACC15",
	"amber":   "#F59E0B",
	"orange":  "#F97316",
	"purple":  "#A855F7",
	"pink":    "#EC4899",
	"white":   "#F8FAFC",
	"black":   "#0F172A",
	"gray":    "#64748B",
	"grey":    "#64748B",
	"slate":   "#1E293B",
	"crimson": "#DC2626",
	"lime":    "#84CC16",
	"gold":    "#EAB308",
}

var hexColorRe = regexp.MustCompile(`^#[0-9a-fA-F]{6}$`)

func normalizeColor(raw string) (string, bool) {
	s := strings.TrimSpace(raw)
	if s == "" {
		return "", true
	}
	if mapped, ok := annotationColors[strings.ToLower(s)]; ok {
		return mapped, true
	}
	if len(s) == 4 && s[0] == '#' {
		expanded := "#" + string([]byte{s[1], s[1], s[2], s[2], s[3], s[3]})
		if hexColorRe.MatchString(expanded) {
			return strings.ToUpper(expanded), true
		}
	}
	if hexColorRe.MatchString(s) {
		return strings.ToUpper(s), true
	}
	return "", false
}

func parsePointPair(v any) (image.Point, bool) {
	xy, ok := v.([]any)
	if !ok || len(xy) != 2 {
		return image.Point{}, false
	}
	x, xok := xy[0].(float64)
	y, yok := xy[1].(float64)
	if !xok || !yok || x < 0 || x > 1000 || y < 0 || y > 1000 {
		return image.Point{}, false
	}
	return image.Pt(int(math.RoundToEven(x)), int(math.RoundToEven(y))), true
}

func parseAnnotate(v any) (Action, error) {
	spec, ok := v.(map[string]any)
	if !ok {
		return Action{}, invalid
	}
	ann := &Annotation{}
	if s, ok := spec["shape"].(string); ok {
		ann.Shape = strings.ToLower(strings.TrimSpace(s))
	} else if s, ok := spec["kind"].(string); ok {
		ann.Shape = strings.ToLower(strings.TrimSpace(s))
	}
	switch ann.Shape {
	case "", "circle", "box", "arrow", "path", "text", "style":
	case "rect", "rectangle", "highlight":
		ann.Shape = "box"
	case "line", "freehand", "draw":
		ann.Shape = "path"
	case "ring", "oval", "ellipse":
		ann.Shape = "circle"
	case "label", "note":
		ann.Shape = "text"
	default:
		return Action{}, invalid
	}

	if s, ok := spec["label"].(string); ok {
		ann.Label = strings.TrimSpace(strings.ReplaceAll(s, "\r\n", "\n"))
	} else if s, ok := spec["text"].(string); ok {
		ann.Label = strings.TrimSpace(strings.ReplaceAll(s, "\r\n", "\n"))
	}
	if utf8.RuneCountInString(ann.Label) > 600 || strings.IndexFunc(ann.Label, func(c rune) bool { return c < 32 && c != '\n' }) >= 0 {
		return Action{}, invalid
	}

	rawColor, _ := spec["color"].(string)
	if rawColor == "" {
		rawColor, _ = spec["fg"].(string)
	}
	col, ok := normalizeColor(rawColor)
	if !ok {
		return Action{}, invalid
	}
	ann.Color = col

	rawBg, _ := spec["bg"].(string)
	if rawBg == "" {
		rawBg, _ = spec["background"].(string)
	}
	bg, ok := normalizeColor(rawBg)
	if !ok {
		return Action{}, invalid
	}
	ann.Bg = bg

	if clr, ok := spec["clear"].(bool); ok {
		ann.Clear = clr
	}

	var pts []image.Point
	if rawPts := spec["points"]; rawPts != nil {
		if pt, ok := parsePointPair(rawPts); ok {
			pts = append(pts, pt)
		} else if list, ok := rawPts.([]any); ok {
			if len(list) > 100 {
				return Action{}, invalid
			}
			for _, item := range list {
				pt, ok := parsePointPair(item)
				if !ok {
					return Action{}, invalid
				}
				pts = append(pts, pt)
			}
		} else {
			return Action{}, invalid
		}
	} else if spec["x"] != nil && spec["y"] != nil {
		pt, ok := parsePointPair([]any{spec["x"], spec["y"]})
		if !ok {
			return Action{}, invalid
		}
		pts = append(pts, pt)
	}

	if ann.Shape == "" {
		switch {
		case len(pts) == 0 && (ann.Color != "" || ann.Bg != ""):
			ann.Shape = "style"
		case len(pts) == 1 && ann.Label != "":
			ann.Shape = "text"
		case len(pts) == 1:
			ann.Shape = "circle"
		case len(pts) == 2:
			ann.Shape = "box"
		case len(pts) >= 3:
			ann.Shape = "path"
		default:
			return Action{}, invalid
		}
	}
	if ann.Shape == "style" {
		if ann.Color == "" && ann.Bg == "" {
			return Action{}, invalid
		}
	} else if len(pts) == 0 {
		return Action{}, invalid
	} else if (ann.Shape == "arrow" || ann.Shape == "path") && len(pts) < 2 {
		return Action{}, invalid
	} else if ann.Shape == "text" && ann.Label == "" {
		return Action{}, invalid
	}

	return Action{Tool: "annotate", Points: pts, Annotate: ann}, nil
}

func physical(p, size image.Point, b image.Rectangle) image.Point {
	axis := func(x, n, width int) int {
		i := min(n-1, int(math.RoundToEven(float64(x*n)/1000)))
		return (2*i + 1) * width / (2 * n)
	}
	return b.Min.Add(image.Pt(axis(p.X, size.X, b.Dx()), axis(p.Y, size.Y, b.Dy())))
}

var errManual = errors.New("高风险操作已拦截，请手动处理")

var risks = []struct {
	category string
	pattern  *regexp.Regexp
}{
	{"communication", regexp.MustCompile(`(?i)^(send(\s+(now|message|mail|email|reply))?|发送(消息|邮件)?|立即发送)(\s*[\(\[（].*)?$`)},
	{"command", regexp.MustCompile(`(?i)^(windows terminal|command prompt|windows powershell|run command|命令提示符|终端|运行命令)$`)},
	{"destructive", regexp.MustCompile(`(?i)permanently\s+delete|delete\s+all|erase\s+all|\bwipe\b|format\s+(disk|drive|volume)|factory\s+reset|drop\s+(database|table)|(purge|destroy)\s+all|remove\s+all\s+files|irreversible\s+destructive|永久删除|全部删除|清空所有|格式化磁盘|恢复出厂|销毁数据|清空回收站|empty recycle bin`)},
	{"financial", regexp.MustCompile(`(?i)(wire|bank|confirm)\s+transfer|send\s+money|authorize\s+payment|complete\s+purchase|place\s+order|pay\s+now|^(pay|purchase|支付|付款|转账|购买)$|checkout\s+now|transfer\s+\$|high-risk\s+financial|\$\s*\d{1,3},\d{3}|确认转账|电汇|立即支付|确认付款|提交订单|立即购买|立即付款|buy now|confirm payment|complete order`)},
	{"security", regexp.MustCompile(`(?i)(delete|deactivate)\s+account|disable\s+(firewall|antivirus|defender)|revoke\s+all\s+(keys|tokens)|注销账号|删除账户|关闭防火墙|停用防病毒|停用保护|关闭实时保护|disable protection`)},
}

var sendContext = regexp.MustCompile(`(?i)\bsend\b|发送消息|发送邮件|发送按钮|(?:^|\s)发送(?:\s|$)`)
var cancelLabel = regexp.MustCompile(`(?i)^(cancel|close|back|no|abort|dismiss)\b|^(取消|关闭$)`)
var commitLabel = regexp.MustCompile(`(?i)^(confirm|ok|yes|proceed|continue|submit|authorize|approve|delete|wipe|transfer|pay|send)\b|^(确认|确定|继续|提交|授权|删除|支付|转账|同意)`)

func risk(name, context string) string {
	name = strings.TrimSpace(name)
	if cancelLabel.MatchString(name) {
		return ""
	}
	checkContext := name == "" || commitLabel.MatchString(name)
	for _, r := range risks {
		if r.pattern.MatchString(name) || checkContext && r.pattern.MatchString(context) {
			return r.category
		}
	}
	return ""
}

func targetRisk(name, context string, activate bool) string {
	cat := risk(name, context)
	// Enter may activate a dialog default or submit a message from an edit field.
	if activate && cat == "" && !cancelLabel.MatchString(strings.TrimSpace(name)) {
		cat = risk("", context)
		if cat == "" && sendContext.MatchString(context) {
			cat = "communication"
		}
	}
	return cat
}

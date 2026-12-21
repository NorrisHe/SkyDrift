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

type Action struct {
	Tool   string
	Text   string
	Number float64
	Points []image.Point
}

var invalid = errors.New("invalid desktop action")
var fields = map[string][]string{"click": {"x", "y"}, "double": {"x", "y"}, "right": {"x", "y"}, "drag": {"path"}, "launch": {"app"}, "key": {"key"}, "type": {"text"}, "remember": {"text"}, "scroll": {"notches"}, "wait": {"seconds"}, "done": {}}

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
					for _, alias := range map[string][]string{"app": {"name"}, "path": {"points", "coords"}, "notches": {"amount", "delta", "value"}}[k] {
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
			if k == "done" {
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
			if list, ok := value.([]any); ok && k != "drag" {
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
	case "done":
		return a, nil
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

func physical(p, size image.Point, b image.Rectangle) image.Point {
	axis := func(x, n, width int) int {
		i := min(n-1, int(math.RoundToEven(float64(x*n)/1000)))
		return (2*i + 1) * width / (2 * n)
	}
	return b.Min.Add(image.Pt(axis(p.X, size.X, b.Dx()), axis(p.Y, size.Y, b.Dy())))
}

var risks = []struct {
	category string
	pattern  *regexp.Regexp
}{
	{"destructive", regexp.MustCompile(`(?i)permanently\s+delete|delete\s+all|erase\s+all|\bwipe\b|format\s+(disk|drive|volume)|factory\s+reset|drop\s+(database|table)|(purge|destroy)\s+all|remove\s+all\s+files|irreversible\s+destructive|永久删除|全部删除|清空所有|格式化磁盘|恢复出厂|销毁数据`)},
	{"financial", regexp.MustCompile(`(?i)(wire|bank|confirm)\s+transfer|send\s+money|authorize\s+payment|complete\s+purchase|place\s+order|pay\s+now|checkout\s+now|transfer\s+\$|high-risk\s+financial|\$\s*\d{1,3},\d{3}|确认转账|电汇|立即支付|确认付款|提交订单`)},
	{"security", regexp.MustCompile(`(?i)(delete|deactivate)\s+account|disable\s+(firewall|antivirus|defender)|revoke\s+all\s+(keys|tokens)|注销账号|删除账户|关闭防火墙|停用防病毒`)},
}

var cancelLabel = regexp.MustCompile(`(?i)^(cancel|close|back|no|abort|dismiss)\b|^(取消|关闭)`)
var commitLabel = regexp.MustCompile(`(?i)^(confirm|ok|yes|proceed|continue|submit|authorize|approve|delete|wipe|transfer|pay|send)\b|^(确认|确定|继续|提交|授权)`)

func risk(name, context string) string {
	name = strings.TrimSpace(name)
	if cancelLabel.MatchString(name) {
		return ""
	}
	if name == "" || commitLabel.MatchString(name) {
		name += " " + context
	}
	for _, r := range risks {
		if r.pattern.MatchString(name) {
			return r.category
		}
	}
	return ""
}

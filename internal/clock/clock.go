//go:build !windows

package clock

import "time"

var start = time.Now()

func Now() time.Duration { return time.Since(start) }

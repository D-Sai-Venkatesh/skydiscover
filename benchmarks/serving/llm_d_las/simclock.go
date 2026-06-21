package programaware

import "time"

// nowFunc is the package clock used for ALL time reads in program-aware.
// It defaults to the wall clock, so production behavior is unchanged. A
// discrete-event simulator injects sim-time via SetNowFunc so that head-wait
// and time-decay (the signals the LAS Pick optimizes) are computed against
// simulated time rather than wall-clock time. This is the only deviation from
// upstream ("exact logic with an injected clock"); see the project plan.
//
// Not concurrency-safe: set it once before driving the plugin. The simulator
// is single-threaded over its event loop, so this is sufficient.
var nowFunc = time.Now

// SetNowFunc overrides the package clock. Intended for the simulator only.
func SetNowFunc(f func() time.Time) {
	if f != nil {
		nowFunc = f
	}
}

// ResetNowFunc restores the wall clock.
func ResetNowFunc() { nowFunc = time.Now }

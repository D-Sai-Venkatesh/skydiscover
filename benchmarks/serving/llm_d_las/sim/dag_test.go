package main

import (
	"container/heap"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// newTestSim returns a sim wired for the FCFS picker (no real plugin needed) with
// a large KV cache and batch so timing reflects the DAG, not back-pressure.
func newTestSim(maxBatch, concurrent int) *sim {
	s := &sim{
		picker: "fcfs", maxBatch: maxBatch, concurrent: concurrent, blockSize: 16,
		ctx: context.Background(),
		tm:  timing{prefillUsPerTok: 50, decodeUsPerTok: 4000, batchAlpha: 0.03},
	}
	s.kv = newKVCache(1 << 16, 16)
	return s
}

// runSessions resets sim-time and runs s over the given sessions, returning the
// completed req for each (sessionID, evIdx).
func runSessions(s *sim, sessions []*simSession) map[[2]any]*req {
	simNowMicros = 0
	s.eq = nil
	heap.Init(&s.eq)
	s.run(sessions)
	out := map[[2]any]*req{}
	for _, r := range s.completed {
		out[[2]any{r.sessionID, r.evIdx}] = r
	}
	return out
}

func ids(base, n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = base + i
	}
	return out
}

// TestDAGParallelBranchesOverlap builds a diamond DAG (0 -> {1,2} -> 3) and
// proves the DAG semantics with BATCH-INDEPENDENT assertions on ARRIVAL
// (enqueue) times: the two independent branches are RELEASED together exactly
// when the root completes, and the join waits for BOTH branches. (dispatch/run
// overlap is a function of maxBatch, not the join logic, so it is only a
// secondary check here -- see the negative control below for the real DAG-vs-chain
// distinction.)
func TestDAGParallelBranchesOverlap(t *testing.T) {
	events := []*evNode{
		{in: ids(0, 100), out: 10},                             // 0: root
		{in: ids(1_000_000, 100), out: 10, preds: []int{0}},    // 1: branch A
		{in: ids(2_000_000, 100), out: 30, preds: []int{0}},    // 2: branch B (longer)
		{in: ids(3_000_000, 100), out: 10, preds: []int{1, 2}}, // 3: join
	}
	got := runSessions(newTestSim(8, 1), []*simSession{newSession("s0", "p0", events)})
	e0 := got[[2]any{"s0", 0}]
	e1 := got[[2]any{"s0", 1}]
	e2 := got[[2]any{"s0", 2}]
	e3 := got[[2]any{"s0", 3}]
	for i, r := range []*req{e0, e1, e2, e3} {
		if r == nil {
			t.Fatalf("event %d did not complete", i)
		}
	}

	// Both branches are RELEASED (arrive) together, exactly at root completion.
	// This is batch-independent: it proves onEventComplete releases all ready
	// successors when their shared predecessor finishes.
	if e1.enqueueUs != e0.completeUs || e2.enqueueUs != e0.completeUs {
		t.Errorf("branches not released together at root completion: e0.done=%d e1.arr=%d e2.arr=%d",
			e0.completeUs, e1.enqueueUs, e2.enqueueUs)
	}
	// Join is RELEASED only after BOTH branches complete (predMaxDone = MAX).
	wantJoin := max64(e1.completeUs, e2.completeUs)
	if e3.enqueueUs != wantJoin {
		t.Errorf("join not released at max(branch completion): e3.arr=%d want=%d (e1.done=%d e2.done=%d)",
			e3.enqueueUs, wantJoin, e1.completeUs, e2.completeUs)
	}
	// Secondary (maxBatch>=2): with capacity the branches also overlap in flight.
	if overlapStart, overlapEnd := max64(e1.dispatchUs, e2.dispatchUs), min64(e1.completeUs, e2.completeUs); overlapStart >= overlapEnd {
		t.Errorf("branches do not overlap in flight: e1=[%d,%d] e2=[%d,%d]",
			e1.dispatchUs, e1.completeUs, e2.dispatchUs, e2.completeUs)
	}

	// Negative control: re-wire as a CHAIN 0 -> 1 -> 2 -> 3 (branch 2 now depends
	// on branch 1). The release-together property must NOT hold: event 2 is
	// released at event 1's completion, not at the root's. This confirms the
	// assertions above actually distinguish a DAG from a chain.
	chain := []*evNode{
		{in: ids(0, 100), out: 10},
		{in: ids(1_000_000, 100), out: 10, preds: []int{0}},
		{in: ids(2_000_000, 100), out: 30, preds: []int{1}},
		{in: ids(3_000_000, 100), out: 10, preds: []int{2}},
	}
	cg := runSessions(newTestSim(8, 1), []*simSession{newSession("c0", "p0", chain)})
	c0, c2 := cg[[2]any{"c0", 0}], cg[[2]any{"c0", 2}]
	c1 := cg[[2]any{"c0", 1}]
	if c2.enqueueUs == c0.completeUs {
		t.Errorf("chain control failed: event 2 released at root completion (should be at event 1 completion)")
	}
	if c2.enqueueUs != c1.completeUs {
		t.Errorf("chain control: event 2 should be released at event 1 completion: c2.arr=%d c1.done=%d", c2.enqueueUs, c1.completeUs)
	}
}

// TestDAGLinearSerializes asserts a pure chain 0 -> 1 -> 2 runs strictly
// sequentially: each event is dispatched only after its predecessor completes.
func TestDAGLinearSerializes(t *testing.T) {
	events := []*evNode{
		{in: ids(0, 100), out: 10},
		{in: ids(1_000_000, 100), out: 10, preds: []int{0}, waitUs: 5000},
		{in: ids(2_000_000, 100), out: 10, preds: []int{1}, waitUs: 7000},
	}
	got := runSessions(newTestSim(8, 1), []*simSession{newSession("s0", "p0", events)})
	e0, e1, e2 := got[[2]any{"s0", 0}], got[[2]any{"s0", 1}], got[[2]any{"s0", 2}]
	if e1.dispatchUs < e0.completeUs+5000 {
		t.Errorf("e1 dispatched too early: e0.done=%d +wait5000, e1.disp=%d", e0.completeUs, e1.dispatchUs)
	}
	if e2.dispatchUs < e1.completeUs+7000 {
		t.Errorf("e2 dispatched too early: e1.done=%d +wait7000, e2.disp=%d", e1.completeUs, e2.dispatchUs)
	}
}

// TestLoadTraceSegmentsReuseIDs writes a 2-event DAG trace and asserts loadTrace
// materializes the input id-streams so that a `shared` segment reuses the
// source's INPUT prefix and an `output` segment injects the source's generated
// OUTPUT ids -> KV prefix reuse fires on the successor.
func TestLoadTraceSegmentsReuseIDs(t *testing.T) {
	const outBase = 1 << 40
	trace := map[string]any{
		"sessions": []any{
			map[string]any{
				"id": "s0", "program": "p0",
				"events": []any{
					map[string]any{ // e0: 64 unique input tokens, 32 output tokens
						"in": 64, "out": 32, "preds": []any{}, "wait_us": 0,
						"segments": []any{map[string]any{"type": "unique", "tokens": 64}},
					},
					map[string]any{ // e1: 64 shared (e0 input) + 32 output (e0) + 16 unique = 112
						"in": 112, "out": 8, "preds": []any{0}, "wait_us": 0,
						"segments": []any{
							map[string]any{"type": "shared", "tokens": 64, "src": 0},
							map[string]any{"type": "output", "tokens": 32, "src": 0},
							map[string]any{"type": "unique", "tokens": 16},
						},
					},
				},
			},
		},
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "t.json")
	b, _ := json.Marshal(trace)
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}

	sessions := loadTrace(path, 1)
	if len(sessions) != 1 || len(sessions[0].events) != 2 {
		t.Fatalf("unexpected sessions/events: %+v", sessions)
	}
	e0, e1 := sessions[0].events[0], sessions[0].events[1]
	if len(e0.in) != 64 || len(e1.in) != 112 {
		t.Fatalf("input lengths: e0=%d e1=%d", len(e0.in), len(e1.in))
	}
	// Shared segment: e1's first 64 ids == e0's input ids.
	for i := 0; i < 64; i++ {
		if e1.in[i] != e0.in[i] {
			t.Fatalf("shared prefix mismatch at %d: e1=%d e0=%d", i, e1.in[i], e0.in[i])
		}
	}
	// Output segment: e1's next 32 ids are e0's generated output ids (>= outBase).
	for i := 64; i < 96; i++ {
		if e1.in[i] < outBase {
			t.Errorf("expected injected output id (>=outBase) at %d, got %d", i, e1.in[i])
		}
	}
	// Unique tail: 16 fresh ids below outBase.
	for i := 96; i < 112; i++ {
		if e1.in[i] >= outBase {
			t.Errorf("expected fresh unique id at %d, got %d", i, e1.in[i])
		}
	}

	// Run it: e1 shares e0's 64-token prefix, so KV reuse must fire (hit rate > 0).
	got := runSessions(newTestSim(8, 1), sessions)
	if got[[2]any{"s0", 1}] == nil {
		t.Fatal("e1 did not complete")
	}
	s := newTestSim(8, 1)
	runSessions(s, loadTrace(path, 1))
	if s.kv.hitRate() <= 0 {
		t.Errorf("expected KV reuse from shared/output segments, hitRate=%f", s.kv.hitRate())
	}
}

// TestDAGDeterminism runs the same synthetic workload twice and asserts identical
// per-request dispatch/completion timestamps -- a regression guard against any
// map-iteration-order leak into the dispatch path.
func TestDAGDeterminism(t *testing.T) {
	run := func() map[[2]any]*req {
		return runSessions(newTestSim(4, 8), genSessions(7, 2, 4, 3, 32, 16, 8, 5000))
	}
	a, b := run(), run()
	if len(a) != len(b) {
		t.Fatalf("different completion counts: %d vs %d", len(a), len(b))
	}
	for k, ra := range a {
		rb, ok := b[k]
		if !ok {
			t.Fatalf("req %v missing in second run", k)
		}
		if ra.dispatchUs != rb.dispatchUs || ra.completeUs != rb.completeUs {
			t.Errorf("nondeterministic timing for %v: run1=(%d,%d) run2=(%d,%d)",
				k, ra.dispatchUs, ra.completeUs, rb.dispatchUs, rb.completeUs)
		}
	}
}

func max64(a, b int64) int64 {
	if a > b {
		return a
	}
	return b
}
func min64(a, b int64) int64 {
	if a < b {
		return a
	}
	return b
}

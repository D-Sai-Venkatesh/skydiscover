// Command llmdlas-sim drives the REAL llm-d program-aware LAS fairness plugin
// over a discrete-event simulation of a batched LLM serving engine with a
// paged KV cache (LRU + prefix reuse) and parametric prefill/decode timing.
//
// The plugin's scheduling decision (FairnessPolicy.Pick -> the evolved
// LASStrategy.Pick) chooses which program/tenant's queued request to dispatch
// next; PreRequest/ResponseBody track the plugin's lifecycle against sim-time
// (injected via programaware.SetNowFunc). Engine and cadence are faithful
// models; only the 3 hooks + LASStrategy are real code.
//
// Workload: closed-loop sessions, kept at `concurrent` active (a new session
// starts when one finishes). Two modes:
//   - synthetic (genSessions, default): each session is a linear chain whose
//     calls share a growing token prefix, exercising the KV prefix cache.
//   - real trace (loadTrace via --trace): each session is a causal DAG from
//     make_trace.py; a call arrives when ALL its predecessors complete + wait_us,
//     so independent branches overlap and chains serialize. Each call's token-id
//     stream is materialized from its {shared|output|unique} input segments, so KV
//     prefix reuse reflects the real conversation.
//
// Timing is a parametric roofline (prefill compute-bound per token; decode
// memory-bound per token, scaled by batch size). Numbers are uncalibrated
// (Qwen3-30B-A3B / 4xH100 ballpark) so results are RELATIVE rankings, not
// absolute latencies. A full FLOPs roofline (BLIS sim/latency) is a later step.
package main

import (
	"container/heap"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkrc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	programaware "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/program-aware"
)

// ---- sim clock --------------------------------------------------------------

var t0 = time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
var simNowMicros int64

func simNow() time.Time   { return t0.Add(time.Duration(simNowMicros) * time.Microsecond) }
func usToTime(us int64) time.Time { return t0.Add(time.Duration(us) * time.Microsecond) }

// ---- workload (closed-loop sessions; per-session causal DAG of LLM calls) ----

// evNode is one LLM call (an event) in a session's causal DAG. `in` is the
// already-materialized input token-id stream (built from the trace's input
// segments so KV prefix reuse fires); `preds` are predecessor event indices
// within the same session; the event arrives waitUs after its last predecessor
// completes. predRemaining/predMaxDone are per-run replay state.
type evNode struct {
	in      []int // full-KV mode: materialized input token-id stream (nil in --light-kv)
	inCount int   // recorded input token count (== len(in) in full mode)
	covered int   // --light-kv: KV-reused leading prefix tokens, derived from segments
	out     int
	preds   []int
	waitUs  int64

	predRemaining int
	predMaxDone   int64
}

type simSession struct {
	id        string
	tenant    string
	events    []*evNode
	succ      [][]int // succ[i] = events that depend on event i
	doneCount int
}

func newSession(id, tenant string, events []*evNode) *simSession {
	s := &simSession{id: id, tenant: tenant, events: events, succ: make([][]int, len(events))}
	for i, ev := range events {
		ev.predRemaining = len(ev.preds)
		for _, p := range ev.preds {
			s.succ[p] = append(s.succ[p], i)
		}
	}
	return s
}

type req struct {
	reqID     string
	tenant    string
	sessionID string
	input     []int // nil in --light-kv mode
	inCount   int   // recorded input token count (used for timing/cost)
	output    int
	ir        *fwksched.InferenceRequest

	sess  *simSession
	evIdx int

	enqueueUs    int64
	dispatchUs   int64 // flow-control dispatch time (Pick chose it; flow-queue wait ends)
	runStartUs   int64 // pod admitted it to the running batch (service starts)
	completeUs   int64
	coveredToks  int // prompt tokens served from KV prefix cache
	batchAtAdmit int
}

// genSessions builds deterministic synthetic sessions: each is a linear chain
// of calls whose input is a growing prefix of a per-session token stream (turn k
// input = first cumLen_k unique ids), so the KV prefix cache reuses the context
// across turns. Modeled as a DAG (each call depends only on the prior one) so it
// drives the same replay engine as the real traces.
func genSessions(seed int64, nTenants, sessionsPerTenant, turnsPerSession, l0, growth, output int, thinkUs int64) []*simSession {
	r := rand.New(rand.NewSource(seed))
	var out []*simSession
	sessGlobal := 0
	for ti := 0; ti < nTenants; ti++ {
		tenant := fmt.Sprintf("p%d", ti)
		for si := 0; si < sessionsPerTenant; si++ {
			base := sessGlobal * 1_000_000 // disjoint id ranges -> no cross-session prefix collisions
			events := make([]*evNode, 0, turnsPerSession)
			cum := 0
			for k := 0; k < turnsPerSession; k++ {
				cum += l0 + k*growth
				inp := make([]int, cum)
				for i := 0; i < cum; i++ {
					inp[i] = base + i
				}
				ev := &evNode{in: inp, inCount: len(inp), out: output + r.Intn(output+1)}
				if k > 0 {
					ev.preds = []int{k - 1}
					ev.waitUs = thinkUs
				}
				events = append(events, ev)
			}
			out = append(out, newSession(fmt.Sprintf("s%d", sessGlobal), tenant, events))
			sessGlobal++
		}
	}
	return out
}

// traceFile is the DAG schema emitted by make_trace.py (schema "dag-v1").
type traceFile struct {
	Sessions []struct {
		ID      string `json:"id"`
		Program string `json:"program"`
		Events  []struct {
			In       int   `json:"in"`
			Out      int   `json:"out"`
			Preds    []int `json:"preds"`
			WaitUs   int64 `json:"wait_us"`
			Segments []struct {
				Type   string `json:"type"`
				Tokens int    `json:"tokens"`
				Src    *int   `json:"src"`
			} `json:"segments"`
		} `json:"events"`
	} `json:"sessions"`
}

// loadTrace reads the causal-DAG sessions.json from make_trace.py and builds the
// replay sessions. Each event's input token-id stream is materialized from its
// input segments so the KV prefix cache reflects real reuse:
//
//	shared(src)  -> the source event's INPUT id-stream prefix  (KV cache hit)
//	output(src)  -> the source event's generated OUTPUT id-stream (injected result)
//	unique       -> fresh globally-disjoint ids                  (new content)
//
// Unique ids live in [0, outBase) and output ids in [outBase, 2*outBase); both
// are globally disjoint across sessions, so cross-session prefixes never collide.
func loadTrace(path string, seed int64, light bool) []*simSession {
	b, err := os.ReadFile(path)
	if err != nil {
		fmt.Fprintln(os.Stderr, "trace read error:", err)
		os.Exit(1)
	}
	var tf traceFile
	if err := json.Unmarshal(b, &tf); err != nil {
		fmt.Fprintln(os.Stderr, "trace parse error:", err)
		os.Exit(1)
	}

	const outBase = 1 << 40 // output-id range start; unique ids stay below it (needs 64-bit int)
	var uniqCtr, outCtr int64
	out := make([]*simSession, 0, len(tf.Sessions))
	for _, ts := range tf.Sessions {
		events := make([]*evNode, len(ts.Events))
		var outIDs, inIDs [][]int
		if !light {
			outIDs = make([][]int, len(ts.Events)) // each event's generated output ids
			inIDs = make([][]int, len(ts.Events))  // each event's materialized input ids
		}
		for i, te := range ts.Events {
			// Validate predecessor indices reference strictly-earlier events (both
			// modes). This guarantees the DAG is acyclic and every event is reachable
			// from a root, so a closed-loop session always completes (a forward/cyclic
			// edge would otherwise silently leak its concurrency slot).
			for _, p := range te.Preds {
				if p < 0 || p >= i {
					fmt.Fprintf(os.Stderr, "trace error: session %s event %d has out-of-order pred %d (must be in [0,%d))\n", ts.ID, i, p, i)
					os.Exit(1)
				}
			}
			ev := &evNode{inCount: te.In, out: te.Out, preds: te.Preds, waitUs: te.WaitUs}

			if light {
				// --light-kv: skip id materialization (and the SHA-256 prefix hashing
				// it feeds) entirely -- it does not scale to very long contexts. The
				// KV-reused prefix is the leading contiguous run of shared/output
				// segments (the cacheable prefix); `covered` is that length, and the
				// engine assumes ample KV (no eviction of the reused prefix).
				cov := 0
				for _, sg := range te.Segments {
					if sg.Type == "shared" || sg.Type == "output" {
						cov += sg.Tokens
					} else {
						break // first unique segment ends the reusable prefix
					}
				}
				if cov > te.In {
					cov = te.In
				}
				ev.covered = cov
				events[i] = ev
				continue
			}

			// Full mode: reserve this event's output id-stream (consumers reference it).
			oid := make([]int, te.Out)
			for k := range oid {
				oid[k] = int(outBase + outCtr)
				outCtr++
			}
			outIDs[i] = oid

			// Materialize the input id-stream by concatenating segments in order
			// (shared prefix, injected outputs, unique tail). KV reuse is block
			// aligned: the cache hashes full block-size chunks, so a segment whose
			// token count is not a block multiple only yields hits for its whole
			// blocks -- the partial block straddling a segment boundary is a fresh
			// block, exactly as a real paged KV cache would treat it.
			in := make([]int, 0, te.In)
			for _, sg := range te.Segments {
				switch sg.Type {
				case "shared":
					if sg.Src != nil && *sg.Src >= 0 && *sg.Src < i {
						src := inIDs[*sg.Src]
						n := sg.Tokens
						if n > len(src) {
							n = len(src)
						}
						in = append(in, src[:n]...)
						for j := n; j < sg.Tokens; j++ { // overflow -> fresh
							in = append(in, int(uniqCtr))
							uniqCtr++
						}
					} else {
						for j := 0; j < sg.Tokens; j++ {
							in = append(in, int(uniqCtr))
							uniqCtr++
						}
					}
				case "output":
					if sg.Src != nil && *sg.Src >= 0 && *sg.Src < i {
						src := outIDs[*sg.Src]
						n := sg.Tokens
						if n > len(src) {
							n = len(src)
						}
						in = append(in, src[:n]...)
						for j := n; j < sg.Tokens; j++ {
							in = append(in, int(uniqCtr))
							uniqCtr++
						}
					} else {
						for j := 0; j < sg.Tokens; j++ {
							in = append(in, int(uniqCtr))
							uniqCtr++
						}
					}
				default: // "unique"
					for j := 0; j < sg.Tokens; j++ {
						in = append(in, int(uniqCtr))
						uniqCtr++
					}
				}
			}
			// Reconcile to the recorded input length (rounding safety).
			for len(in) < te.In {
				in = append(in, int(uniqCtr))
				uniqCtr++
			}
			if len(in) > te.In {
				in = in[:te.In]
			}
			inIDs[i] = in
			ev.in = in
			ev.inCount = len(in)
			events[i] = ev
		}
		out = append(out, newSession(ts.ID, ts.Program, events))
	}
	// Seed-shuffle activation order so different seeds vary the contention.
	rand.New(rand.NewSource(seed)).Shuffle(len(out), func(i, j int) { out[i], out[j] = out[j], out[i] })
	return out
}

// ---- event queue ------------------------------------------------------------

type evKind int

const (
	evArrival evKind = iota
	evCompletion
	evDispatch // flow-control dispatch cycle (one Pick), re-armed like the real controller
)

// Saturation detector (utilization detector, the llm-d-router default): dispatch
// head-of-line-blocks when saturation >= satUsageLimit, where
// saturation = max(podWaitingDepth/(satQueueDepthThreshold*replicas), kvUtil/satKVUtilThreshold).
const (
	satQueueDepthThreshold = 5    // per-replica pod waiting-queue depth "ideal"
	satKVUtilThreshold     = 0.8  // KV-cache utilization "ideal"
	satUsageLimit          = 1.0  // default static usage-limit ceiling
	dispatchIntervalUs     = 1000 // ~1ms controller cadence (re-arm spacing)
)

type event struct {
	tUs  int64
	seq  int64
	kind evKind
	r    *req
}

type eventQueue []*event

func (q eventQueue) Len() int { return len(q) }
func (q eventQueue) Less(i, j int) bool {
	if q[i].tUs != q[j].tUs {
		return q[i].tUs < q[j].tUs
	}
	return q[i].seq < q[j].seq
}
func (q eventQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *eventQueue) Push(x any)   { *q = append(*q, x.(*event)) }
func (q *eventQueue) Pop() any     { old := *q; n := len(old); it := old[n-1]; *q = old[:n-1]; return it }

// ---- simulator --------------------------------------------------------------

type sim struct {
	picker      string
	maxBatch    int
	concurrent  int     // closed-loop: keep this many sessions active (used when sessionRate==0)
	sessionRate float64 // open-loop: sessions/sec (Poisson arrivals); >0 disables the concurrency cap
	seed        int64   // RNG seed (for open-loop inter-arrival times)
	replicas    int     // backend model-server replicas (pods); aggregate batch = maxBatch*replicas
	blockSize   int
	rp          rooflineProfile
	light       bool // --light-kv: segment-derived covered, no id materialization/hashing

	tenants []string
	queues  map[string][]*req
	kv      *kvCache

	pending []*simSession
	active  map[string]*simSession

	podWaiting      []*req // dispatched by the flow controller, waiting at the pod(s) to run
	dispatchPending bool   // at most one flow-dispatch cycle armed at a time

	eq         eventQueue
	seq        int64
	running    int
	reqCounter int

	completed []*req
	stalls    int
	kvPeak    int

	lightCovered int64 // --light-kv: sum of covered prefix tokens (for hit rate)
	lightInTotal int64 // --light-kv: sum of input tokens

	fp  flowcontrol.FairnessPolicy
	pre fwkrc.PreRequest
	rb  fwkrc.ResponseBodyProcessor
	ctx context.Context
}

func (s *sim) push(tUs int64, kind evKind, r *req) {
	s.seq++
	heap.Push(&s.eq, &event{tUs: tUs, seq: s.seq, kind: kind, r: r})
}

func (s *sim) newReq(sess *simSession, idx int) *req {
	ev := sess.events[idx]
	s.reqCounter++
	return &req{
		reqID: fmt.Sprintf("r%d", s.reqCounter), tenant: sess.tenant, sessionID: sess.id,
		input: ev.in, inCount: ev.inCount, output: ev.out, sess: sess, evIdx: idx,
		ir: &fwksched.InferenceRequest{FairnessID: sess.tenant},
	}
}

// openLoopArrivals schedules EVERY session to begin at its own Poisson arrival
// time (rate s.sessionRate sessions/sec, exponential inter-arrivals) -- an
// open-loop load with NO concurrency cap: arrivals are independent of completions,
// so if the rate exceeds service capacity the queues (and waits) grow without
// bound during the arrival window. Each session's root events fire at its arrival
// time (+ their wait); intra-session turns still follow the DAG.
func (s *sim) openLoopArrivals() {
	rng := rand.New(rand.NewSource(s.seed ^ 0x5f3759df))
	var tUs int64
	for _, sess := range s.pending {
		// inter-arrival ~ Exp(rate): dt = -ln(U)/rate seconds
		dt := -math.Log(1.0-rng.Float64()) / s.sessionRate
		tUs += int64(dt * 1e6)
		for idx, ev := range sess.events {
			if len(ev.preds) == 0 {
				s.push(tUs+ev.waitUs, evArrival, s.newReq(sess, idx))
			}
		}
	}
	s.pending = nil // all arrivals scheduled; onEventComplete won't re-activate
}

// activate starts pending sessions until `concurrent` are active, scheduling each
// session's root events (no predecessors) as arrivals at the current sim time.
func (s *sim) activate() {
	for len(s.active) < s.concurrent && len(s.pending) > 0 {
		sess := s.pending[0]
		s.pending = s.pending[1:]
		s.active[sess.id] = sess
		for idx, ev := range sess.events {
			if len(ev.preds) == 0 {
				s.push(simNowMicros+ev.waitUs, evArrival, s.newReq(sess, idx))
			}
		}
	}
}

func (s *sim) run(sessions []*simSession) {
	s.queues = map[string][]*req{}
	s.active = map[string]*simSession{}
	s.podWaiting = nil
	s.dispatchPending = false
	s.pending = sessions
	tset := map[string]bool{}
	for _, ss := range sessions {
		tset[ss.tenant] = true
	}
	for t := range tset {
		s.tenants = append(s.tenants, t)
	}
	// Sorted, and the SINGLE source of tenant iteration order in the dispatch path
	// (choose/buildBand). Never range over the s.queues map for dispatch decisions
	// -- Go map order is randomized and would break determinism.
	sort.Strings(s.tenants)

	heap.Init(&s.eq)
	if s.sessionRate > 0 {
		s.openLoopArrivals() // schedule every session at a Poisson arrival time
	} else {
		s.activate() // closed-loop: keep `concurrent` sessions active
	}

	for s.eq.Len() > 0 {
		ev := heap.Pop(&s.eq).(*event)
		simNowMicros = ev.tUs
		switch ev.kind {
		case evArrival:
			ev.r.enqueueUs = simNowMicros
			s.queues[ev.r.tenant] = append(s.queues[ev.r.tenant], ev.r)
			s.scheduleDispatch(0) // a new flow-queued request -> run a dispatch cycle
		case evCompletion:
			s.running--
			ev.r.completeUs = simNowMicros
			if !s.light {
				s.kv.release(ev.r.reqID)
			}
			if s.picker == "las" {
				resp := &fwkrc.Response{
					EndOfStream: true,
					Usage: requesthandling.Usage{
						PromptTokens:     ev.r.inCount,
						CompletionTokens: ev.r.output,
					},
				}
				s.rb.ResponseBody(s.ctx, ev.r.ir, resp, nil)
			}
			ev.r.input = nil // no longer needed; let the id stream be GC'd
			s.completed = append(s.completed, ev.r)
			s.onEventComplete(ev.r)
			s.podAdmit()          // a batch slot freed -> admit waiting pod requests
			s.scheduleDispatch(0) // saturation may have dropped -> resume flow dispatch
		case evDispatch:
			s.dispatchPending = false
			s.flowDispatch()
		}
	}
}

// kvUtil is the KV-cache utilization fraction used by the saturation detector.
// In --light-kv mode the KV cache isn't populated (ample KV assumed), so the KV
// term is omitted (0) and the pod waiting-queue depth drives saturation.
func (s *sim) kvUtil() float64 {
	if s.light {
		return 0
	}
	return s.kv.utilization()
}

// saturated reports the real utilization detector's verdict: the backend is
// saturated (and the flow controller head-of-line-blocks) when the worse of the
// pod queue-depth ratio and the KV-utilization ratio reaches the usage limit.
func (s *sim) saturated() bool {
	sat := float64(len(s.podWaiting)) / float64(satQueueDepthThreshold*s.replicas)
	if kv := s.kvUtil() / satKVUtilThreshold; kv > sat {
		sat = kv
	}
	return sat >= satUsageLimit
}

// scheduleDispatch arms a single flow-control dispatch cycle at simNow+delay,
// deduped so at most one is pending (mirrors the real controller's ticker/arrival
// re-arm; the cadence makes head-wait advance between Picks).
func (s *sim) scheduleDispatch(delayUs int64) {
	if s.dispatchPending {
		return
	}
	s.dispatchPending = true
	s.push(simNowMicros+delayUs, evDispatch, nil)
}

func (s *sim) anyQueued() bool {
	for _, t := range s.tenants {
		if len(s.queues[t]) > 0 {
			return true
		}
	}
	return false
}

// podAdmit is the backend's continuous batching: greedily move requests from the
// pod waiting queue into the running batch while a slot is free and KV can be
// allocated. A KV-full stop leaves requests in podWaiting (raising saturation).
func (s *sim) podAdmit() {
	for s.running < s.maxBatch*s.replicas && len(s.podWaiting) > 0 {
		r := s.podWaiting[0]
		var covered int
		if s.light {
			ev := r.sess.events[r.evIdx]
			covered = (ev.covered / s.blockSize) * s.blockSize
			if covered > r.inCount {
				covered = r.inCount
			}
			s.lightCovered += int64(covered)
			s.lightInTotal += int64(r.inCount)
		} else {
			var ok bool
			covered, ok = s.kv.allocatePrefill(r.reqID, r.input)
			if !ok {
				s.stalls++ // KV-pressure: can't admit more this step; rest stay waiting
				return
			}
			decodeBlocks := (r.output + s.blockSize - 1) / s.blockSize
			if !s.kv.reserveBlocks(r.reqID, decodeBlocks) {
				s.kv.release(r.reqID)
				s.stalls++
				return
			}
			if used := s.kv.usedBlocks(); used > s.kvPeak {
				s.kvPeak = used
			}
		}
		s.podWaiting = s.podWaiting[1:]
		r.coveredToks = covered
		r.runStartUs = simNowMicros
		s.running++
		// Per-replica batch size (decode roofline is per-pod); replicas=1 -> running.
		r.batchAtAdmit = (s.running + s.replicas - 1) / s.replicas
		s.push(simNowMicros+s.serviceUs(r), evCompletion, r)
	}
}

// flowDispatch runs ONE flow-control dispatch cycle: if the backend is not
// saturated, Pick one program's head request and hand it to the pod (PreRequest /
// inFlight++ fires here, as in the real Director). It then re-arms the next cycle
// if work remains -- one dispatch per cycle, mirroring the real dispatchCycle.
func (s *sim) flowDispatch() {
	if s.saturated() {
		return // head-of-line block; resume on the next completion
	}
	tenant := s.choose() // the real plugin's Pick (or fcfs/sjf baseline)
	if tenant == "" {
		return
	}
	q := s.queues[tenant]
	r := q[0]
	s.queues[tenant] = q[1:]
	r.dispatchUs = simNowMicros // flow-queue wait ends here -- the wait Pick controls
	if s.picker == "las" {
		s.pre.PreRequest(s.ctx, r.ir, nil) // RecordDispatched / inFlight++ at flow dispatch
	}
	s.podWaiting = append(s.podWaiting, r)
	s.podAdmit() // the pod may start it immediately if a slot is free
	if !s.saturated() && s.anyQueued() {
		s.scheduleDispatch(dispatchIntervalUs) // one per cycle, spaced by the cadence
	}
}

// onEventComplete advances the session's DAG: it releases each successor whose
// predecessors are now all complete (scheduling its arrival waitUs after the last
// predecessor finished), and when every event is done frees the session slot and
// activates the next pending session. Independent successors are released
// together, so parallel branches overlap; a linear chain serializes.
func (s *sim) onEventComplete(r *req) {
	sess := r.sess
	sess.doneCount++
	for _, succIdx := range sess.succ[r.evIdx] {
		se := sess.events[succIdx]
		if r.completeUs > se.predMaxDone {
			se.predMaxDone = r.completeUs
		}
		se.predRemaining--
		if se.predRemaining == 0 {
			s.push(se.predMaxDone+se.waitUs, evArrival, s.newReq(sess, succIdx))
		}
	}
	if sess.doneCount == len(sess.events) {
		for _, e := range sess.events {
			e.in = nil // session done -> release its materialized id streams
		}
		delete(s.active, sess.id)
		s.activate()
	}
}

// serviceUs estimates a request's total service time with the FLOPs/bandwidth
// roofline: one prefill step over the new (uncached) prompt tokens, then one
// decode step per output token. The decode step is modeled as a batch of
// batchAtAdmit concurrent decodes at the request's mean context length, so the
// per-token decode cost reflects batch contention (weights amortized over the
// batch, KV/activation bytes growing with it) -- the continuous-batching economics
// the old parametric (1+alpha*(batch-1)) term only crudely approximated.
func (s *sim) serviceUs(r *req) int64 {
	seqStart := int64(r.coveredToks)
	newPrefill := r.inCount - r.coveredToks
	if newPrefill < 0 {
		newPrefill = 0
	}
	prefillUs := s.rp.stepUs([]prefillReq{{progress: seqStart, newTokens: newPrefill}}, nil)

	batch := r.batchAtAdmit
	if batch < 1 {
		batch = 1
	}
	meanCtx := seqStart + int64(newPrefill) + int64(r.output)/2
	decodes := make([]decodeReq, batch)
	for i := range decodes {
		decodes[i] = decodeReq{progress: meanCtx}
	}
	decodeStepUs := s.rp.stepUs(nil, decodes)
	return prefillUs + int64(r.output)*decodeStepUs
}

func (s *sim) choose() string {
	switch s.picker {
	case "las":
		got, err := s.fp.Pick(s.ctx, s.buildBand())
		if err != nil || got == nil {
			return ""
		}
		return got.FlowKey().ID
	case "fcfs":
		best, bestT := int64(math.MaxInt64), ""
		for _, t := range s.tenants {
			if len(s.queues[t]) == 0 {
				continue
			}
			if e := s.queues[t][0].enqueueUs; e < best {
				best, bestT = e, t
			}
		}
		return bestT
	case "sjf":
		best, bestT := math.MaxInt64, ""
		for _, t := range s.tenants {
			if len(s.queues[t]) == 0 {
				continue
			}
			if n := len(s.queues[t][0].input); n < best {
				best, bestT = n, t
			}
		}
		return bestT
	default:
		return ""
	}
}

func (s *sim) buildBand() *fwkfcmocks.MockPriorityBandAccessor {
	return &fwkfcmocks.MockPriorityBandAccessor{
		PriorityV: 0,
		IterateQueuesFunc: func(cb func(flowcontrol.FlowQueueAccessor) bool) {
			for _, t := range s.tenants {
				q := s.queues[t]
				fq := &fwkfcmocks.MockFlowQueueAccessor{LenV: len(q), FlowKeyV: flowcontrol.FlowKey{ID: t}}
				if len(q) > 0 {
					fq.PeekHeadV = &fwkfcmocks.MockQueueItemAccessor{
						EnqueueTimeV:     usToTime(q[0].enqueueUs),
						OriginalRequestV: &fwkfcmocks.MockFlowControlRequest{InferenceRequestV: q[0].ir},
					}
				}
				if !cb(fq) {
					return
				}
			}
		},
	}
}

// ---- metrics ----------------------------------------------------------------

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p/100*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

type metrics struct {
	Picker          string             `json:"picker"`
	Seed            int64              `json:"seed"`
	Completed       int                `json:"completed"`
	QueueWaitMean   float64            `json:"queue_wait_ms_mean"`
	QueueWaitP50    float64            `json:"queue_wait_ms_p50"`
	QueueWaitP99    float64            `json:"queue_wait_ms_p99"`
	E2EP99          float64            `json:"e2e_ms_p99"`
	JainWait        float64            `json:"jain_wait"`
	ThroughputRPS   float64            `json:"throughput_rps"`
	SimSeconds      float64            `json:"sim_seconds"`
	KVHitRate       float64            `json:"kv_hit_rate"`
	KVPeakBlocks    int                `json:"kv_peak_blocks"`
	AdmissionStalls int                `json:"admission_stalls"`
	ByTenantAvg     map[string]float64 `json:"by_tenant_avg_wait_ms"`
}

func (s *sim) metrics(seed int64) metrics {
	waits := make([]float64, 0, len(s.completed))
	e2es := make([]float64, 0, len(s.completed))
	sum := map[string]float64{}
	cnt := map[string]int{}
	var last int64
	var total float64
	for _, r := range s.completed {
		w := float64(r.dispatchUs-r.enqueueUs) / 1000.0
		e := float64(r.completeUs-r.enqueueUs) / 1000.0
		waits = append(waits, w)
		e2es = append(e2es, e)
		sum[r.tenant] += w
		cnt[r.tenant]++
		total += w
		if r.completeUs > last {
			last = r.completeUs
		}
	}
	sort.Float64s(waits)
	sort.Float64s(e2es)

	keys := make([]string, 0, len(sum))
	for k := range sum {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var js, jsq, n float64
	byTenant := map[string]float64{}
	for _, k := range keys {
		a := sum[k] / float64(cnt[k])
		byTenant[k] = a
		js += a
		jsq += a * a
		n++
	}
	jain := 1.0
	if n > 1 && jsq > 0 {
		jain = (js * js) / (n * jsq)
	}

	simSec := float64(last) / 1e6
	mean := 0.0
	if len(waits) > 0 {
		mean = total / float64(len(waits))
	}
	tput := 0.0
	if simSec > 0 {
		tput = float64(len(s.completed)) / simSec
	}
	kvHit := s.kv.hitRate()
	if s.light {
		kvHit = 0.0
		if s.lightInTotal > 0 {
			kvHit = float64(s.lightCovered) / float64(s.lightInTotal)
		}
	}
	return metrics{
		Picker: s.picker, Seed: seed, Completed: len(s.completed),
		QueueWaitMean: mean, QueueWaitP50: percentile(waits, 50), QueueWaitP99: percentile(waits, 99),
		E2EP99: percentile(e2es, 99), JainWait: jain, ThroughputRPS: tput, SimSeconds: simSec,
		KVHitRate: kvHit, KVPeakBlocks: s.kvPeak, AdmissionStalls: s.stalls,
		ByTenantAvg: byTenant,
	}
}

// ---- per-program records (CDF analysis) -------------------------------------

// programRec aggregates one program's (tenant's) completed requests. With
// program=session_id each program is one agent run, so num_requests is the
// session's turn/event count. e2e_ms is the program's total serving latency
// (sum of per-request enqueue->complete, i.e. queue wait + prefill + decode);
// wall_ms is its calendar span (first enqueue -> last complete, which also
// includes inter-turn think gaps).
type programRec struct {
	Program      string  `json:"program"`
	NumRequests  int     `json:"num_requests"`
	E2EMs        float64 `json:"e2e_ms"`
	WallMs       float64 `json:"wall_ms"`
	MeanWaitMs   float64 `json:"mean_wait_ms"`
	SumServiceMs float64 `json:"sum_service_ms"`
}

func (s *sim) programRecords() []programRec {
	type acc struct {
		n                  int
		e2e, svc, wait     float64
		firstEnq, lastComp int64
	}
	m := map[string]*acc{}
	for _, r := range s.completed {
		a := m[r.tenant]
		if a == nil {
			a = &acc{firstEnq: r.enqueueUs, lastComp: r.completeUs}
			m[r.tenant] = a
		}
		a.n++
		a.e2e += float64(r.completeUs-r.enqueueUs) / 1000.0
		a.svc += float64(r.completeUs-r.dispatchUs) / 1000.0
		a.wait += float64(r.dispatchUs-r.enqueueUs) / 1000.0
		if r.enqueueUs < a.firstEnq {
			a.firstEnq = r.enqueueUs
		}
		if r.completeUs > a.lastComp {
			a.lastComp = r.completeUs
		}
	}
	progs := make([]string, 0, len(m))
	for p := range m {
		progs = append(progs, p)
	}
	sort.Strings(progs)
	recs := make([]programRec, 0, len(progs))
	for _, p := range progs {
		a := m[p]
		recs = append(recs, programRec{
			Program: p, NumRequests: a.n, E2EMs: a.e2e,
			WallMs: float64(a.lastComp-a.firstEnq) / 1000.0,
			MeanWaitMs: a.wait / float64(a.n), SumServiceMs: a.svc,
		})
	}
	return recs
}

// requestWaitsMs returns every completed request's flow-control queue wait (ms),
// i.e. enqueue -> flow-dispatch -- the wait Pick controls -- for a wait CDF.
func (s *sim) requestWaitsMs() []float64 {
	out := make([]float64, 0, len(s.completed))
	for _, r := range s.completed {
		out = append(out, float64(r.dispatchUs-r.enqueueUs)/1000.0)
	}
	return out
}

// ---- main -------------------------------------------------------------------

func main() {
	picker := flag.String("picker", "las", "pick policy: las|fcfs|sjf")
	seed := flag.Int64("seed", 1, "workload RNG seed")
	maxBatch := flag.Int("max-batch", 8, "max concurrent running requests per replica (continuous batch)")
	replicas := flag.Int("replicas", 1, "backend model-server replicas/pods; aggregate batch capacity = max-batch * replicas")
	concurrent := flag.Int("concurrent", 64, "closed-loop: concurrent active sessions (used when --session-rate=0)")
	sessionRate := flag.Float64("session-rate", 0, "open-loop: session arrivals/sec (Poisson); >0 disables the concurrency cap")
	sessionsPerTenant := flag.Int("sessions-per-tenant", 64, "sessions per tenant")
	turns := flag.Int("turns", 4, "turns per session")
	blockSize := flag.Int("block-size", 16, "KV tokens per block")
	totalBlocks := flag.Int("kv-blocks", 1024, "total KV blocks (lower = more KV pressure / admission stalls)")
	out := flag.String("out", "", "also write metrics JSON to this file")
	trace := flag.String("trace", "", "path to sessions.json from make_trace.py; empty = synthetic workload")
	profile := flag.String("profile", "qwen3-30b-a3b-4xh100", "roofline profile: qwen3-30b-a3b-4xh100|llama-3.1-70b-4xh100|llama-3.1-8b-h100")
	dumpPrograms := flag.String("dump-programs", "", "write per-program e2e records (JSON array) to this file (for CDF analysis)")
	dumpWaits := flag.String("dump-waits", "", "write every request's queue-wait ms (JSON array) to this file (for a wait CDF)")
	lightKV := flag.Bool("light-kv", false, "segment-derived KV reuse, no id materialization/hashing (for very long contexts / large corpora; assumes ample KV)")
	flag.Parse()

	rp, ok := profiles[*profile]
	if !ok {
		names := make([]string, 0, len(profiles))
		for n := range profiles {
			names = append(names, n)
		}
		sort.Strings(names)
		fmt.Fprintf(os.Stderr, "unknown profile %q (have: %v)\n", *profile, names)
		os.Exit(1)
	}

	if *replicas < 1 {
		fmt.Fprintln(os.Stderr, "replicas must be >= 1")
		os.Exit(1)
	}
	s := &sim{
		picker: *picker, maxBatch: *maxBatch, concurrent: *concurrent, replicas: *replicas, blockSize: *blockSize,
		sessionRate: *sessionRate, seed: *seed,
		ctx:   context.Background(),
		rp:    rp, // FLOPs/bandwidth roofline (uncalibrated; relative rankings)
		light: *lightKV,
	}
	// KV capacity is aggregate across replicas (each pod has its own cache).
	s.kv = newKVCache(*totalBlocks*(*replicas), *blockSize)

	if *picker == "las" {
		cfg := `{"strategy":"las","lasWeightService":0.8,"lasWeightHeadWait":0.2,"lasDecayFactor":0.99997,"lasHalfLifeSeconds":0}`
		pl, err := programaware.ProgramAwarePluginFactory("sim", json.NewDecoder(strings.NewReader(cfg)), nil)
		if err != nil {
			fmt.Fprintln(os.Stderr, "factory error:", err)
			os.Exit(1)
		}
		programaware.SetNowFunc(simNow)
		s.fp = pl.(flowcontrol.FairnessPolicy)
		s.pre = pl.(fwkrc.PreRequest)
		s.rb = pl.(fwkrc.ResponseBodyProcessor)
	}

	simNowMicros = 0
	var sessions []*simSession
	if *trace != "" {
		sessions = loadTrace(*trace, *seed, *lightKV)
	} else {
		sessions = genSessions(*seed, 2, *sessionsPerTenant, *turns, 64, 64, 32, 10000)
	}
	s.run(sessions)
	m := s.metrics(*seed)

	b, _ := json.MarshalIndent(m, "", "  ")
	fmt.Println(string(b))
	if *out != "" {
		if err := os.WriteFile(*out, b, 0o644); err != nil {
			fmt.Fprintln(os.Stderr, "write out error:", err)
			os.Exit(1)
		}
	}
	if *dumpPrograms != "" {
		pb, _ := json.MarshalIndent(s.programRecords(), "", "  ")
		if err := os.WriteFile(*dumpPrograms, pb, 0o644); err != nil {
			fmt.Fprintln(os.Stderr, "write dump-programs error:", err)
			os.Exit(1)
		}
	}
	if *dumpWaits != "" {
		wb, _ := json.Marshal(s.requestWaitsMs())
		if err := os.WriteFile(*dumpWaits, wb, 0o644); err != nil {
			fmt.Fprintln(os.Stderr, "write dump-waits error:", err)
			os.Exit(1)
		}
	}
}

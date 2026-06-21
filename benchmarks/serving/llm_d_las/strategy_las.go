package programaware

import (
	"math"
	"sort"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkrc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requestcontrol"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// Output tokens are weighted ~2x input tokens to reflect their relative cost.
const (
	weightInputToken  = 1
	weightOutputToken = 2
)

type lasState struct {
	mu              sync.Mutex
	attainedService float64
	// decayAnchor is the wall-clock anchor for time-based decay; updated on AddService and Decay.
	decayAnchor time.Time
}

func (s *lasState) Service() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.attainedService
}

func (s *lasState) AddService(cost float64) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.attainedService += cost
	s.decayAnchor = nowFunc()
	return s.attainedService
}

// Decay applies time-based decay when halfLifeSeconds > 0; otherwise it
// applies factor once per call.
func (s *lasState) Decay(now time.Time, halfLifeSeconds, factor float64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if halfLifeSeconds > 0 {
		if s.decayAnchor.IsZero() {
			s.decayAnchor = now
			return
		}
		elapsed := now.Sub(s.decayAnchor).Seconds()
		if elapsed <= 0 {
			return
		}
		s.attainedService *= math.Pow(0.5, elapsed/halfLifeSeconds)
		s.decayAnchor = now
		return
	}
	s.attainedService *= factor
}

var attainedServiceTokens = prometheus.NewGaugeVec(
	prometheus.GaugeOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "program_aware_attained_service_tokens",
		Help:      metricsutil.HelpMsgWithStability("Time-decayed attained service (weighted tokens consumed) per program.", compbasemetrics.ALPHA),
	},
	[]string{"program_id"},
)

var _ Strategy = &LASStrategy{}

type LASStrategy struct {
	weightService   float64
	weightHeadWait  float64
	decayFactor     float64
	halfLifeSeconds float64

	state sync.Map // key: program ID (string), value: *lasState

	// evolveState is free scratch space the EVOLVED block may use to invent and
	// persist ANY new state across Pick calls (per-program history, EWMAs,
	// counters, last-seen timestamps, ...). It is a FIXED field (so the single
	// EVOLVE-BLOCK can stay where adaevolve expects it), but untouched by the seed
	// and the fixed hooks, so using it cannot break the OnCompleted(100,50)=>200
	// oracle or any signature. The evolved block decides what to store (any type).
	evolveState sync.Map
}

func (s *LASStrategy) getOrCreateState(id string) *lasState {
	if a, ok := s.state.Load(id); ok {
		if st, ok := a.(*lasState); ok {
			return st
		}
	}
	fresh := &lasState{}
	actual, _ := s.state.LoadOrStore(id, fresh)
	if st, ok := actual.(*lasState); ok {
		return st
	}
	s.state.Store(id, fresh)
	return fresh
}

func (s *LASStrategy) Name() string { return "las" }

func (s *LASStrategy) Pick(_ int, queues map[string]QueueInfo) flowcontrol.FlowQueueAccessor {
	type entry struct {
		service    float64
		headWaitMs float64
	}

	entries := make(map[string]entry)
	minService, maxService := 0.0, 0.0
	minWait, maxWait := 0.0, 0.0
	first := true
	now := nowFunc()

	for id, qi := range queues {
		if qi.Metrics == nil {
			continue
		}

		st := s.getOrCreateState(id)

		if qi.Len == 0 {
			// Skip decay while a request is in flight to preserve the
			// upcoming OnCompleted accumulation.
			if qi.Metrics.InFlight() == 0 {
				st.Decay(now, s.halfLifeSeconds, s.decayFactor)
			}
			continue
		}

		service := st.Service()
		var headWaitMs float64
		if head := qi.Queue.PeekHead(); head != nil {
			headWaitMs = float64(nowFunc().Sub(head.EnqueueTime()).Milliseconds())
		}

		entries[id] = entry{service: service, headWaitMs: headWaitMs}

		if first {
			minService, maxService = service, service
			minWait, maxWait = headWaitMs, headWaitMs
			first = false
		} else {
			minService = min(minService, service)
			maxService = max(maxService, service)
			minWait = min(minWait, headWaitMs)
			maxWait = max(maxWait, headWaitMs)
		}
	}

	if len(entries) == 0 {
		return nil
	}

	// The SINGLE evolve block. It fills `scores` (the data gathering above and the
	// deterministic arg-max below are FIXED). It is NOT limited to reweighting
	// service/head-wait -- it may define local helper closures, derive ANY new
	// feature from the raw queues/metrics, and persist invented state in
	// s.evolveState across Pick calls. Available to it:
	//   entries[id]                 {service (attained), headWaitMs} per candidate
	//   minService/maxService, minWait/maxWait   ranges for normalization
	//   queues[id]                  RAW QueueInfo: Len, Queue.PeekHead().EnqueueTime(),
	//                               Metrics (InFlight/AverageWaitTime/DispatchedCount/
	//                               LastCompletionTime) -- derive ANY feature
	//   s.state / s.evolveState     per-program LAS state / invented scratch state
	//   now                         current time (clock seam)
	// Contract: put a float in scores[id] for every id in `entries`.
	scores := make(map[string]float64, len(entries))
	// EVOLVE-BLOCK-START
	for id, e := range entries {
		// Invert service: lower attained service → higher score.
		normService := 1 - rangeNormalize(e.service, minService, maxService)
		normWait := rangeNormalize(e.headWaitMs, minWait, maxWait)
		scores[id] = s.weightService*normService + s.weightHeadWait*normWait
	}
	// EVOLVE-BLOCK-END

	// Deterministic arg-max over sorted ids (Go map order is randomized).
	ids := make([]string, 0, len(scores))
	for id := range scores {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	var best flowcontrol.FlowQueueAccessor
	bestScore := math.Inf(-1)
	for _, id := range ids {
		if scores[id] > bestScore {
			bestScore = scores[id]
			best = queues[id].Queue
		}
	}

	return best
}

func (s *LASStrategy) OnPreRequest(_ *ProgramMetrics, _ *fwksched.InferenceRequest) {}

func (s *LASStrategy) OnCompleted(_ *ProgramMetrics, request *fwksched.InferenceRequest, response *fwkrc.Response) {
	if request == nil || response == nil {
		return
	}
	promptTokens := int64(response.Usage.PromptTokens)
	completionTokens := int64(response.Usage.CompletionTokens)
	cost := float64(weightInputToken*promptTokens + weightOutputToken*completionTokens)
	id := programIDFor(request)
	service := s.getOrCreateState(id).AddService(cost)
	attainedServiceTokens.WithLabelValues(id).Set(service)
}

func (s *LASStrategy) EvictProgram(id string) {
	s.state.Delete(id)
	attainedServiceTokens.DeleteLabelValues(id)
}

func (s *LASStrategy) Collectors() []prometheus.Collector {
	return []prometheus.Collector{attainedServiceTokens}
}

package main

import "testing"

// The roofline is uncalibrated, so these tests assert PHYSICAL SANITY and
// RELATIVE ORDERING (the properties that matter for ranking Pick policies),
// not exact calibrated latencies.

// TestRooflineDecodePlausibleAndMemoryBound: a single-stream decode step for
// Llama-3.1-8B on one H100 is dominated by reading the ~10 GB of weights from
// 3.35 TB/s HBM (~3 ms). It must land in a single-digit-ms ballpark, and adding
// a second concurrent decode must grow the step only marginally (weights are
// loaded once and amortized) -- the signature of a memory-bound regime.
func TestRooflineDecodePlausibleAndMemoryBound(t *testing.T) {
	p := profiles["llama-3.1-8b-h100"]
	one := p.stepUs(nil, []decodeReq{{progress: 1024}})
	if one < 1000 || one > 15000 {
		t.Errorf("8B decode step (batch 1) = %d us, expected ~1-15 ms (memory-bound)", one)
	}
	two := p.stepUs(nil, []decodeReq{{progress: 1024}, {progress: 1024}})
	if float64(two) > 1.5*float64(one) {
		t.Errorf("decode not memory-bound: batch-2 step %d > 1.5x batch-1 step %d (weights should amortize)", two, one)
	}
	if two < one {
		t.Errorf("batch-2 step %d should be >= batch-1 step %d", two, one)
	}
}

// TestRooflinePrefillComputeScales: prefill is compute-bound (large GEMMs), so a
// step over 4x the tokens should take well over 2x the time (compute grows ~with
// tokens, and at large token counts compute dominates the single crossover).
func TestRooflinePrefillComputeScales(t *testing.T) {
	p := profiles["llama-3.1-8b-h100"]
	small := p.stepUs([]prefillReq{{progress: 0, newTokens: 256}}, nil)
	big := p.stepUs([]prefillReq{{progress: 0, newTokens: 1024}}, nil)
	if small <= 0 || big <= 0 {
		t.Fatalf("prefill steps must be positive: small=%d big=%d", small, big)
	}
	if float64(big) <= 2.0*float64(small) {
		t.Errorf("prefill should scale with tokens (compute-bound): 1024-tok %d vs 256-tok %d", big, small)
	}
}

// TestRooflineKVReuseReducesPrefill: serving fewer NEW prefill tokens (because a
// prefix was a KV-cache hit) must be cheaper than prefilling the whole prompt,
// even though the cached prefix adds some KV-read traffic.
func TestRooflineKVReuseReducesPrefill(t *testing.T) {
	p := profiles["qwen3-30b-a3b-4xh100"]
	full := p.stepUs([]prefillReq{{progress: 0, newTokens: 576}}, nil)     // cold
	reused := p.stepUs([]prefillReq{{progress: 512, newTokens: 64}}, nil)  // 512 cached
	if reused >= full {
		t.Errorf("KV reuse should cut prefill: 64-new(512-cached)=%d not < cold-576=%d", reused, full)
	}
}

// TestRooflineMoECheaperThanDense: Qwen3-30B-A3B activates only ~3B params per
// token (8 of 128 experts), so its decode step must be much cheaper than dense
// Llama-3.1-70B at the same TP -- the whole economic point of MoE.
func TestRooflineMoECheaperThanDense(t *testing.T) {
	moe := profiles["qwen3-30b-a3b-4xh100"]
	dense := profiles["llama-3.1-70b-4xh100"]
	moeDecode := moe.stepUs(nil, []decodeReq{{progress: 1024}})
	denseDecode := dense.stepUs(nil, []decodeReq{{progress: 1024}})
	if moeDecode >= denseDecode {
		t.Errorf("MoE decode (%d us) should be cheaper than dense-70B decode (%d us)", moeDecode, denseDecode)
	}
}

// TestRooflineHeadDimOverride: Qwen3 decouples head_dim (128) from hidden/heads
// (2048/32=64). The override must take effect -- KV bytes per token scale with the
// real head dim, so dropping the override (head=64) roughly halves KV traffic and
// changes the decode step. This guards the generalization that makes Qwen3 correct.
func TestRooflineHeadDimOverride(t *testing.T) {
	if got := qwen3_30b_a3b.headDimEff(); got != 128 {
		t.Fatalf("expected explicit head_dim 128, got %v", got)
	}
	derived := llama31_70b.headDimEff() // 8192/64 = 128, matches explicit
	if derived != 128 {
		t.Errorf("Llama-70B head dim should derive to 128, got %v", derived)
	}
}

// TestRooflineEmptyStep: a step with no requests costs nothing.
func TestRooflineEmptyStep(t *testing.T) {
	if got := profiles["llama-3.1-8b-h100"].stepUs(nil, nil); got != 0 {
		t.Errorf("empty step should be 0 us, got %d", got)
	}
}

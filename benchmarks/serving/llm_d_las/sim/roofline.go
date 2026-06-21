package main

// FLOPs/bandwidth roofline step-time model, reimplemented (not vendored) from
// BLIS inference-sim/sim/latency/roofline.go so it is decoupled from BLIS's
// internal sim/ packages. Credit: BLIS (Apache-2.0).
//
// Per forward-pass step time = max(compute_time, memory_time):
//   compute_time = transformer FLOPs / (peakFLOPs * MFU) / TP   (phase-specific MFU)
//   memory_time  = (weights_once + dynamic KV/activation bytes) / peak_BW / TP
// FP8 weights use the FP8 compute rate when the GPU has native FP8 tensor cores.
// MoE weight bandwidth loads only the expected unique experts per step (nEff).
//
// Uncalibrated (published H100 coefficients) -> results are RELATIVE rankings of
// Pick policies on identical token streams, not absolute latencies.
//
// One deliberate generalization beyond BLIS: an explicit HeadDim. BLIS derives
// head dim = hidden/heads (true for Llama), but some models decouple it
// (Qwen3-30B-A3B: head_dim=128 != 2048/32). HeadDim defaults to hidden/heads, so
// this reduces EXACTLY to BLIS for standard-attention models.

import "math"

// ---- profiles ---------------------------------------------------------------

type modelProfile struct {
	name                string
	numLayers           int
	hiddenDim           int
	numHeads            int
	numKVHeads          int
	headDim             int // 0 => hiddenDim/numHeads
	intermediateDim     int // dense FFN dim
	numLocalExperts     int // 0/<2 => dense
	numExpertsPerTok    int
	moeExpertFFNDim     int     // per-expert FFN dim (0 => intermediateDim)
	bytesPerParam       float64 // compute/KV/activation dtype bytes
	weightBytesPerParam float64 // 0 => bytesPerParam (quantized weights)
}

func (m modelProfile) isMoE() bool { return m.numLocalExperts >= 2 }

func (m modelProfile) headDimEff() float64 {
	if m.headDim > 0 {
		return float64(m.headDim)
	}
	return float64(m.hiddenDim) / float64(m.numHeads)
}

func (m modelProfile) effWeightBytes() float64 {
	if m.weightBytesPerParam > 0 {
		return m.weightBytesPerParam
	}
	return m.bytesPerParam
}

type hwProfile struct {
	name       string
	tflopsPeak float64 // BF16/FP16 TFLOP/s
	tflopsFP8  float64 // FP8 TFLOP/s (0 = no native FP8)
	bwPeakTBs  float64 // HBM TB/s
	mfuPrefill float64
	mfuDecode  float64
}

type rooflineProfile struct {
	name  string
	model modelProfile
	hw    hwProfile
	tp    int // tensor-parallel GPUs
}

// H100 SXM, BLIS-calibrated (inference-sim hardware_config.json, Discussion #589).
var h100 = hwProfile{
	name: "H100", tflopsPeak: 989.5, tflopsFP8: 1979.0, bwPeakTBs: 3.35,
	mfuPrefill: 0.45, mfuDecode: 0.30,
}

// Model architectures from the pinned BLIS model_configs (exact config.json),
// except Llama-3.1-8B which uses its canonical HF arch.
var (
	qwen3_30b_a3b = modelProfile{ // Qwen3MoeForCausalLM (uniform MoE, all layers sparse)
		name: "Qwen3-30B-A3B", numLayers: 48, hiddenDim: 2048, numHeads: 32, numKVHeads: 4,
		headDim: 128, intermediateDim: 6144, numLocalExperts: 128, numExpertsPerTok: 8,
		moeExpertFFNDim: 768, bytesPerParam: 2,
	}
	llama31_70b = modelProfile{ // dense
		name: "Llama-3.1-70B", numLayers: 80, hiddenDim: 8192, numHeads: 64, numKVHeads: 8,
		headDim: 128, intermediateDim: 28672, bytesPerParam: 2,
	}
	llama31_8b = modelProfile{ // dense (canonical Llama-3.1-8B arch)
		name: "Llama-3.1-8B", numLayers: 32, hiddenDim: 4096, numHeads: 32, numKVHeads: 8,
		headDim: 128, intermediateDim: 14336, bytesPerParam: 2,
	}
)

var profiles = map[string]rooflineProfile{
	"qwen3-30b-a3b-4xh100": {name: "qwen3-30b-a3b-4xh100", model: qwen3_30b_a3b, hw: h100, tp: 4},
	"llama-3.1-70b-4xh100": {name: "llama-3.1-70b-4xh100", model: llama31_70b, hw: h100, tp: 4},
	"llama-3.1-8b-h100":    {name: "llama-3.1-8b-h100", model: llama31_8b, hw: h100, tp: 1},
}

// ---- roofline math ----------------------------------------------------------

type prefillReq struct {
	progress  int64 // sequence length already in KV before these tokens
	newTokens int
}
type decodeReq struct {
	progress int64 // current sequence length
}

// flops returns (gemmOps, sramOps) for processing newTokens at the given context
// length. Generalized over HeadDim: attnDim = numHeads*headDim (= hidden for
// standard attention), so q/o projections use attnDim rather than assuming
// hidden = numHeads*headDim.
func (p rooflineProfile) flops(seqLen, newTokens int64, includeAttn, includeMLP bool) (gemm, sram float64) {
	m := p.model
	dModel := float64(m.hiddenDim)
	nLayers := float64(m.numLayers)
	nHeads := float64(m.numHeads)
	nKV := float64(m.numKVHeads)
	if nKV == 0 {
		nKV = nHeads
	}
	dHead := m.headDimEff()
	attnDim := nHeads * dHead
	dKV := nKV * dHead
	dFF := 4.0 * dModel
	if m.intermediateDim > 0 {
		dFF = float64(m.intermediateDim)
	}
	seq := float64(seqLen)
	newT := float64(newTokens)

	if includeAttn {
		qkv := 2 * newT * (dModel*attnDim + 2*dModel*dKV) // q + k + v projections
		proj := 2 * newT * attnDim * dModel               // output projection
		gemm = (qkv + proj) * nLayers

		eff := seq
		if newT > 1 {
			eff = seq + (newT-1)/2.0
		}
		attnGemm := 4 * nHeads * newT * eff * dHead // QK^T + AV (FlashAttention)
		rope := 2 * newT * dModel
		vec := 5*nHeads*newT*eff + rope // softmax/mask/RoPE
		gemm += attnGemm * nLayers
		sram = vec * nLayers
	}

	if includeMLP {
		const nMat = 2.0 // up+down (SwiGLU convention; intermediate already scaled)
		if m.isMoE() {
			dFFMoE := dFF
			if m.moeExpertFFNDim > 0 {
				dFFMoE = float64(m.moeExpertFFNDim)
			}
			gemm += 2 * newT * (nMat * dModel * dFFMoE) * float64(m.numExpertsPerTok) * nLayers
		} else {
			gemm += 2 * newT * (nMat * dModel * dFF) * nLayers
		}
	}
	return gemm, sram
}

// memBytes returns (weightBytes, dynamicBytes). dynamicBytes covers KV growth +
// past-KV reads (when includeKV) plus token activations. weightBytes models MoE
// expert loading via nEff (only the expected unique experts are read per step).
func (p rooflineProfile) memBytes(seqLen, newTokens int64, includeKV bool) (weights, dynamic float64) {
	m := p.model
	dModel := float64(m.hiddenDim)
	nLayers := float64(m.numLayers)
	nHeads := float64(m.numHeads)
	nKV := float64(m.numKVHeads)
	if nKV == 0 {
		nKV = nHeads
	}
	dHead := m.headDimEff()
	attnDim := nHeads * dHead
	dKV := nKV * dHead
	dFF := 4.0 * dModel
	if m.intermediateDim > 0 {
		dFF = float64(m.intermediateDim)
	}
	seq := float64(seqLen)
	newT := float64(newTokens)

	attnWeightsPerLayer := dModel*(attnDim+2*dKV) + attnDim*dModel // qkv + o
	const nMat = 2.0
	var mlpWeights float64
	if m.isMoE() {
		dFFMoE := dFF
		if m.moeExpertFFNDim > 0 {
			dFFMoE = float64(m.moeExpertFFNDim)
		}
		perLayer := nMat * dModel * dFFMoE
		// nEff = N*(1 - ((N-k)/N)^B): expected unique experts loaded by B tokens.
		N := float64(m.numLocalExperts)
		k := float64(m.numExpertsPerTok)
		nEff := N * (1.0 - math.Pow((N-k)/N, newT))
		mlpWeights = perLayer * nEff * nLayers
	} else {
		mlpWeights = nMat * dModel * dFF * nLayers
	}
	weights = (attnWeightsPerLayer*nLayers + mlpWeights) * m.effWeightBytes()

	if includeKV {
		kvPerTok := 2 * nLayers * nKV * dHead * m.bytesPerParam
		dynamic += kvPerTok * newT // write new tokens
		dynamic += kvPerTok * seq  // read past history
	}
	dynamic += nLayers * dModel * m.bytesPerParam * newT // activations
	return weights, dynamic
}

// stepUs estimates the latency (microseconds) of one forward-pass step over the
// given prefill + decode requests (single roofline crossover, weights loaded once).
func (p rooflineProfile) stepUs(prefills []prefillReq, decodes []decodeReq) int64 {
	if len(prefills) == 0 && len(decodes) == 0 {
		return 0
	}
	tp := float64(p.tp)
	if tp < 1 {
		tp = 1
	}
	peakFlops := p.hw.tflopsPeak * 1e12
	if p.model.effWeightBytes() == 1.0 && p.hw.tflopsFP8 > 0 {
		peakFlops = p.hw.tflopsFP8 * 1e12
	}
	peakBW := p.hw.bwPeakTBs * 1e12

	var computeS, dynBytes float64
	var totalNewTokens int64
	for _, r := range prefills {
		g, s := p.flops(r.progress, int64(r.newTokens), true, true)
		computeS += (g + s) / tp / (peakFlops * p.hw.mfuPrefill)
		_, dyn := p.memBytes(r.progress, int64(r.newTokens), true)
		dynBytes += dyn / tp
		totalNewTokens += int64(r.newTokens)
	}
	for _, r := range decodes {
		g, s := p.flops(r.progress, 1, true, true)
		computeS += (g + s) / tp / (peakFlops * p.hw.mfuDecode)
		_, dyn := p.memBytes(r.progress, 1, true)
		dynBytes += dyn / tp
		totalNewTokens++
	}
	// Weights are read once per step; for MoE nEff depends on the whole batch.
	w, _ := p.memBytes(0, totalNewTokens, false)
	memoryS := (w/tp + dynBytes) / peakBW

	us := math.Max(computeS, memoryS) * 1e6
	if us < 0 || math.IsNaN(us) || math.IsInf(us, 0) {
		return 0
	}
	return int64(us)
}

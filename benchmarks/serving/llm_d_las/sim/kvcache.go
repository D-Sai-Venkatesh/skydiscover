package main

// Paged KV cache modeled on BLIS (inference-sim/sim/kv/cache.go) and vLLM v1:
// fixed-size blocks, an LRU free list, hierarchical prefix-hash caching, and
// check-then-act allocation. Reimplemented (not vendored) so it is decoupled
// from BLIS's internal sim.Request/hash/util packages. Credit: BLIS / vLLM.
//
// M2 scope: prefill allocation with prefix reuse + LRU eviction + release.
// Decode-time incremental growth and GPU+CPU tiering are later refinements.

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
)

type kvBlock struct {
	id       int
	refCount int
	inUse    bool
	hash     string // prefix hash once full; "" otherwise
	nTokens  int    // tokens stored; full when == blockSize
	prev     *kvBlock
	next     *kvBlock // LRU free-list links
}

type kvCache struct {
	total     int
	blockSize int
	blocks    []*kvBlock
	reqMap    map[string][]int // reqID -> owned block ids
	hashIndex map[string]int   // prefix hash -> block id
	freeHead  *kvBlock
	freeTail  *kvBlock
	freeCnt   int
	hits      int
	misses    int
}

func newKVCache(total, blockSize int) *kvCache {
	c := &kvCache{
		total: total, blockSize: blockSize,
		blocks:    make([]*kvBlock, total),
		reqMap:    map[string][]int{},
		hashIndex: map[string]int{},
	}
	for i := 0; i < total; i++ {
		b := &kvBlock{id: i}
		c.blocks[i] = b
		c.appendFree(b)
	}
	return c
}

func (c *kvCache) appendFree(b *kvBlock) {
	c.freeCnt++
	b.next = nil
	if c.freeTail != nil {
		c.freeTail.next = b
		b.prev = c.freeTail
		c.freeTail = b
	} else {
		c.freeHead, c.freeTail = b, b
		b.prev = nil
	}
}

func (c *kvCache) removeFree(b *kvBlock) {
	c.freeCnt--
	if b.prev != nil {
		b.prev.next = b.next
	} else {
		c.freeHead = b.next
	}
	if b.next != nil {
		b.next.prev = b.prev
	} else {
		c.freeTail = b.prev
	}
	b.prev, b.next = nil, nil
}

// popFree evicts the LRU (head) block. Its hash is preserved (lazy deletion):
// cleared only when the block is refilled, so a preempted request could still
// find its cached prefix until then.
func (c *kvCache) popFree() *kvBlock {
	h := c.freeHead
	if h == nil {
		return nil
	}
	c.removeFree(h)
	h.nTokens = 0
	return h
}

func hashBlock(prev string, tokens []int) string {
	h := sha256.New()
	h.Write([]byte(prev))
	var buf [8]byte
	for _, t := range tokens {
		binary.LittleEndian.PutUint64(buf[:], uint64(t))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

// cachedPrefix returns the block ids for the longest cached, contiguous,
// block-aligned prefix of tokens (hierarchical hash chain, break on first miss).
func (c *kvCache) cachedPrefix(tokens []int) []int {
	n := len(tokens) / c.blockSize
	prev := ""
	ids := make([]int, 0, n)
	for i := 0; i < n; i++ {
		h := hashBlock(prev, tokens[i*c.blockSize:(i+1)*c.blockSize])
		id, ok := c.hashIndex[h]
		if !ok {
			break
		}
		ids = append(ids, id)
		prev = h
	}
	return ids
}

// allocatePrefill claims the cached prefix and allocates fresh blocks for the
// rest of tokens. Check-then-act: returns (covered, true) on success or
// (0, false) without mutation if there aren't enough free blocks. covered is
// the number of prompt tokens served from cache (prefill work that is skipped).
func (c *kvCache) allocatePrefill(reqID string, tokens []int) (covered int, ok bool) {
	cached := c.cachedPrefix(tokens)
	covered = len(cached) * c.blockSize
	remaining := len(tokens) - covered
	newBlocks := 0
	if remaining > 0 {
		newBlocks = (remaining + c.blockSize - 1) / c.blockSize
	}
	cachedFromFree := 0
	for _, id := range cached {
		if !c.blocks[id].inUse {
			cachedFromFree++
		}
	}
	if newBlocks+cachedFromFree > c.freeCnt {
		return 0, false
	}

	prev := ""
	for _, id := range cached {
		b := c.blocks[id]
		b.refCount++
		if !b.inUse {
			b.inUse = true
			c.removeFree(b)
		}
		c.hits++
		c.reqMap[reqID] = append(c.reqMap[reqID], id)
		prev = b.hash
	}
	for pos := covered; pos < len(tokens); {
		b := c.popFree()
		if b == nil { // unreachable after the pre-check
			return 0, false
		}
		if b.hash != "" {
			delete(c.hashIndex, b.hash)
			b.hash = ""
		}
		end := pos + c.blockSize
		if end > len(tokens) {
			end = len(tokens)
		}
		b.nTokens = end - pos
		b.refCount = 1
		b.inUse = true
		c.misses++
		if b.nTokens == c.blockSize {
			h := hashBlock(prev, tokens[pos:end])
			b.hash = h
			c.hashIndex[h] = b.id
			prev = h
		}
		c.reqMap[reqID] = append(c.reqMap[reqID], b.id)
		pos = end
	}
	return covered, true
}

// reserveBlocks allocates n additional bare blocks for a request (e.g. to model
// the decode KV footprint). Returns false without mutation if insufficient.
func (c *kvCache) reserveBlocks(reqID string, n int) bool {
	if n <= 0 {
		return true
	}
	if n > c.freeCnt {
		return false
	}
	for i := 0; i < n; i++ {
		b := c.popFree()
		if b.hash != "" {
			delete(c.hashIndex, b.hash)
			b.hash = ""
		}
		b.nTokens = c.blockSize
		b.refCount = 1
		b.inUse = true
		c.misses++
		c.reqMap[reqID] = append(c.reqMap[reqID], b.id)
	}
	return true
}

// release returns a request's blocks to the free list in reverse order so the
// more broadly reusable earlier prefix blocks are evicted last (vLLM parity).
func (c *kvCache) release(reqID string) {
	ids := c.reqMap[reqID]
	delete(c.reqMap, reqID)
	for i := len(ids) - 1; i >= 0; i-- {
		b := c.blocks[ids[i]]
		b.refCount--
		if b.refCount == 0 {
			b.inUse = false
			c.appendFree(b)
		}
	}
}

func (c *kvCache) usedBlocks() int { return c.total - c.freeCnt }

// utilization is the fraction of KV blocks in use (the saturation detector's
// KVCacheUsagePercent signal).
func (c *kvCache) utilization() float64 {
	if c.total == 0 {
		return 0
	}
	return float64(c.usedBlocks()) / float64(c.total)
}

func (c *kvCache) hitRate() float64 {
	t := c.hits + c.misses
	if t == 0 {
		return 0
	}
	return float64(c.hits) / float64(t)
}

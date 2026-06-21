package main

import "testing"

func seq(start, n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = start + i
	}
	return s
}

func TestKVCache_AllocHitEvictRelease(t *testing.T) {
	c := newKVCache(8, 4) // 8 blocks, 4 tokens/block
	A := seq(100, 8)      // 2 full blocks

	// fresh prefill -> all misses
	if cov, ok := c.allocatePrefill("r1", A); !ok || cov != 0 {
		t.Fatalf("r1 prefill: ok=%v covered=%d, want ok,0", ok, cov)
	}
	if c.hits != 0 || c.misses != 2 {
		t.Fatalf("after r1: hits=%d misses=%d, want 0,2", c.hits, c.misses)
	}
	if c.usedBlocks() != 2 {
		t.Fatalf("used=%d, want 2", c.usedBlocks())
	}

	// same prefix -> full cache hit, shared blocks (no new used)
	if cov, ok := c.allocatePrefill("r2", A); !ok || cov != 8 {
		t.Fatalf("r2 prefill: ok=%v covered=%d, want ok,8", ok, cov)
	}
	if c.hits != 2 {
		t.Fatalf("r2 hits=%d, want 2", c.hits)
	}
	if c.usedBlocks() != 2 {
		t.Fatalf("used=%d, want 2 (shared via refcount)", c.usedBlocks())
	}

	// release both -> all free; hashes preserved (reuse-after-free)
	c.release("r1")
	c.release("r2")
	if c.usedBlocks() != 0 {
		t.Fatalf("used=%d, want 0 after release", c.usedBlocks())
	}
	if got := len(c.cachedPrefix(A)); got != 2 {
		t.Fatalf("cachedPrefix(A) after free=%d, want 2 (preserved)", got)
	}

	// capacity guard: 9 blocks > 8, reject without mutation
	if _, ok := c.allocatePrefill("rBig", seq(0, 9*4)); ok {
		t.Fatalf("expected capacity rejection for 9-block request")
	}
	if c.usedBlocks() != 0 {
		t.Fatalf("rejected alloc mutated state: used=%d, want 0", c.usedBlocks())
	}

	// eviction: fill all 8 blocks with fresh prefixes; the freed A-blocks (at the
	// LRU tail) get reused and their stale hashes cleared.
	if _, ok := c.allocatePrefill("e1", seq(200, 16)); !ok {
		t.Fatal("e1 alloc failed")
	}
	if _, ok := c.allocatePrefill("e2", seq(300, 16)); !ok {
		t.Fatal("e2 alloc failed")
	}
	if c.usedBlocks() != 8 {
		t.Fatalf("used=%d, want 8 (full)", c.usedBlocks())
	}
	if got := len(c.cachedPrefix(A)); got != 0 {
		t.Fatalf("cachedPrefix(A) after eviction=%d, want 0 (stale hashes cleared)", got)
	}
}

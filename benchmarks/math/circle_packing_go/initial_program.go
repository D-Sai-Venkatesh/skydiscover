// Constructor-based circle packing for n=26 circles.
// Go port of benchmarks/math/circle_packing/initial_program.py.
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
)

const N = 26

// EVOLVE-BLOCK-START

// constructPacking returns a specific arrangement of N circles in the unit
// square that attempts to maximize the sum of their radii.
//
// Returns:
//
//	centers: [N][2]float64 of (x, y) coordinates
//	radii:   [N]float64 of per-circle radii
//	sumRadii: total of radii
func constructPacking() ([N][2]float64, [N]float64, float64) {
	var centers [N][2]float64

	// Place circles in a structured pattern.
	// This is a simple seed pattern; evolution will improve it.

	// First, place a large circle in the center.
	centers[0] = [2]float64{0.5, 0.5}

	// Place 8 circles around it in a ring.
	for i := 0; i < 8; i++ {
		angle := 2 * math.Pi * float64(i) / 8.0
		centers[i+1] = [2]float64{
			0.5 + 0.3*math.Cos(angle),
			0.5 + 0.3*math.Sin(angle),
		}
	}

	// Place 16 more circles in an outer ring.
	for i := 0; i < 16; i++ {
		angle := 2 * math.Pi * float64(i) / 16.0
		centers[i+9] = [2]float64{
			0.5 + 0.7*math.Cos(angle),
			0.5 + 0.7*math.Sin(angle),
		}
	}

	// Clip to ensure everything is inside the unit square.
	for i := 0; i < N; i++ {
		if centers[i][0] < 0.01 {
			centers[i][0] = 0.01
		} else if centers[i][0] > 0.99 {
			centers[i][0] = 0.99
		}
		if centers[i][1] < 0.01 {
			centers[i][1] = 0.01
		} else if centers[i][1] > 0.99 {
			centers[i][1] = 0.99
		}
	}

	radii := computeMaxRadii(centers)

	sum := 0.0
	for _, r := range radii {
		sum += r
	}
	return centers, radii, sum
}

// computeMaxRadii returns the maximum non-overlapping radii for the given
// centers, also constrained to lie within the unit square.
func computeMaxRadii(centers [N][2]float64) [N]float64 {
	var radii [N]float64
	for i := 0; i < N; i++ {
		radii[i] = 1.0
	}

	// First, limit by distance to square borders.
	for i := 0; i < N; i++ {
		x, y := centers[i][0], centers[i][1]
		minBorder := x
		if y < minBorder {
			minBorder = y
		}
		if 1-x < minBorder {
			minBorder = 1 - x
		}
		if 1-y < minBorder {
			minBorder = 1 - y
		}
		radii[i] = minBorder
	}

	// Then limit by distance to other circles. For each pair whose centers
	// are at distance d, the sum of their radii is bounded by d.
	for i := 0; i < N; i++ {
		for j := i + 1; j < N; j++ {
			dx := centers[i][0] - centers[j][0]
			dy := centers[i][1] - centers[j][1]
			dist := math.Sqrt(dx*dx + dy*dy)
			if radii[i]+radii[j] > dist {
				scale := dist / (radii[i] + radii[j])
				radii[i] *= scale
				radii[j] *= scale
			}
		}
	}

	return radii
}

// EVOLVE-BLOCK-END

// runPacking is the fixed entry point that wraps the evolved constructor.
func runPacking() ([N][2]float64, [N]float64, float64) {
	return constructPacking()
}

func main() {
	centers, radii, sumRadii := runPacking()

	out := map[string]interface{}{
		"centers":   centers,
		"radii":     radii,
		"sum_radii": sumRadii,
	}
	enc := json.NewEncoder(os.Stdout)
	if err := enc.Encode(out); err != nil {
		fmt.Fprintf(os.Stderr, "encode error: %v\n", err)
		os.Exit(1)
	}
}

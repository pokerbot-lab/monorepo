package lab

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"slices"

	poker "github.com/pokerbot-lab/poker-core/game"
)

type RegretCohort struct {
	PolicyID string `json:"policy_id,omitempty"`
	Roots    int    `json:"roots"`
	Shards   int    `json:"shards"`
}

type RegretAffinityLayout struct {
	RootOrderSHA256 string         `json:"root_order_sha256"`
	Cohorts         []RegretCohort `json:"cohorts"`
}

// Group on the first archived opponent clockwise from the focal seat. Mixed
// tables with both archived policies can therefore join either cohort without
// changing any seat or seed. Tables with no archive go in the final cohort.
func cohortPolicy(root rootPlan) string {
	for off := 1; off < poker.Seats; off++ {
		m := root.table[(root.seat+off)%poker.Seats]
		if m.GetHead() == "policy" {
			return m.GetId()
		}
	}
	return ""
}

// Both cases use the same grouped layout and immutable shard descriptors.
// The control interleaves cohorts at admission; the variant admits nearby
// shards together. Neither needs a barrier between cohorts or additional
// workers, streams, or spool space.
func regretCohorts(plan datasetPlan, roots, shardSize int) (datasetPlan, []int, *RegretAffinityLayout, error) {
	groups := make(map[string][]int)
	for i := range roots {
		key := cohortPolicy(plan.root(i))
		groups[key] = append(groups[key], i)
	}
	var policies []string
	for id := range groups {
		if id != "" {
			policies = append(policies, id)
		}
	}
	if len(policies) < 2 {
		return datasetPlan{}, nil, nil, fmt.Errorf("model-affinity A/B requires at least two archived policies assigned to roots")
	}
	slices.Sort(policies)
	if len(groups[""]) > 0 {
		policies = append(policies, "")
	}

	layout := &RegretAffinityLayout{}
	indices := make([]int, 0, roots)
	for _, id := range policies {
		indices = append(indices, groups[id]...)
		layout.Cohorts = append(layout.Cohorts, RegretCohort{PolicyID: id, Roots: len(groups[id])})
	}
	h := sha256.New()
	var index [8]byte
	for _, i := range indices {
		binary.LittleEndian.PutUint64(index[:], uint64(i))
		h.Write(index[:])
	}
	layout.RootOrderSHA256 = hex.EncodeToString(h.Sum(nil))

	byCohort := make([][]int, len(policies))
	n := (roots + shardSize - 1) / shardSize
	group, end := 0, len(groups[policies[0]])
	for shard := range n {
		start := shard * shardSize
		mid := start + (min(start+shardSize, roots)-start)/2
		for mid >= end {
			group++
			end += len(groups[policies[group]])
		}
		byCohort[group] = append(byCohort[group], shard)
		layout.Cohorts[group].Shards++
	}
	var activePolicies int
	for _, cohort := range layout.Cohorts {
		if cohort.PolicyID != "" && cohort.Shards > 0 {
			activePolicies++
		}
	}
	control := make([]int, 0, n)
	for col := 0; len(control) < n; col++ {
		for _, shards := range byCohort {
			if col < len(shards) {
				control = append(control, shards[col])
			}
		}
	}
	if activePolicies < 2 || slices.IsSorted(control) {
		return datasetPlan{}, nil, nil, fmt.Errorf("model-affinity A/B needs more shards per policy cohort; increase roots or reduce shard size")
	}
	out := plan
	out.root = func(i int) rootPlan { return plan.root(indices[i]) }
	return out, control, layout, nil
}

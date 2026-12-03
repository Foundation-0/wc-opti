/-
SPDX-License-Identifier: Apache-2.0
Automated axiom audit for `OptiEquiv`: every theorem must depend on at most
`[propext, Quot.sound]` (zero `sorryAx`, zero `Classical.choice`, zero `Lean.ofReduceBool`).
-/
import OptiEquiv

#print axioms WcOpti.matVec_append
#print axioms WcOpti.split_concat_gemm_equiv
#print axioms WcOpti.split_concat_gemm_bias_equiv
#print axioms WcOpti.deinterleave_interleave
#print axioms WcOpti.deinterleave_concat_gemm_equiv
#print axioms WcOpti.empty_cache_sound
#print axioms WcOpti.cachedDequant_equiv
#print axioms WcOpti.cachedDequant_preserves_sound
#print axioms WcOpti.evictOldest_preserves_sound
#print axioms WcOpti.key_mismatch_no_stale_hit
#print axioms WcOpti.placeInBin_preserves_tokens
#print axioms WcOpti.placeInBin_preserves_bos
#print axioms WcOpti.swapped_gate_up_not_equiv
#print axioms WcOpti.missing_bos_rejected
#print axioms WcOpti.H4_symm
#print axioms WcOpti.H4_orthog
#print axioms WcOpti.H16_symm
#print axioms WcOpti.dot_kronRow
#print axioms WcOpti.H16_orthog
#print axioms WcOpti.dot_matVec_transpose
#print axioms WcOpti.H4_roundtrip_dyadic
#print axioms WcOpti.H16_roundtrip_dyadic
#print axioms WcOpti.H4_dot_scale4
#print axioms WcOpti.H16_dot_scale16
#print axioms WcOpti.H4_parseval_energy
#print axioms WcOpti.H16_parseval_energy
#print axioms WcOpti.perturbed_H4_not_orthog
#print axioms WcOpti.trace_conjugacy
#print axioms WcOpti.future_equivalence
#print axioms WcOpti.placeInBin_preserves_multiset
#print axioms WcOpti.packStream_preserves_multiset
#print axioms WcOpti.packStream_preserves_tokens
#print axioms WcOpti.block_partition_invariance

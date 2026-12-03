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

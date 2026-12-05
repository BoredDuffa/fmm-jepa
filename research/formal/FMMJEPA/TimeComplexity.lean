import Mathlib.Analysis.Asymptotics.Defs
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Logical contraction products in the gathered operator, followed by extra products
for the source-level online rescaling in the tiled operator. Rates
are fixed-shape arithmetic models; topology, exponentials and memory traffic are separate.
One dot of length k is charged k scalar multiplications (one FMA still contains one product).
Local counts budget all L slots per query, including blocked/invisible positions. -/
namespace FMMJEPA.Cost
open Asymptotics Filter

structure DotBatch where
  outputs : ℕ
  reduction : ℕ

def DotBatch.products (x : DotBatch) := x.outputs * x.reduction

/-- q and k directions; key/value summary; summary readout; denominator; local
scores and value readout; finally two weighted products for each gate output. -/
def forwardPass (N R d L : ℕ) : List DotBatch :=
  [⟨N*R,d⟩, ⟨N*R,d⟩, ⟨R*d,N⟩, ⟨N*d,R⟩, ⟨N,R⟩,
   ⟨N*L,d⟩, ⟨N*d,L⟩, ⟨2*N*d,1⟩]

def products (xs : List DotBatch) : ℕ := (xs.map DotBatch.products).sum

theorem mixing_exact (N R d L : ℕ) : products (forwardPass N R d L) =
    N * (4*R*d + R + 2*L*d + 2*d) := by
  simp [products, forwardPass, DotBatch.products]; ring

/-- A direct witness for a fixed-parameter Big-O bound over the natural token count. -/
theorem mixing_fixed_rank (R d L : ℕ) :
    (fun N : ℕ => (products (forwardPass N R d L) : ℝ)) =O[atTop] (fun N : ℕ => (N : ℝ)) := by
  refine Asymptotics.IsBigO.of_bound ((4*R*d + R + 2*L*d + 2*d : ℕ) : ℝ) ?_
  filter_upwards with N
  rw [mixing_exact, Nat.cast_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (by positivity), abs_of_nonneg (by positivity), mul_comm]

/-- Two dense contractions per head on the concatenated predictor sequence. -/
def predictorPass (P d : ℕ) : List DotBatch := [⟨P*P,d⟩, ⟨P*d,P⟩]

theorem predictor_exact (P d : ℕ) : products (predictorPass P d) = 2*P^2*d := by
  simp [products, predictorPass, DotBatch.products]; ring

/-- A target block containing at least S predictor slots forces its score and value contractions
alone to execute at least 2*S^2*d products. Extra work and other target blocks are nonnegative. -/
theorem predictor_lower (S P d other : ℕ) (h : S ≤ P) :
    2*S^2*d ≤ other + products (predictorPass P d) := by
  rw [predictor_exact]; exact le_trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left h _))) (Nat.le_add_left _ _)

/-- Each visited neighbour rescales the running value vector and the running scalar mass.
This counts source-level per-slot products before compiler simplification, without padding
in the final launch tile. It is not a GPU instruction count. -/
def onlineRescaling (N d L : ℕ) : List DotBatch := [⟨N*L*d,1⟩, ⟨N*L,1⟩]

theorem tiled_rescaling_products (N d L : ℕ) :
    products (onlineRescaling N d L) = N*L*(d+1) := by
  simp [products, onlineRescaling, DotBatch.products]; ring

/-- An arbitrary rank envelope S(N)≥1 transfers to a token-times-envelope bound
for the gathered contractions with fixed d,L. This applies pointwise, without an
assumption that a given rank achieves any particular accuracy. -/
theorem rank_envelope (N R d L C S : ℕ) (hS : 1 ≤ S) (hR : R ≤ C*S) :
    products (forwardPass N R d L) ≤ N*S*(4*C*d+C+2*L*d+2*d) := by
  rw [mixing_exact, Nat.mul_assoc N S]
  apply Nat.mul_le_mul_left
  calc
    4*R*d + R + 2*L*d + 2*d ≤ 4*(C*S)*d + C*S + (2*L*d)*S + (2*d)*S := by
      apply Nat.add_le_add
      · apply Nat.add_le_add
        · exact Nat.add_le_add (Nat.mul_le_mul_right d (Nat.mul_le_mul_left 4 hR)) hR
        · simpa using Nat.mul_le_mul_left (2*L*d) hS
      · simpa using Nat.mul_le_mul_left (2*d) hS
    _ = _ := by ring

end FMMJEPA.Cost

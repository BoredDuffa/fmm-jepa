import FMMJEPA.TimeComplexity
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-! One head in one dense predictor layer. Each of the b target blocks is
processed in a separate call. The same context slots appear in every call.
Lengths are actual tensor slot counts, including padding. The dense logical
model counts forward score and value products over the entire tensor shape.
Physical kernels may skip operations or fuse contractions.
Other training products may be added when obtaining lower bounds. -/
namespace FMMJEPA.Cost
open scoped BigOperators

/-- Sum the original two-contraction forward passes over target blocks. -/
def predictorCalls {b : ℕ} (C d : ℕ) (target : Fin b → ℕ) : ℕ :=
  ∑ j, products (predictorPass (C + target j) d)

/-- Every call forms its own concatenated sequence and dense pair of contractions. -/
theorem predictor_calls_exact {b : ℕ} (C d : ℕ) (target : Fin b → ℕ) :
    predictorCalls C d target = (2 * d) * ∑ j, (C + target j)^2 := by
  rw [predictorCalls, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  rw [predictor_exact]
  ring

/-- A bound on the longest concatenated sequence gives a bound for all b calls. -/
theorem predictor_calls_upper {b : ℕ} (C d S : ℕ) (target : Fin b → ℕ)
    (h : ∀ j, C + target j ≤ S) :
    predictorCalls C d target ≤ 2 * d * (b * S^2) := by
  rw [predictor_calls_exact]
  apply Nat.mul_le_mul_left
  calc
    ∑ j, (C + target j)^2 ≤ ∑ _j : Fin b, S^2 := by
      exact Finset.sum_le_sum fun j _ => Nat.pow_le_pow_left (h j) 2
    _ = b * S^2 := by simp

/-- If each sequence length covers at least G/k slots, then its squared
cost supplies a quadratic lower bound, even with arbitrary other costs.
The division-free statement also handles empty families and zero dimensions. -/
theorem predictor_calls_fraction {b : ℕ} (C d G k other : ℕ) (target : Fin b → ℕ)
    (h : ∀ j, G ≤ k * (C + target j)) :
    2 * d * (b * G^2) ≤ k^2 * (other + predictorCalls C d target) := by
  have hs : b * G^2 ≤ k^2 * ∑ j, (C + target j)^2 := by
    calc
      b * G^2 = ∑ _j : Fin b, G^2 := by simp
      _ ≤ ∑ j, (k * (C + target j))^2 := by
        exact Finset.sum_le_sum fun j _ => Nat.pow_le_pow_left (h j) 2
      _ = k^2 * ∑ j, (C + target j)^2 := by simp [mul_pow, Finset.mul_sum]
  calc
    2 * d * (b * G^2) ≤ 2 * d * (k^2 * ∑ j, (C + target j)^2) := Nat.mul_le_mul_left _ hs
    _ = k^2 * predictorCalls C d target := by rw [predictor_calls_exact]; ring
    _ ≤ k^2 * (other + predictorCalls C d target) := Nat.mul_le_mul_left _ (Nat.le_add_left _ _)

/-- The context is reprised in every target call, however small the targets. -/
theorem predictor_repeated_context {b : ℕ} (C d other : ℕ) (target : Fin b → ℕ) :
    2 * d * (b * C^2) ≤ other + predictorCalls C d target := by
  simpa using predictor_calls_fraction C d C 1 other target (fun j => by simp)

/-- A fractional lower bound on context alone suffices for quadratic growth. -/
theorem predictor_context_fraction {b : ℕ} (C d G k other : ℕ) (target : Fin b → ℕ)
    (h : G ≤ k * C) :
    2 * d * (b * G^2) ≤ k^2 * (other + predictorCalls C d target) := by
  apply predictor_calls_fraction
  exact fun j => h.trans (Nat.mul_le_mul_left k (Nat.le_add_right C (target j)))

/-- Alternatively each target can carry the required fraction. In particular
take k = 16 when the accepted mask geometry yields 16 * target j ≥ G. -/
theorem predictor_target_fraction {b : ℕ} (C d G k other : ℕ) (target : Fin b → ℕ)
    (h : ∀ j, G ≤ k * target j) :
    2 * d * (b * G^2) ≤ k^2 * (other + predictorCalls C d target) := by
  apply predictor_calls_fraction
  exact fun j => (h j).trans (Nat.mul_le_mul_left k (Nat.le_add_left (target j) C))

end FMMJEPA.Cost

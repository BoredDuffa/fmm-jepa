import FMMJEPA.Foundations
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Ring

open scoped BigOperators
namespace FMMJEPA

/-- The clamped L2 normalization in the real model of `F.normalize`. -/
noncomputable def clippedUnit {d : ℕ} (ε : ℝ) (x : Fin d → ℝ) (k : Fin d) : ℝ :=
  x k / max (Real.sqrt (∑ j, (x j)^2)) ε

noncomputable def learnedLogit {d r : ℕ} (ε β : ℝ) (x : Fin d → ℝ)
    (W : Fin r → Fin d → ℝ) (a : Fin r) : ℝ :=
  β * Real.sqrt d * ∑ k, clippedUnit ε x k * clippedUnit ε (W a) k

noncomputable def softFeature {r : ℕ} (z : Fin r → ℝ) (a : Fin r) : ℝ :=
  Real.exp (z a) / ∑ b, Real.exp (z b)

/-- The type of a queried coordinate itself witnesses nonempty feature rank. -/
theorem feature_pos {r : ℕ} (z : Fin r → ℝ) (a : Fin r) : 0 < softFeature z a := by
  apply div_pos (Real.exp_pos _)
  exact Finset.sum_pos (fun b _ => Real.exp_pos (z b)) ⟨a, Finset.mem_univ _⟩

theorem feature_sum_one {r : ℕ} (hr : 0 < r) (z : Fin r → ℝ) :
    ∑ a, softFeature z a = 1 := by
  have hd : 0 < ∑ b, Real.exp (z b) :=
    Finset.sum_pos (fun b _ => Real.exp_pos (z b)) ⟨⟨0, hr⟩, Finset.mem_univ _⟩
  simp [softFeature, ← Finset.sum_div, hd.ne']

/-- Assumes bounds for the actual logits. Real positivity alone gives no uniform
lower bound. Equality is not required for this conservative bound. -/
theorem bounded_feature_lower {r : ℕ} (z : Fin r → ℝ) (A : ℝ)
    (hz : ∀ a, -A ≤ z a ∧ z a ≤ A) (a : Fin r) :
    Real.exp (-2*A) / r ≤ softFeature z a := by
  have hr : 0 < (r : ℝ) := by exact_mod_cast a.pos
  have hd : 0 < ∑ b, Real.exp (z b) :=
    Finset.sum_pos (fun b _ => Real.exp_pos (z b)) ⟨a, Finset.mem_univ _⟩
  have hus : (∑ b, Real.exp (z b)) ≤ r * Real.exp A := by
    simpa using Finset.sum_le_sum (s := (Finset.univ : Finset (Fin r)))
      (fun i _ => Real.exp_le_exp.mpr (hz i).2)
  have he : Real.exp (-2*A) * Real.exp A = Real.exp (-A) := by
    rw [← Real.exp_add]; congr 1; ring
  rw [softFeature, div_le_div_iff₀ hr hd]
  calc
    _ ≤ Real.exp (-2*A) * (r * Real.exp A) := mul_le_mul_of_nonneg_left hus (Real.exp_pos _).le
    _ = r * Real.exp (-A) := by rw [← he]; ring
    _ ≤ _ := by simpa [mul_comm] using mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (hz a).1) hr.le

end FMMJEPA

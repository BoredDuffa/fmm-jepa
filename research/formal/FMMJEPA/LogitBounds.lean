import FMMJEPA.GlobalAttention
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators
namespace FMMJEPA

/-- The clamped denominator also covers all-zero vectors. -/
theorem clipped_norm_le_one {d : ℕ} (ε : ℝ) (hε : 0 < ε) (x : Fin d → ℝ) :
    ∑ i, (clippedUnit ε x i)^2 ≤ 1 := by
  let S := ∑ i, (x i)^2
  have hS : 0 ≤ S := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  let m := max (Real.sqrt S) ε
  have hm : 0 < m := lt_of_lt_of_le hε (le_max_right ..)
  have hs : Real.sqrt S ≤ m := le_max_left ..
  have hs2 : S ≤ m^2 := by
    rw [← Real.sq_sqrt hS]
    exact pow_le_pow_left₀ (Real.sqrt_nonneg _) hs _
  change (∑ i, (x i / m)^2) ≤ 1
  simp only [div_pow, ← Finset.sum_div]
  exact (div_le_one (sq_pos_of_pos hm)).mpr hs2

/-- The learned-global logits are bounded even if either unnormalised vector is zero. -/
theorem learned_logit_bounded {d r : ℕ} (ε β b : ℝ) (hε : 0 < ε)
    (hβ : |β| ≤ b) (x : Fin d → ℝ) (W : Fin r → Fin d → ℝ) (a : Fin r) :
    |learnedLogit ε β x W a| ≤ b * Real.sqrt d := by
  let u := clippedUnit ε x
  let v := clippedUnit ε (W a)
  have h₁ : ∑ i, (u i)^2 ≤ 1 := clipped_norm_le_one ε hε x
  have h₂ : ∑ i, (v i)^2 ≤ 1 := clipped_norm_le_one ε hε (W a)
  have hc := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ u v
  have hp : (∑ i, (u i)^2) * (∑ i, (v i)^2) ≤ 1 * 1 :=
    mul_le_mul h₁ h₂ (Finset.sum_nonneg (fun _ _ => sq_nonneg _)) zero_le_one
  have hdot : |∑ i, u i * v i| ≤ 1 := by
    rw [abs_le]; constructor <;> nlinarith [hc.trans hp]
  change |β * Real.sqrt d * ∑ i, u i * v i| ≤ b * Real.sqrt d
  rw [abs_mul, abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
  calc
    _ ≤ (|β| * Real.sqrt d) * 1 := mul_le_mul_of_nonneg_left hdot (mul_nonneg (abs_nonneg _) (Real.sqrt_nonneg _))
    _ ≤ b * Real.sqrt d := by simpa using mul_le_mul_of_nonneg_right hβ (Real.sqrt_nonneg _)

/-- With the implemented temperature and epsilon bounds, every visible key
contributes at least exp(-2 b sqrt(d))/r to the query's normalizer. -/
theorem learned_denom_lower {ι : Type*} {d r : ℕ} (hr : 0 < r) (v : Finset ι)
    (ε β b : ℝ) (hε : 0 < ε) (hβ : |β| ≤ b) (x : Fin d → ℝ)
    (keys : ι → Fin d → ℝ) (Wq Wk : Fin r → Fin d → ℝ) :
    (v.card : ℝ) * (Real.exp (-2 * (b * Real.sqrt d)) / r) ≤
    denom v (softFeature (learnedLogit ε β x Wq))
      (fun j => softFeature (learnedLogit ε β (keys j) Wk)) := by
  apply denom_lower
  · intro a; exact (feature_pos _ a).le
  · exact feature_sum_one hr _
  · intro j _ a
    exact bounded_feature_lower _ _ (fun t => abs_le.mp (learned_logit_bounded ε β b hε hβ (keys j) Wk t)) a

end FMMJEPA

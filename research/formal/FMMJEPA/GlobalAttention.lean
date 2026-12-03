import FMMJEPA.FeatureMaps

open scoped BigOperators
namespace FMMJEPA

noncomputable def affinity {r : ℕ} (q k : Fin r → ℝ) : ℝ := ∑ a, q a * k a

noncomputable def denom {ι : Type*} {r : ℕ} (v : Finset ι) (q : Fin r → ℝ)
    (k : ι → Fin r → ℝ) : ℝ := ∑ j ∈ v, affinity q (k j)

noncomputable def globalWeight {ι : Type*} [DecidableEq ι] {r : ℕ} (v : Finset ι)
    (q : Fin r → ℝ) (k : ι → Fin r → ℝ) (j : ι) : ℝ :=
  if j ∈ v then affinity q (k j) / denom v q k else 0

theorem denom_pos {ι : Type*} {r : ℕ} (hr : 0 < r) {v : Finset ι} (hv : v.Nonempty)
    {q : Fin r → ℝ} {k : ι → Fin r → ℝ} (hq : ∀ a, 0 < q a) (hk : ∀ j ∈ v, ∀ a, 0 < k j a) :
    0 < denom v q k := by
  apply Finset.sum_pos _ hv
  intro j hj
  exact Finset.sum_pos (fun a _ => mul_pos (hq a) (hk j hj a)) ⟨⟨0, hr⟩, Finset.mem_univ _⟩

theorem global_row_sum {ι : Type*} [DecidableEq ι] {r : ℕ} (v : Finset ι)
    (q : Fin r → ℝ) (k : ι → Fin r → ℝ) (hd : denom v q k ≠ 0) :
    ∑ j ∈ v, globalWeight v q k j = 1 := by
  simpa [globalWeight, ← Finset.sum_div, denom] using div_self hd

/-- One scalar value coordinate. The proof holds for each output coordinate and also when v is empty. -/
theorem dense_eq_factorized {ι : Type*} [DecidableEq ι] {r : ℕ} (v : Finset ι)
    (q : Fin r → ℝ) (k : ι → Fin r → ℝ) (value : ι → ℝ) :
    (∑ j ∈ v, globalWeight v q k j * value j) =
    (∑ a, q a * ∑ j ∈ v, k j a * value j) / (∑ a, q a * ∑ j ∈ v, k j a) := by
  have hnum : (∑ j ∈ v, affinity q (k j) * value j) = ∑ a, q a * ∑ j ∈ v, k j a * value j := by
    simp only [affinity, Finset.sum_mul, Finset.mul_sum, mul_assoc]
    rw [Finset.sum_comm]
  have hden : denom v q k = ∑ a, q a * ∑ j ∈ v, k j a := by
    simp only [denom, affinity, Finset.mul_sum]; rw [Finset.sum_comm]
  simp [globalWeight, div_mul_eq_mul_div, ← Finset.sum_div, hnum, hden]

theorem denom_lower {ι : Type*} {r : ℕ} (v : Finset ι) (q : Fin r → ℝ)
    (k : ι → Fin r → ℝ) (m : ℝ) (hq : ∀ a, 0 ≤ q a) (hs : ∑ a, q a = 1)
    (hk : ∀ j ∈ v, ∀ a, m ≤ k j a) : (v.card : ℝ) * m ≤ denom v q k := by
  have lower (j : ι) (hj : j ∈ v) : m ≤ affinity q (k j) := by
    calc
      m = (∑ a, q a) * m := by rw [hs, one_mul]
      _ = ∑ a, q a * m := Finset.sum_mul ..
      _ ≤ _ := Finset.sum_le_sum (fun a _ => mul_le_mul_of_nonneg_left (hk j hj a) (hq a))
  simpa [denom] using Finset.sum_le_sum lower

end FMMJEPA

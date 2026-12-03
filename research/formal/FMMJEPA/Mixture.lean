import FMMJEPA.LocalAttention

open scoped BigOperators
namespace FMMJEPA

noncomputable def mix {ι : Type*} (γ : ℝ) (g l : ι → ℝ) (j : ι) : ℝ :=
  (1-γ) * g j + γ * l j

/-- The sum identity holds for any scalar gate. Convexity additionally requires a gate in [0,1]. -/
theorem mixture_row_sum {ι : Type*} (v : Finset ι) (g l : ι → ℝ)
    (hg : ∑ j ∈ v, g j = 1) (hl : ∑ j ∈ v, l j = 1) (γ : ℝ) :
    ∑ j ∈ v, mix γ g l j = 1 := by
  simp [mix, Finset.sum_add_distrib, ← Finset.mul_sum, hg, hl]

theorem mixture_nonneg {ι : Type*} (g l : ι → ℝ) (γ : ℝ) (j : ι)
    (hγ : 0 ≤ γ ∧ γ ≤ 1) (hg : 0 ≤ g j) (hl : 0 ≤ l j) : 0 ≤ mix γ g l j :=
  add_nonneg (mul_nonneg (sub_nonneg.mpr hγ.2) hg) (mul_nonneg hγ.1 hl)

theorem padded_output_zero {ι : Type*} [DecidableEq ι] (visible : Finset ι) {q : ι}
    (hq : q ∉ visible) (γ : ℝ) (g l value : ι → ℝ) :
    ∑ j ∈ visible, maskedRow visible q (mix γ g l) j * value j = 0 := by
  simp [maskedRow, hq]

/-- Both branches act on the same visible grid. The local summand is zero off
its original-grid neighborhood; the global keys and query use learned softmax features. -/
theorem kernel_mixture_row_sum {h w R : ℕ} (hR : 0 < R) (visible : Finset (Grid h w))
    (radius : ℕ) {p : Grid h w} (hp : p ∈ visible) (qlogit : Fin R → ℝ)
    (klogit : Grid h w → Fin R → ℝ) (score : Grid h w → ℝ) (γ : ℝ) :
    ∑ j ∈ visible, mix γ (globalWeight visible (softFeature qlogit) (fun k => softFeature (klogit k)))
      (localWeight (neighbors visible radius p) score) j = 1 := by
  apply mixture_row_sum
  · apply global_row_sum
    exact (denom_pos hR ⟨p,hp⟩ (feature_pos qlogit) (fun j _ => feature_pos (klogit j))).ne'
  · rw [← grid_local_row_sum visible radius hp score]
    symm
    apply Finset.sum_subset (fun j hj => ((neighbor_iff visible radius p j).mp hj).2.1)
    intro j _ hj
    simp [localWeight, hj]

end FMMJEPA

import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Gershgorin
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! One image, one head, real arithmetic. The row sets and column sets can differ.
`mass` is the row sum over *all* visible keys, including keys outside a selected block. -/
noncomputable section
namespace FMMJEPA.Expressivity
open Matrix
open scoped BigOperators

variable {n m r k : ℕ}

def affinity (Q : Matrix (Fin n) (Fin r) ℝ) (K : Matrix (Fin m) (Fin r) ℝ) := Q * K.transpose

def rowNormalize (A : Matrix (Fin n) (Fin m) ℝ) : Matrix (Fin n) (Fin m) ℝ :=
  diagonal (fun i => (∑ j, A i j)⁻¹) * A

theorem affinity_rank (Q : Matrix (Fin n) (Fin r) ℝ) (K : Matrix (Fin m) (Fin r) ℝ) :
    (affinity Q K).rank ≤ r :=
  (rank_mul_le_left Q K.transpose).trans Q.rank_le_width

theorem normalization_rank (A : Matrix (Fin n) (Fin m) ℝ) (h : ∀ i, 0 < ∑ j, A i j) :
    (rowNormalize A).rank = A.rank := by
  apply rank_mul_eq_right_of_isUnit_det
  rw [det_diagonal, isUnit_iff_ne_zero]
  exact Finset.prod_ne_zero_iff.mpr fun i _ => inv_ne_zero (ne_of_gt (h i))

/-- The gate weights the local matrix, and the denominator covers the full key set. -/
def mixture (Q : Matrix (Fin n) (Fin r) ℝ) (K : Matrix (Fin m) (Fin r) ℝ)
    (localMat : Matrix (Fin n) (Fin m) ℝ) (gate : ℝ) : Matrix (Fin n) (Fin m) ℝ :=
  (1-gate) • rowNormalize (affinity Q K) + gate • localMat

theorem separated_rank (Q : Matrix (Fin n) (Fin r) ℝ) (K : Matrix (Fin m) (Fin r) ℝ)
    (L : Matrix (Fin n) (Fin m) ℝ) (g : ℝ) (rows : Fin k → Fin n) (cols : Fin k → Fin m)
    (hsep : ∀ a b, L (rows a) (cols b) = 0) :
    ((mixture Q K L g).submatrix rows cols).rank ≤ r := by
  let U : Matrix (Fin k) (Fin r) ℝ := fun a t =>
    ((1-g) * (∑ j, affinity Q K (rows a) j)⁻¹) * Q (rows a) t
  let W : Matrix (Fin k) (Fin r) ℝ := fun b t => K (cols b) t
  have hf : (mixture Q K L g).submatrix rows cols = affinity U W := by
    ext a b
    simp only [mixture, submatrix_apply, add_apply, smul_apply, smul_eq_mul, hsep, mul_zero,
      add_zero, rowNormalize, diagonal_mul]
    change (1-g) * ((∑ j, affinity Q K (rows a) j)⁻¹ * (∑ t, Q (rows a) t * K (cols b) t)) = _
    rw [← mul_assoc, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro t _
    change _ = ((1-g) * (∑ j, affinity Q K (rows a) j)⁻¹ * Q (rows a) t) * K (cols b) t
    ring
  rw [hf]
  exact affinity_rank U W

/-- Any strictly row-diagonally-dominant square off-neighbourhood block forces at
least its order in global features. This includes strictly positive targets. -/
theorem separated_dominant_requires_rank (Q : Matrix (Fin n) (Fin r) ℝ)
    (K : Matrix (Fin m) (Fin r) ℝ) (L : Matrix (Fin n) (Fin m) ℝ) (g : ℝ)
    (rows : Fin k → Fin n) (cols : Fin k → Fin m) (hsep : ∀ a b, L (rows a) (cols b) = 0)
    (hdom : ∀ i, ∑ j ∈ Finset.univ.erase i, ‖mixture Q K L g (rows i) (cols j)‖ <
      ‖mixture Q K L g (rows i) (cols i)‖) : k ≤ r := by
  let A := (mixture Q K L g).submatrix rows cols
  have hd : A.det ≠ 0 := det_ne_zero_of_sum_row_lt_diag (A := A) hdom
  have hr := separated_rank Q K L g rows cols hsep
  change A.rank ≤ r at hr
  simpa [rank_of_isUnit A (A.isUnit_iff_isUnit_det.mpr (isUnit_iff_ne_zero.mpr hd))] using hr

/-- A perturbation whose rowwise l1 norm is smaller than the target's diagonal
margin preserves strict diagonal dominance. Neither matrix requires symmetry. -/
theorem dominant_of_row_error (T A : Matrix (Fin k) (Fin k) ℝ)
    (h : ∀ i, ∑ j, ‖A i j - T i j‖ < ‖T i i‖ - ∑ j ∈ Finset.univ.erase i, ‖T i j‖) :
    ∀ i, ∑ j ∈ Finset.univ.erase i, ‖A i j‖ < ‖A i i‖ := by
  intro i
  have bounds := Finset.sum_le_sum (s := Finset.univ.erase i) (fun j _ =>
    show ‖A i j‖ ≤ ‖T i j‖ + ‖A i j - T i j‖ from by linarith [norm_sub_norm_le (A i j) (T i j)])
  rw [Finset.sum_add_distrib] at bounds
  have diag := norm_sub_norm_le (T i i) (A i i)
  rw [norm_sub_rev] at diag
  have full := Finset.sum_erase_add (s := Finset.univ) (fun j => ‖A i j - T i j‖) (Finset.mem_univ i)
  linarith [h i]

/-- A low-rank off-neighbourhood block must incur at least one target row's
strict-dominance margin in total absolute error. Useful targets have all margins positive. -/
theorem separated_error_floor (Q : Matrix (Fin n) (Fin r) ℝ) (K : Matrix (Fin m) (Fin r) ℝ)
    (L : Matrix (Fin n) (Fin m) ℝ) (g : ℝ) (rows : Fin k → Fin n) (cols : Fin k → Fin m)
    (hsep : ∀ a b, L (rows a) (cols b) = 0) (T : Matrix (Fin k) (Fin k) ℝ) (hk : r < k) :
    ∃ i, ‖T i i‖ - ∑ j ∈ Finset.univ.erase i, ‖T i j‖ ≤
      ∑ j, ‖mixture Q K L g (rows i) (cols j) - T i j‖ := by
  by_contra! h
  have hd := dominant_of_row_error T ((mixture Q K L g).submatrix rows cols) h
  exact Nat.not_le_of_lt hk (separated_dominant_requires_rank Q K L g rows cols hsep hd)

end FMMJEPA.Expressivity

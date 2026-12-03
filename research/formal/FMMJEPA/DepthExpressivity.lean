import FMMJEPA.Expressivity
import Mathlib.LinearAlgebra.Dimension.LinearMap
import Mathlib.Tactic.NoncommRing

/-! Composition of realised scalar token-mixing matrices at a fixed input. This
does not identify the Jacobian of the full multihead nonlinear encoder. -/
noncomputable section
namespace FMMJEPA.Depth
open Matrix
variable {n s t : ℕ}

abbrev TokenMat (n : ℕ) := Matrix (Fin n) (Fin n) ℝ

/-- Layers are listed from output to input; the two matrices are the weighted
global and local terms respectively. -/
def chain : List (TokenMat n × TokenMat n) → TokenMat n
  | [] => 1
  | (g,l) :: xs => (g + l) * chain xs

def localChain : List (TokenMat n × TokenMat n) → TokenMat n
  | [] => 1
  | (_,l) :: xs => l * localChain xs

/-- Subadditivity on finite real matrices. -/
theorem rank_sum_bound (a b : TokenMat n) : (a+b).rank ≤ a.rank+b.rank := by
  let f := a.mulVecLin
  let g := b.mulVecLin
  have hf : LinearMap.rank f < Cardinal.aleph0 := Module.rank_lt_aleph0 _ _
  have hg : LinearMap.rank g < Cardinal.aleph0 := Module.rank_lt_aleph0 _ _
  have h := Cardinal.toNat_le_toNat (LinearMap.rank_add_le f g) (Cardinal.add_lt_aleph0 hf hg)
  rw [Cardinal.toNat_add hf hg] at h
  change Cardinal.toNat (LinearMap.rank (a+b).mulVecLin) ≤ Cardinal.toNat (LinearMap.rank f) + Cardinal.toNat (LinearMap.rank g)
  rw [Matrix.mulVecLin_add]
  exact h

/-- The nonlocal correction has rank at most the sum of the realised global
ranks, at every depth and for arbitrary real local matrices. -/
theorem chain_rank_budget (xs : List (TokenMat n × TokenMat n)) :
    (chain xs - localChain xs).rank ≤ (xs.map (fun p => p.1.rank)).sum := by
  induction xs with
  | nil => simp [chain, localChain]
  | cons p xs ih =>
    obtain ⟨g,l⟩ := p
    have split : (g+l)*chain xs - l*localChain xs = g*chain xs + l*(chain xs-localChain xs) := by
      noncomm_ring
    simp only [chain, localChain, List.map_cons, List.sum_cons]
    rw [split]
    exact (rank_sum_bound _ _).trans (Nat.add_le_add (rank_mul_le_left _ _)
      ((rank_mul_le_right _ _).trans ih))

/-- If the all-local product has zero selected entries, the full multi-layer
scalar mixing block obeys the same cumulative rank budget. -/
theorem unreachable_block_rank (xs : List (TokenMat n × TokenMat n))
    (rows : Fin s → Fin n) (cols : Fin t → Fin n) (off : ∀ i j, localChain xs (rows i) (cols j) = 0) :
    ((chain xs).submatrix rows cols).rank ≤ (xs.map (fun p => p.1.rank)).sum := by
  let A := chain xs - localChain xs
  have eq : (chain xs).submatrix rows cols = A.submatrix rows cols := by
    ext i j; simp [A, Matrix.submatrix_apply, off]
  rw [eq, ← Matrix.cRank_toNat_eq_rank]
  have finite : A.cRank < Cardinal.aleph0 :=
    (A.cRank_le_card_width).trans_lt (by simp)
  have h := Cardinal.toNat_le_toNat (A.cRank_submatrix_le rows cols) finite
  exact h.trans ((Matrix.cRank_toNat_eq_rank A).le.trans (chain_rank_budget xs))
end FMMJEPA.Depth

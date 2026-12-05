import FMMJEPA.Geometry
import FMMJEPA.GlobalAttention

open scoped BigOperators
namespace FMMJEPA

noncomputable def localWeight {ι : Type*} [DecidableEq ι] (s : Finset ι) (logit : ι → ℝ)
    (j : ι) : ℝ := if j ∈ s then Real.exp (logit j) / ∑ t ∈ s, Real.exp (logit t) else 0

theorem local_row_sum {ι : Type*} [DecidableEq ι] (s : Finset ι) (hs : s.Nonempty)
    (logit : ι → ℝ) : ∑ j ∈ s, localWeight s logit j = 1 := by
  have hd : 0 < ∑ j ∈ s, Real.exp (logit j) := Finset.sum_pos (fun j _ => Real.exp_pos _) hs
  simp [localWeight, ← Finset.sum_div, hd.ne']

theorem grid_local_row_sum {h w : ℕ} (v : Finset (Grid h w)) (r : ℕ) {p : Grid h w}
    (hp : p ∈ v) (logit : Grid h w → ℝ) :
    ∑ j ∈ neighbors v r p, localWeight (neighbors v r p) logit j = 1 :=
  local_row_sum _ ⟨p, self_neighbor v r hp⟩ _

end FMMJEPA

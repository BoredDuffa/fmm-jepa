import FMMJEPA.Foundations
import Mathlib.Data.Int.Interval
import Mathlib.Data.Finset.Prod
import Mathlib.Tactic.Ring

namespace FMMJEPA

variable {h w : ℕ}

def offset (p q : Grid h w) : ℤ × ℤ :=
  ((q.1.val : ℤ) - p.1.val, (q.2.val : ℤ) - p.2.val)

def window (r : ℕ) : Finset (ℤ × ℤ) :=
  (Finset.Icc (-(r : ℤ)) r) ×ˢ (Finset.Icc (-(r : ℤ)) r)

def neighbors (visible : Finset (Grid h w)) (r : ℕ) (p : Grid h w) :=
  if p ∈ visible then visible.filter (fun q => offset p q ∈ window r) else ∅

theorem neighbor_iff (v : Finset (Grid h w)) (r : ℕ) (p q : Grid h w) :
    q ∈ neighbors v r p ↔ p ∈ v ∧ q ∈ v ∧ offset p q ∈ window r := by
  by_cases hp : p ∈ v <;> simp [neighbors, hp]

theorem neighbor_symm (v : Finset (Grid h w)) (r : ℕ) (p q : Grid h w) :
    q ∈ neighbors v r p ↔ p ∈ neighbors v r q := by
  simp only [neighbor_iff, offset, window, Finset.mem_product, Finset.mem_Icc]
  constructor <;> rintro ⟨hp, hq, ⟨a,b⟩, c,d⟩ <;> exact ⟨hq,hp,⟨by omega,by omega⟩,by omega,by omega⟩

theorem self_neighbor (v : Finset (Grid h w)) (r : ℕ) {p : Grid h w} (hp : p ∈ v) :
    p ∈ neighbors v r p := by simp [neighbor_iff, hp, offset, window]

theorem max_neighbors (v : Finset (Grid h w)) (r : ℕ) (p : Grid h w) :
    (neighbors v r p).card ≤ (2 * r + 1)^2 := by
  calc
    _ ≤ (window r).card := by
      apply Finset.card_le_card_of_injOn (offset p) (fun q hq => ((neighbor_iff v r p q).mp hq).2.2)
      intro a _ b _ hab
      have h₁ := congrArg Prod.fst hab
      have h₂ := congrArg Prod.snd hab
      simp only [offset, sub_left_inj] at h₁ h₂
      exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))
    _ = _ := by
      have hc : ((r : ℤ) + 1 - -(r : ℤ)).toNat = 2 * r + 1 := by omega
      simp only [window, Finset.card_product, Int.card_Icc, hc, pow_two]

/-- The row-major index of a signed offset runs from zero to (2r+1)^2-1.
Reverse coordinates correspond to a 180-degree reversal of the flattened offset list. -/
def offsetIndex (r : ℕ) (d : ℤ × ℤ) : ℤ :=
  (d.1 + r) * (2 * (r : ℤ) + 1) + (d.2 + r)

theorem reverse_offset_index (r : ℕ) (p q : Grid h w) :
    offsetIndex r (offset p q) + offsetIndex r (offset q p) = (2 * (r : ℤ) + 1)^2 - 1 := by
  simp [offsetIndex, offset]; ring

end FMMJEPA

import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Card

/-! Finite slots are separate from physical cells. `none` is padding. The checked
encoder accepts no two valid slots representing the same grid cell. -/
namespace FMMJEPA

abbrev Grid (height width : ℕ) := Fin height × Fin width
abbrev SlotLayout (slots height width : ℕ) := Fin slots → Option (Grid height width)
abbrev HeadTensor (batch heads slots dim : ℕ) := Fin batch → Fin heads → Fin slots → Fin dim → ℝ

def UniqueVisible {s h w : ℕ} (layout : SlotLayout s h w) : Prop :=
  ∀ i j p, layout i = some p → layout j = some p → i = j

noncomputable def maskedRow {ι : Type*} [DecidableEq ι] (visible : Finset ι)
    (q : ι) (row : ι → ℝ) : ι → ℝ := if q ∈ visible then row else fun _ => 0

end FMMJEPA

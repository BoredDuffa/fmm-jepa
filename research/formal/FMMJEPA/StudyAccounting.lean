import Mathlib.Data.NNReal.Basic
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Tactic.Linarith

/-! Trainable scalar counts for the frozen three-arm JEPA study. The time
model counts recorded, synchronised training attempts in chronological order. -/
namespace FMMJEPA.Accounting
open scoped NNReal

def affine (input output : ℕ) := input * output + output
def layerNorm (width : ℕ) := 2 * width

/-- Two affine LayerNorms, QKV and output projections, and a two-layer MLP. -/
def denseBlock (width hidden : ℕ) :=
  2 * layerNorm width + affine width (3 * width) + affine width width +
    affine width hidden + affine hidden width

/-- Separate query/key feature banks, a learned feature temperature and gate per head. -/
def kernelExtra (heads headWidth rank : ℕ) :=
  2 * heads * headWidth * rank + 2 * heads

/-- Position encodings are generated. The biased RGB patch projection and final
LayerNorm are trainable. The EMA copy is excluded from the online parameter count. -/
def encoder (patch width depth hidden extraPerBlock : ℕ) :=
  affine (3 * patch^2) width + depth * (denseBlock width hidden + extraPerBlock) +
    layerNorm width

/-- A single shared mask token, two projections, dense blocks and a final LayerNorm. -/
def predictor (encoderWidth width depth : ℕ) :=
  affine encoderWidth width + width + depth * denseBlock width (4 * width) +
    layerNorm width + affine width encoderWidth

def studyOnline (hidden extraPerBlock : ℕ) :=
  encoder 8 192 4 hidden extraPerBlock + predictor 192 128 2

/-- Exact online totals and the parameter-matching gap in the registered controls. -/
theorem frozen_counts :
    predictor 192 128 2 = 446400 ∧
    studyOnline 768 0 = 2263296 ∧
    studyOnline 768 (kernelExtra 3 64 64) = 2361624 ∧
    studyOnline 832 0 = 2361856 ∧
    studyOnline 832 0 = studyOnline 768 (kernelExtra 3 64 64) + 232 := by
  decide

/-- Elapsed seconds are nonnegative; totals are expressed as reals for slack. -/
def charged (attempts : List ℝ≥0) : ℝ := (attempts.sum : ℝ≥0)

theorem charged_append (accepted tail : List ℝ≥0) :
    charged (accepted ++ tail) = charged accepted + charged tail ∧
    charged accepted ≤ charged (accepted ++ tail) := by
  have h : charged (accepted ++ tail) = charged accepted + charged tail := by
    simp [charged, List.sum_append]
  constructor
  · exact h
  · rw [h]; exact le_add_of_nonneg_right tail.sum.property

/-- The first crossing after a committed eligible prefix bounds its unused
allowance by the crossing attempt *plus* any intervening charged failures. -/
theorem crossing_slack (accepted retries : List ℝ≥0) (crossing : ℝ≥0) (cap : ℝ)
    (eligible : charged accepted ≤ cap)
    (over : cap < charged (accepted ++ retries ++ [crossing])) :
    0 ≤ cap - charged accepted ∧
    cap - charged accepted < charged retries + (crossing : ℝ) := by
  rw [(charged_append (accepted ++ retries) [crossing]).1,
      (charged_append accepted retries).1] at over
  have single : charged [crossing] = (crossing : ℝ) := by simp [charged]
  rw [single] at over
  constructor <;> linarith

end FMMJEPA.Accounting

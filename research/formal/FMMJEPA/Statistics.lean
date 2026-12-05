import Mathlib.Data.Real.Sqrt
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Seed-level arithmetic. Scope: a fixed common test denominator, paired seeds with equal
weights. Confidence interval coverage requires additional assumptions outside these formulas. -/
namespace FMMJEPA.Stats
noncomputable section
open scoped BigOperators

def fraction (correct total : ℕ) : ℚ := (correct : ℚ) / total

def pairedPP (a b total : ℕ) : ℚ := 100 * (fraction a total - fraction b total)

def mean {n : ℕ} (x : Fin n → ℚ) : ℚ := (∑ i, x i) / n

def sampleVariance {n : ℕ} (x : Fin n → ℚ) : ℚ :=
  (∑ i, (x i - mean x)^2) / ((n : ℚ)-1)

def standardError {n : ℕ} (x : Fin n → ℚ) : ℝ := Real.sqrt ((sampleVariance x : ℝ) / n)

def interval {n : ℕ} (x : Fin n → ℚ) (critical : ℝ) : ℝ × ℝ :=
  ((mean x : ℝ)-critical*standardError x,(mean x : ℝ)+critical*standardError x)

theorem paired_counts (a b t : ℕ) : pairedPP a b t = 100*((a:ℚ)-b)/t := by
  simp [pairedPP, fraction, sub_div, mul_div_assoc]

theorem mean_paired {n : ℕ} (x y : Fin n → ℚ) :
    mean (fun i => x i-y i) = mean x-mean y := by
  simp only [mean, Finset.sum_sub_distrib, sub_div]

theorem variance_nonnegative {n : ℕ} (h : 2 ≤ n) (x : Fin n → ℚ) : 0 ≤ sampleVariance x := by
  apply div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _)
  have h' : (2:ℚ) ≤ n := by exact_mod_cast h
  linarith

theorem interval_width {n : ℕ} (x : Fin n → ℚ) (critical : ℝ) :
    (interval x critical).2 - (interval x critical).1 = 2*critical*standardError x := by
  dsimp [interval]; ring

end
end FMMJEPA.Stats

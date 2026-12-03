import FMMJEPA.TimeComplexity
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-! Conditional rank-growth bounds on the frozen one-head gathered contractions.
The rank is a natural-number sequence. Only its eventual growth is assumed. -/
namespace FMMJEPA.Cost
open Asymptotics Filter

/-- Once the majorant dominates one, it also absorbs all local and gate products. -/
theorem mixing_rank_majorant (R : ℕ → ℕ) (d L : ℕ) (g : ℕ → ℝ)
    (hg : ∀ᶠ n in atTop, 1 ≤ g n) (hR : (fun n => (R n : ℝ)) =O[atTop] g) :
    (fun n : ℕ => (products (forwardPass n (R n) d L) : ℝ)) =O[atTop]
      (fun n => (n : ℝ) * g n) := by
  obtain ⟨C, _, hC⟩ := hR.exists_pos
  refine IsBigO.of_bound ((4*(d:ℝ)+1)*C+(2*(L:ℝ)*d+2*d)) ?_
  filter_upwards [hg, hC.bound] with n hn hr
  have hg0 : 0 ≤ g n := le_trans zero_le_one hn
  have hr' : (R n : ℝ) ≤ C * g n := by
    simpa [Real.norm_eq_abs, abs_of_nonneg hg0] using hr
  have hbase : 0 ≤ 2*(L:ℝ)*d+2*d := by positivity
  have hlocal := mul_le_mul_of_nonneg_left hn hbase
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (by positivity),
      abs_of_nonneg (mul_nonneg (Nat.cast_nonneg n) hg0), mixing_exact]
  push_cast
  calc
    _ = (n:ℝ) * ((4*(d:ℝ)+1)*(R n) + (2*(L:ℝ)*d+2*d)) := by ring
    _ ≤ (n:ℝ) * ((4*(d:ℝ)+1)*(C*g n) + (2*(L:ℝ)*d+2*d)*g n) := by
      apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg n)
      exact add_le_add (mul_le_mul_of_nonneg_left hr' (by positivity)) (by simpa using hlocal)
    _ = _ := by ring

theorem mixing_rank_bounded (R : ℕ → ℕ) (d L : ℕ)
    (hR : (fun n => (R n : ℝ)) =O[atTop] (fun _ => (1 : ℝ))) :
    (fun n : ℕ => (products (forwardPass n (R n) d L) : ℝ)) =O[atTop]
      (fun n => (n : ℝ)) := by
  simpa using mixing_rank_majorant R d L _ (Eventually.of_forall (fun _ => le_rfl)) hR

theorem mixing_rank_log (R : ℕ → ℕ) (d L : ℕ)
    (hR : (fun n => (R n : ℝ)) =O[atTop] (fun n => Real.log (n : ℝ))) :
    (fun n : ℕ => (products (forwardPass n (R n) d L) : ℝ)) =O[atTop]
      (fun n => (n : ℝ) * Real.log (n : ℝ)) := by
  apply mixing_rank_majorant R d L _ _ hR
  exact (Real.tendsto_log_atTop.comp tendsto_natCast_atTop_atTop).eventually_ge_atTop 1

theorem mixing_rank_power (R : ℕ → ℕ) (d L : ℕ) (α : ℝ) (hα : α ∈ Set.Ioo 0 1)
    (hR : (fun n => (R n : ℝ)) =O[atTop] (fun n => (n : ℝ)^α)) :
    (fun n : ℕ => (products (forwardPass n (R n) d L) : ℝ)) =O[atTop]
      (fun n => (n : ℝ)^(1+α)) := by
  have hg : ∀ᶠ n : ℕ in atTop, 1 ≤ (n : ℝ)^α := by
    filter_upwards [eventually_ge_atTop (1:ℕ)] with n hn
    exact Real.one_le_rpow (by exact_mod_cast hn) hα.1.le
  refine (mixing_rank_majorant R d L _ hg hR).congr' EventuallyEq.rfl ?_
  filter_upwards with n
  simp [Real.rpow_add_of_nonneg (Nat.cast_nonneg n) zero_le_one hα.1.le]

theorem mixing_rank_sqrt (R : ℕ → ℕ) (d L : ℕ)
    (hR : (fun n => (R n : ℝ)) =O[atTop] (fun n => Real.sqrt (n : ℝ))) :
    (fun n : ℕ => (products (forwardPass n (R n) d L) : ℝ)) =O[atTop]
      (fun n => (n : ℝ)^(3 / 2 : ℝ)) := by
  have h := mixing_rank_power R d L (1/2) (by constructor <;> norm_num)
    (by simpa [Real.sqrt_eq_rpow] using hR)
  norm_num at h
  exact h

theorem mixing_rank_linear (R : ℕ → ℕ) (d L : ℕ)
    (hR : (fun n => (R n : ℝ)) =O[atTop] (fun n => (n : ℝ))) :
    (fun n : ℕ => (products (forwardPass n (R n) d L) : ℝ)) =O[atTop]
      (fun n => (n : ℝ)^2) := by
  have hg : ∀ᶠ n : ℕ in atTop, 1 ≤ (n : ℝ) := by
    filter_upwards [eventually_ge_atTop (1:ℕ)] with n hn
    exact_mod_cast hn
  simpa [pow_two] using mixing_rank_majorant R d L _ hg hR

end FMMJEPA.Cost

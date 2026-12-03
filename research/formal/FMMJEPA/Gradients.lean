import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Scalar derivatives of a value coordinate for one valid row. Other neighbours remain
fixed. For a vector output, apply the first identity to each coordinate and pair with
the upstream vector. `z` is the unshifted exponential mass of all other neighbours. -/
namespace FMMJEPA.Gradients

noncomputable def localCoord (z b v s : ℝ) : ℝ :=
  (Real.exp s*v+b)/(Real.exp s+z)

theorem local_score_derivative (z b v s : ℝ) (hz : 0 ≤ z) :
    HasDerivAt (localCoord z b v) ((Real.exp s/(Real.exp s+z)) * (v-localCoord z b v s)) s := by
  have hn := (((Real.hasDerivAt_exp s).mul_const v).add_const b)
  have hd := (Real.hasDerivAt_exp s).add_const z
  have hpos : 0 < Real.exp s + z := by positivity
  convert hn.div hd hpos.ne' using 1
  dsimp [localCoord]
  field_simp [hpos.ne']

/-- Affine perturbations of the numerator and denominator of a global value coordinate. -/
theorem global_quotient_direction (num den dnum dden : ℝ) (h : den ≠ 0) :
    HasDerivAt (fun t : ℝ => (num + t*dnum)/(den + t*dden))
      ((dnum - (num/den)*dden)/den) 0 := by
  have hn := ((hasDerivAt_id (0:ℝ)).mul_const dnum).const_add num
  have hd := ((hasDerivAt_id (0:ℝ)).mul_const dden).const_add den
  have h0 : den + (id (0:ℝ))*dden ≠ 0 := by simpa using h
  convert hn.div hd h0 using 1
  dsimp
  field_simp [h]
  ring

end FMMJEPA.Gradients

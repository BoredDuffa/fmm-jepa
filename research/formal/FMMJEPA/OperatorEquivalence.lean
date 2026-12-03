import FMMJEPA.FeatureMaps

namespace FMMJEPA

/-- `none` is an empty row; populated states hold maximum, shifted mass and one
shifted value coordinate. Distinct value coordinates obey the same recursion. -/
abbrev StreamState := Option (ℝ × ℝ × ℝ)
abbrev LocalEdge := Option (ℝ × ℝ)

noncomputable def pushEdge (state : StreamState) (edge : LocalEdge) : StreamState :=
  match edge, state with
  | none, old => old
  | some (s,v), none => some (s, 1, v)
  | some (s,v), some (m,z,n) =>
    let t := max m s
    some (t, z * Real.exp (m-t) + Real.exp (s-t),
      n * Real.exp (m-t) + Real.exp (s-t) * v)

noncomputable def unshift : StreamState → ℝ × ℝ
  | none => 0
  | some (m,z,n) => (Real.exp m * z, Real.exp m * n)

noncomputable def contribution : LocalEdge → ℝ × ℝ
  | none => 0
  | some (s,v) => (Real.exp s, Real.exp s * v)

noncomputable def readState : StreamState → ℝ
  | none => 0
  | some (_,z,n) => n / z

theorem exp_rescale (a b : ℝ) : Real.exp b * Real.exp (a-b) = Real.exp a := by
  rw [← Real.exp_add, add_sub_cancel]

theorem push_unshift (state : StreamState) (edge : LocalEdge) :
    unshift (pushEdge state edge) = unshift state + contribution edge := by
  cases edge with
  | none => simp [pushEdge, contribution]
  | some e =>
    obtain ⟨s,v⟩ := e
    cases state with
    | none => simp [pushEdge, unshift, contribution]
    | some st =>
      obtain ⟨m,z,n⟩ := st
      have hm := exp_rescale m (max m s)
      have hs := exp_rescale s (max m s)
      apply Prod.ext
      · change Real.exp (max m s) * (z * Real.exp (m-max m s) + Real.exp (s-max m s)) = _
        change _ = Real.exp m * z + Real.exp s
        rw [← hm, ← hs]; ring
      · change Real.exp (max m s) * (n * Real.exp (m-max m s) + Real.exp (s-max m s) * v) = _
        change _ = Real.exp m * n + Real.exp s * v
        rw [← hm, ← hs]; ring

theorem stream_summary (edges : List LocalEdge) (state : StreamState) :
    unshift (edges.foldl pushEdge state) = unshift state + (edges.map contribution).sum := by
  induction edges generalizing state with
  | nil => simp
  | cons e es ih => simp [List.foldl, ih, push_unshift, add_assoc]

theorem read_unshift (state : StreamState) :
    readState state = (unshift state).2 / (unshift state).1 := by
  cases state with
  | none => simp [unshift, readState]
  | some st =>
    obtain ⟨m,z,n⟩ := st
    simp [readState, unshift, mul_div_mul_left, Real.exp_ne_zero]

/-- A true left fold over masked inputs yields the gathered unshifted softmax
ratio, including empty/all-masked rows. Applies coordinate-wise to any values. -/
theorem tiled_eq_gathered (edges : List LocalEdge) :
    readState (edges.foldl pushEdge none) =
      (edges.map contribution).sum.2 / (edges.map contribution).sum.1 := by
  rw [read_unshift, stream_summary]; simp [unshift]

end FMMJEPA

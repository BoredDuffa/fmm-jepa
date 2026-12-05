import FMMJEPA.Geometry
import Mathlib.Data.Fintype.Prod

/-! Spatial support of one local head. Translation is partial on a finite image:
only occupied cells whose shifted positions fall inside the grid survive. -/
namespace FMMJEPA.Spatial

variable {h w : ℕ}

def Moves (δ : ℤ × ℤ) (p q : Grid h w) : Prop :=
  (q.1.val : ℤ) = p.1.val + δ.1 ∧ (q.2.val : ℤ) = p.2.val + δ.2

noncomputable def translated (δ : ℤ × ℤ) (v : Finset (Grid h w)) : Finset (Grid h w) := by
  classical
  exact Finset.univ.filter (fun q => ∃ p ∈ v, Moves δ p q)

theorem translation_preimage_unique (δ : ℤ × ℤ) {a b q : Grid h w}
    (ha : Moves δ a q) (hb : Moves δ b q) : a = b := by
  obtain ⟨a₁,a₂⟩ := ha; obtain ⟨b₁,b₂⟩ := hb
  exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))

theorem translated_mem_iff (δ : ℤ × ℤ) (v : Finset (Grid h w)) {p p' : Grid h w}
    (hp : Moves δ p p') : p' ∈ translated δ v ↔ p ∈ v := by
  simp only [translated, Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨q,hq,move⟩; simpa [translation_preimage_unique δ move hp] using hq
  · intro hm; exact ⟨p,hm,hp⟩

/-- The mask translates along with the coordinates. This is adjacency equivariance
on the surviving endpoints, even if other cells were clipped. -/
theorem translation_neighbors (δ : ℤ × ℤ) (v : Finset (Grid h w)) (r : ℕ)
    {p q p' q' : Grid h w} (hp : Moves δ p p') (hq : Moves δ q q') :
    q' ∈ neighbors (translated δ v) r p' ↔ q ∈ neighbors v r p := by
  have ofs : offset p' q' = offset p q := by
    obtain ⟨hp₁,hp₂⟩ := hp; obtain ⟨hq₁,hq₂⟩ := hq
    apply Prod.ext <;> simp only [offset] <;> omega
  rw [neighbor_iff, neighbor_iff, translated_mem_iff δ v hp, translated_mem_iff δ v hq, ofs]

/-- If every visible cell fits in the translated grid, there is a bijection of
visible tokens preserving each local edge in both directions. -/
theorem translation_graph_iso (δ : ℤ × ℤ) (v : Finset (Grid h w)) (r : ℕ)
    (fit : ∀ p ∈ v, ∃ q, Moves δ p q) :
    ∃ e : (↥v) ≃ (↥(translated δ v)), (∀ p, Moves δ p.val (e p).val) ∧
      ∀ p q, (e q).val ∈ neighbors (translated δ v) r (e p).val ↔ q.val ∈ neighbors v r p.val := by
  classical
  let f (p : ↥v) : ↥(translated δ v) :=
    ⟨(fit p.val p.property).choose, (translated_mem_iff δ v (fit p.val p.property).choose_spec).mpr p.property⟩
  have hf (p : ↥v) : Moves δ p.val (f p).val := (fit p.val p.property).choose_spec
  have inj : Function.Injective f := by
    intro a b hab
    apply Subtype.ext
    exact translation_preimage_unique δ (hf a) (by rw [hab]; exact hf b)
  have surj : Function.Surjective f := by
    intro q
    have hq := q.property
    simp only [translated, Finset.mem_filter, Finset.mem_univ, true_and] at hq
    obtain ⟨p,hp,move⟩ := hq
    refine ⟨⟨p,hp⟩, Subtype.ext ?_⟩
    have hmove := hf ⟨p,hp⟩
    exact Prod.ext (Fin.ext (Int.ofNat_inj.mp (hmove.1.trans move.1.symm)))
      (Fin.ext (Int.ofNat_inj.mp (hmove.2.trans move.2.symm)))
  exact ⟨Equiv.ofBijective f ⟨inj,surj⟩, hf, fun p q => translation_neighbors δ v r (hf p) (hf q)⟩

/-- In a two-cell row the right neighbor of the left cell is clipped after a
right translation. The left cell itself still has an image. -/
theorem boundary_loses_edge :
    ((0,1) : Grid 1 2) ∈ neighbors (Finset.univ : Finset (Grid 1 2)) 1 (0,0) ∧
    Moves (0,1) ((0,0) : Grid 1 2) (0,1) ∧
    ¬ ∃ q : Grid 1 2, Moves (0,1) (0,1) q := by
  refine ⟨by decide, ⟨by decide, by decide⟩, ?_⟩
  rintro ⟨q,_,hcol⟩
  have low := q.2.isLt
  change (q.2.val : ℤ) = 1+1 at hcol
  omega

def distance (p q : Grid h w) : ℤ := max |(offset p q).1| |(offset p q).2|

inductive LocalPath (v : Finset (Grid h w)) (r : ℕ) : ℕ → Grid h w → Grid h w → Prop
  | here {p} : p ∈ v → LocalPath v r 0 p p
  | step {k p q t} : LocalPath v r k p q → t ∈ neighbors v r q → LocalPath v r (k+1) p t

theorem local_step_distance (v : Finset (Grid h w)) (r : ℕ) {p q : Grid h w}
    (he : q ∈ neighbors v r p) : distance p q ≤ r := by
  have hw := ((neighbor_iff _ _ _ _).mp he).2.2
  simp only [window, Finset.mem_product, Finset.mem_Icc] at hw
  exact max_le (abs_le.mpr hw.1) (abs_le.mpr hw.2)

theorem distance_triangle (p q t : Grid h w) : distance p t ≤ distance p q + distance q t := by
  have row : (offset p t).1 = (offset p q).1 + (offset q t).1 := by simp [offset]
  have col : (offset p t).2 = (offset p q).2 + (offset q t).2 := by simp [offset]
  unfold distance
  apply max_le
  · rw [row]; exact (abs_add_le ..).trans (add_le_add (le_max_left ..) (le_max_left ..))
  · rw [col]; exact (abs_add_le ..).trans (add_le_add (le_max_right ..) (le_max_right ..))

theorem local_hop_distance {v : Finset (Grid h w)} {r k : ℕ} {p q : Grid h w}
    (walk : LocalPath v r k p q) : distance p q ≤ (k : ℤ) * r := by
  induction walk with
  | here _ => simp [distance, offset]
  | @step k a b c _ edge ih =>
    calc
      distance a c ≤ distance a b + distance b c := distance_triangle ..
      _ ≤ (k : ℤ) * r + r := add_le_add ih (local_step_distance _ _ edge)
      _ = _ := by push_cast; ring

/-- A one-step-closed set contains the endpoint of every local walk from it. -/
theorem closed_under_local_paths {v c : Finset (Grid h w)} {r k : ℕ} {a b : Grid h w}
    (closed : ∀ p ∈ c, ∀ q ∈ neighbors v r p, q ∈ c) (walk : LocalPath v r k a b)
    (ha : a ∈ c) : b ∈ c := by
  induction walk with
  | here _ => exact ha
  | step _ edge ih => exact closed _ (ih ha) _ edge

/-- Masking the middle of a 1-by-3 radius-one grid permanently disconnects its ends. -/
theorem masked_gap_all_depths (k : ℕ) :
    ¬ LocalPath ({(0,0),(0,2)} : Finset (Grid 1 3)) 1 k (0,0) (0,2) := by
  intro walk
  have closure : ∀ p ∈ ({(0,0)} : Finset (Grid 1 3)),
      ∀ q ∈ neighbors ({(0,0),(0,2)} : Finset (Grid 1 3)) 1 p, q ∈ ({(0,0)} : Finset (Grid 1 3)) := by
    intro p hp q he; simp only [Finset.mem_singleton] at hp ⊢; subst p
    have edge := ((neighbor_iff _ _ _ _).mp he)
    simp only [Finset.mem_insert, Finset.mem_singleton] at edge
    rcases edge.2.1 with hq | hq
    · exact hq
    · subst q; have hw := edge.2.2; exact False.elim ((by decide : ¬ offset ((0,0) : Grid 1 3) (0,2) ∈ window 1) hw)
  have hh := closed_under_local_paths closure walk (Finset.mem_singleton_self _)
  exact (by decide : ((0,2) : Grid 1 3) ∉ ({(0,0)} : Finset (Grid 1 3))) hh

end FMMJEPA.Spatial

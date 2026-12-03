import FMMJEPA.Geometry

namespace FMMJEPA

variable {s h w : ℕ}

def visibleCells (layout : SlotLayout s h w) : Finset (Grid h w) :=
  Finset.univ.biUnion (fun i => (layout i).toFinset)

/-- Padded slots have no incident edges. When two slots are valid, use their
physical grid coordinates rather than their ordinal positions in the sequence. -/
def slotNeighbors (layout : SlotLayout s h w) (r : ℕ) (i : Fin s) : Finset (Fin s) :=
  Finset.univ.filter (fun j => (match layout i, layout j with
    | some p, some q => decide (offset p q ∈ window r)
    | _, _ => false) = true)

theorem slot_edge_iff (layout : SlotLayout s h w) (r : ℕ) (i j : Fin s) :
    j ∈ slotNeighbors layout r i ↔ ∃ p q, layout i = some p ∧ layout j = some q ∧ offset p q ∈ window r := by
  cases hi : layout i <;> cases hj : layout j <;> simp [slotNeighbors, hi, hj]

theorem slot_max_neighbors (layout : SlotLayout s h w) (hu : UniqueVisible layout)
    (r : ℕ) (i : Fin s) : (slotNeighbors layout r i).card ≤ (2*r+1)^2 := by
  classical
  cases hi : layout i with
  | none =>
    have he : slotNeighbors layout r i = ∅ := by ext j; simp [slot_edge_iff, hi]
    simp [he]
  | some p =>
    have present {j : Fin s} {q : Grid h w} (hj : layout j = some q) : q ∈ visibleCells layout := by
      apply Finset.mem_biUnion.mpr ⟨j, Finset.mem_univ _, ?_⟩
      simp [hj]
    apply le_trans _ (max_neighbors (visibleCells layout) r p)
    refine Finset.card_le_card_of_injOn (fun j => (layout j).getD p) ?_ ?_
    · intro j hj
      obtain ⟨p',q,hp',hq,ho⟩ := (slot_edge_iff layout r i j).mp hj
      have hp : p = p' := Option.some.inj (hi.symm.trans hp')
      subst p'
      simpa [hq] using (neighbor_iff _ r p q).mpr ⟨present hi, present hq, ho⟩
    · intro j hj k hk he
      obtain ⟨_,q,_,hq,_⟩ := (slot_edge_iff layout r i j).mp hj
      obtain ⟨_,t,_,ht,_⟩ := (slot_edge_iff layout r i k).mp hk
      have hqt : q = t := by simpa [hq, ht] using he
      exact hu j k q hq (hqt ▸ ht)

/-- Exact scatter/gather membership invariant for unique occupied cells. The
reverse index points to the same edge with source and destination interchanged. -/
theorem slot_reverse_index (layout : SlotLayout s h w) (r : ℕ) (i j : Fin s)
    (he : j ∈ slotNeighbors layout r i) : i ∈ slotNeighbors layout r j ∧
    ∃ p q, layout i = some p ∧ layout j = some q ∧
      offsetIndex r (offset q p) = (2 * (r : ℤ)+1)^2-1-offsetIndex r (offset p q) := by
  obtain ⟨p,q,hp,hq,hw⟩ := (slot_edge_iff layout r i j).mp he
  have hw' : offset q p ∈ window r := by
    simp only [offset, window, Finset.mem_product, Finset.mem_Icc] at hw ⊢
    rcases hw with ⟨⟨a,b⟩,c,d⟩; exact ⟨⟨by omega,by omega⟩,by omega,by omega⟩
  refine ⟨(slot_edge_iff layout r j i).mpr ⟨q,p,hq,hp,hw'⟩, p,q,hp,hq,?_⟩
  have := reverse_offset_index r p q
  omega

end FMMJEPA

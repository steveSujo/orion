-- Formal verification of orion-core-verified pointwise Version ordering and LwwSlot::merge.
-- Zero sorry; uses only Lean 4 core Init.

structure Version where
  timestampMs : Nat
  counter : Nat
  nodeId : Nat
  deriving DecidableEq, Repr

def versionLt (a b : Version) : Prop :=
  a.timestampMs < b.timestampMs ∨
  (a.timestampMs = b.timestampMs ∧ a.counter < b.counter) ∨
  (a.timestampMs = b.timestampMs ∧ a.counter = b.counter ∧ a.nodeId < b.nodeId)

instance : DecidableRel versionLt := fun a b => by
  unfold versionLt
  infer_instance

theorem versionLt_irrefl (a : Version) : ¬ versionLt a a := by
  intro h
  rcases h with h | ⟨_, h⟩ | ⟨_, _, h⟩ <;> omega

theorem versionLt_trans (a b c : Version) :
    versionLt a b → versionLt b c → versionLt a c := by
  intro hab hbc
  rcases hab with h1 | ⟨e1, h1⟩ | ⟨e1, e2, h1⟩ <;>
  rcases hbc with h2 | ⟨f1, h2⟩ | ⟨f1, f2, h2⟩
  · left; omega
  · left; omega
  · left; omega
  · left; omega
  · right; left; constructor <;> omega
  · right; left; constructor <;> omega
  · left; omega
  · right; left; constructor <;> omega
  · right; right; constructor; omega; constructor <;> omega

theorem version_total_order (a b : Version) :
    versionLt a b ∨ a = b ∨ versionLt b a := by
  by_cases h1 : a.timestampMs < b.timestampMs
  · exact Or.inl (Or.inl h1)
  · by_cases h2 : b.timestampMs < a.timestampMs
    · exact Or.inr (Or.inr (Or.inl h2))
    · have ht : a.timestampMs = b.timestampMs := by omega
      by_cases c1 : a.counter < b.counter
      · exact Or.inl (Or.inr (Or.inl ⟨ht, c1⟩))
      · by_cases c2 : b.counter < a.counter
        · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨ht.symm, c2⟩)))
        · have hc : a.counter = b.counter := by omega
          by_cases n1 : a.nodeId < b.nodeId
          · exact Or.inl (Or.inr (Or.inr ⟨ht, hc, n1⟩))
          · by_cases n2 : b.nodeId < a.nodeId
            · exact Or.inr (Or.inr (Or.inr (Or.inr ⟨ht.symm, hc.symm, n2⟩)))
            · have hn : a.nodeId = b.nodeId := by omega
              cases a; cases b; simp_all

structure LwwSlot where
  version : Version
  isTombstone : Bool
  payloadHash : Nat
  deriving DecidableEq, Repr

def boolLt (a b : Bool) : Prop := a = false ∧ b = true

instance : DecidableRel boolLt := fun a b => by
  unfold boolLt
  infer_instance

def slotLt (a b : LwwSlot) : Prop :=
  versionLt a.version b.version ∨
  (a.version = b.version ∧ boolLt a.isTombstone b.isTombstone) ∨
  (a.version = b.version ∧ a.isTombstone = b.isTombstone ∧ a.payloadHash < b.payloadHash)

instance : DecidableRel slotLt := fun a b => by
  unfold slotLt
  infer_instance

theorem slotLt_irrefl (a : LwwSlot) : ¬ slotLt a a := by
  intro h
  rcases h with hv | ⟨_, hb⟩ | ⟨_, _, hp⟩
  · exact versionLt_irrefl a.version hv
  · cases a.isTombstone <;> simp [boolLt] at hb
  · omega

theorem slotLt_trans (a b c : LwwSlot) :
    slotLt a b → slotLt b c → slotLt a c := by
  intro hab hbc
  rcases hab with hv1 | ⟨ev1, hb1⟩ | ⟨ev1, eb1, hp1⟩ <;>
  rcases hbc with hv2 | ⟨ev2, hb2⟩ | ⟨ev2, eb2, hp2⟩
  · exact Or.inl (versionLt_trans _ _ _ hv1 hv2)
  · left; rw [← ev2]; exact hv1
  · left; rw [← ev2]; exact hv1
  · left; rw [ev1]; exact hv2
  · cases ha : a.isTombstone <;> cases hb : b.isTombstone <;> cases hc : c.isTombstone <;>
    simp_all [boolLt]
  · right; left; constructor; rw [ev1, ev2]; rw [← eb2]; exact hb1
  · left; rw [ev1]; exact hv2
  · right; left; constructor; rw [ev1, ev2]; rw [eb1]; exact hb2
  · right; right; constructor; rw [ev1, ev2]; constructor; rw [eb1, eb2]; omega

theorem slot_total_order (a b : LwwSlot) :
    slotLt a b ∨ a = b ∨ slotLt b a := by
  rcases version_total_order a.version b.version with hv1 | ev | hv2
  · exact Or.inl (Or.inl hv1)
  · by_cases hb1 : boolLt a.isTombstone b.isTombstone
    · exact Or.inl (Or.inr (Or.inl ⟨ev, hb1⟩))
    · by_cases hb2 : boolLt b.isTombstone a.isTombstone
      · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨ev.symm, hb2⟩)))
      · have eb : a.isTombstone = b.isTombstone := by
          cases ha : a.isTombstone <;> cases hb : b.isTombstone <;> simp_all [boolLt]
        by_cases hp1 : a.payloadHash < b.payloadHash
        · exact Or.inl (Or.inr (Or.inr ⟨ev, eb, hp1⟩))
        · by_cases hp2 : b.payloadHash < a.payloadHash
          · exact Or.inr (Or.inr (Or.inr (Or.inr ⟨ev.symm, eb.symm, hp2⟩)))
          · have ep : a.payloadHash = b.payloadHash := by omega
            cases a; cases b; simp_all
  · exact Or.inr (Or.inr (Or.inl hv2))

def LwwSlot.merge (a b : LwwSlot) : LwwSlot :=
  if slotLt a b then b else a

theorem lwwSlot_merge_idem (a : LwwSlot) :
    LwwSlot.merge a a = a := by
  simp [LwwSlot.merge, slotLt_irrefl a]

theorem lwwSlot_merge_comm (a b : LwwSlot) :
    LwwSlot.merge a b = LwwSlot.merge b a := by
  rcases slot_total_order a b with hab | rfl | hba
  · have hnot : ¬ slotLt b a := fun h => slotLt_irrefl a (slotLt_trans a b a hab h)
    simp [LwwSlot.merge, hab, hnot]
  · rfl
  · have hnot : ¬ slotLt a b := fun h => slotLt_irrefl b (slotLt_trans b a b hba h)
    simp [LwwSlot.merge, hba, hnot]

theorem lwwSlot_merge_assoc (a b c : LwwSlot) :
    LwwSlot.merge a (LwwSlot.merge b c) = LwwSlot.merge (LwwSlot.merge a b) c := by
  by_cases hbc : slotLt b c
  · by_cases hab : slotLt a b
    · have hac : slotLt a c := slotLt_trans a b c hab hbc
      simp [LwwSlot.merge, hbc, hab, hac]
    · by_cases hac : slotLt a c
      · simp [LwwSlot.merge, hbc, hab, hac]
      · simp [LwwSlot.merge, hbc, hab, hac]
  · by_cases hab : slotLt a b
    · simp [LwwSlot.merge, hbc, hab]
    · by_cases hac : slotLt a c
      · have hbc_contra : slotLt b c := by
          rcases slot_total_order a b with h1 | rfl | h2
          · contradiction
          · exact hac
          · exact slotLt_trans b a c h2 hac
        contradiction
      · simp [LwwSlot.merge, hbc, hab, hac]

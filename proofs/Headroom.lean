import Std

/- A rank represents a finite stored depth. Equal stored values share a rank.
   Each list is the original order at ONE sample. It contains every opaque
   fragment surviving coverage, alpha and clip, whether or not it wins depth.
   A color can be a whole tuple of shader outputs. No operation reorders it. -/
namespace Headroom
structure Pixel (α : Type) where
  z : Nat
  color : α
  deriving DecidableEq

variable {α : Type}

def write (p f : Pixel α) := if f.z < p.z then f else p

-- Any common future fragment strictly nearer than both incumbents erases
-- their influence. Even when equal-depth fragments have different colors.
theorem forget (fs : List (Pixel α)) (w : Pixel α) (p q : Pixel α)
    (present : w ∈ fs) (hp : w.z < p.z) (hq : w.z < q.z) :
    fs.foldl write p = fs.foldl write q := by
  induction fs generalizing p q with
  | nil => simp at present
  | cons x xs ih =>
    rw [List.foldl_cons, List.foldl_cons]
    by_cases near : x.z ≤ w.z
    · have a : x.z < p.z := by omega
      have b : x.z < q.z := by omega
      simp [write, a, b]
    · have tail : w ∈ xs := by
        rcases List.mem_cons.mp present with e | e
        · exact False.elim (near (by rw [e]; exact Nat.le_refl _))
        · exact e
      apply ih _ _ tail <;> unfold write <;> split <;> omega

-- 'trial' is the already-rounded proposed fragment depth, not an ideal
-- real-number perturbation. A tie or reversal falls back to far.
def guardZ (far z trial : Nat) : Nat :=
  if z < trial then trial else far

def valid (far : Nat) (fs : List (Pixel α)) (d : Nat) :=
  far ≤ d ∨ ∃ w ∈ fs, w.z < d

theorem guarded (far : Nat) (fs : List (Pixel α)) (f : Pixel α)
    (mem : f ∈ fs) (trial : Nat) : valid far fs (guardZ far f.z trial) := by
  unfold guardZ
  split
  · exact Or.inr ⟨f, mem, by assumption⟩
  · exact Or.inl (Nat.le_refl _)

theorem min_valid (far : Nat) (fs : List (Pixel α)) (ds : List Nat)
    (each : ∀ d ∈ ds, valid far fs d) (a : Nat) (init : valid far fs a) :
    valid far fs (ds.foldl min a) ∧ ds.foldl min a ≤ a := by
  induction ds generalizing a with
  | nil => exact ⟨init, Nat.le_refl _⟩
  | cons x xs ih =>
    rw [List.forall_mem_cons] at each
    have v : valid far fs (min a x) := by
      rcases Nat.le_total a x with h | h
      · rwa [Nat.min_eq_left h]
      · rw [Nat.min_eq_right h]; exact each.1
    have r := ih each.2 (min a x) v
    exact ⟨r.1, Nat.le_trans r.2 (Nat.min_le_left _ _)⟩

-- Arbitrarily many occluders, any order, any subset. No optimization is
-- promised when the bounds never reject a fragment.
theorem same_pixel (p : Pixel α) (fs : List (Pixel α)) (ds : List Nat)
    (each : ∀ d ∈ ds, valid p.z fs d) :
    fs.foldl write {p with z := ds.foldl min p.z} = fs.foldl write p := by
  have r := min_valid p.z fs ds each p.z (Or.inl (Nat.le_refl _))
  rcases r.1 with high | ⟨w,mem,low⟩
  · rw [Nat.le_antisymm r.2 high]
  · exact forget fs w _ _ mem low (Nat.lt_of_lt_of_le low r.2)

-- Count only successful strict depth tests in the original COLOR pass.
-- A GPU can run a shader before the test, and the primer has its own cost.
def writes (fs : List (Pixel α)) (z : Nat) : Nat :=
  match fs with
  | [] => 0
  | f :: rest => (if f.z < z then 1 else 0) + writes rest (min z f.z)

theorem fewer_or_equal (fs : List (Pixel α)) (a b : Nat) (le : a ≤ b) :
    writes fs a ≤ writes fs b := by
  induction fs generalizing a b with
  | nil => simp [writes]
  | cons f rest ih =>
    simp only [writes]
    have next := ih (min a f.z) (min b f.z) (by omega)
    split <;> split <;> omega

-- A first, farther surface that originally passed gives a strict saving.
theorem fewer (f : Pixel α) (fs : List (Pixel α)) (a b : Nat)
    (skip : a ≤ f.z) (was : f.z < b) :
    writes (f :: fs) a < writes (f :: fs) b := by
  simp [writes, was, Nat.not_lt.mpr skip]
  have next := fewer_or_equal fs (min a f.z) (min b f.z) (by omega)
  omega

-- Each candidate consists of an actual surviving fragment and an arbitrary
-- rounded trial depth. The candidate order may differ and may repeat or
-- omit fragments. The original color list, in contrast, is identical.
def bounds (far : Nat) (cs : List (Pixel α × Nat)) :=
  cs.map fun (f, t) => guardZ far f.z t

theorem headroom (p : Pixel α) (fs : List (Pixel α)) (cs : List (Pixel α × Nat))
    (real : ∀ c ∈ cs, c.1 ∈ fs) :
    let d := (bounds p.z cs).foldl min p.z
    fs.foldl write {p with z := d} = fs.foldl write p ∧ writes fs d ≤ writes fs p.z := by
  have ok : ∀ d ∈ bounds p.z cs, valid p.z fs d := by
    intro d mem
    obtain ⟨⟨f,t⟩, member, rfl⟩ := List.mem_map.mp mem
    exact guarded p.z fs f (real (f,t) member) t
  exact ⟨same_pixel p fs _ ok,
    fewer_or_equal fs _ p.z (min_valid p.z fs _ ok p.z (Or.inl (Nat.le_refl _))).2⟩

-- Three writes become one. The first of the two equal-depth colors wins.
example :
    let fs := [Pixel.mk 8 1, ⟨6, 2⟩, ⟨4, 3⟩, ⟨4, 4⟩]
    let d := (bounds 9 [(Pixel.mk 4 4, 5)]).foldl min 9
    writes fs 9 = 3 ∧ writes fs d = 1 ∧ fs.foldl write ⟨d, 0⟩ = ⟨4, 3⟩ := by decide

-- No headroom, or a clipped occluder, can hide the only visible surface.
example : [Pixel.mk 5 true].foldl write ⟨5, false⟩ ≠
    [Pixel.mk 5 true].foldl write ⟨9, false⟩ := by decide
example : [Pixel.mk 5 true].foldl write ⟨guardZ 9 2 3, false⟩ ≠
    [Pixel.mk 5 true].foldl write ⟨9, false⟩ := by decide

#print axioms headroom
#print axioms fewer
end Headroom

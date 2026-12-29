import Std

/- Ordered endpoint model for scrim-physics. Each axis uses the ranks of the
   endpoints in a finite input. Equal coordinates, including signed zeros,
   share a rank. Entity IDs are ranks in canonical entity order. -/
namespace Broadphase

structure Interval where
  lo : Nat
  hi : Nat
  valid : lo ≤ hi

structure Body where
  id : Nat
  x : Interval
  y : Interval
  z : Interval

inductive Axis where | x | z

def primary (axis : Axis) (b : Body) := match axis with
  | .x => b.x
  | .z => b.z

def cross (axis : Axis) (b : Body) := match axis with
  | .x => b.z
  | .z => b.x

def overlaps (a b : Interval) : Bool := decide (a.lo ≤ b.hi ∧ b.lo ≤ a.hi)

def hit (a b : Body) : Bool := overlaps a.x b.x && overlaps a.y b.y && overlaps a.z b.z

abbrev Pair := Nat × Nat

def emit (a b : Body) : List Pair :=
  if hit a b then [(min a.id b.id, max a.id b.id)] else []

theorem emit_symm (a b : Body) : emit a b = emit b a := by
  have comm (s t : Interval) : overlaps s t = overlaps t s := by
    simp [overlaps, and_comm]
  unfold emit hit
  rw [comm a.x b.x, comm a.y b.y, comm a.z b.z, Nat.min_comm, Nat.max_comm]

-- Enumerate a pair exactly once, without sorting endpoints or stopping early.
def exhaustive : List Body → List Pair
  | [] => []
  | a :: rest => rest.flatMap (emit a) ++ exhaustive rest

theorem exhaustive_perm {as bs : List Body} (p : as.Perm bs) :
    (exhaustive as).Perm (exhaustive bs) := by
  induction p with
  | nil => exact .refl _
  | cons a p ih => exact (p.flatMap_right (emit a)).append ih
  | swap a b tail =>
    simp only [exhaustive, List.flatMap_cons, List.append_assoc]
    rw [emit_symm b a]
    exact List.Perm.append_left _ (List.perm_append_comm_assoc _ _ _)
  | trans _ _ ih ih' => exact ih.trans ih'

def before (axis : Axis) (a b : Body) : Prop :=
  (primary axis a).lo ≤ (primary axis b).lo

def visit (axis : Axis) (a b : Body) : List Pair :=
  if overlaps a.y b.y && overlaps (cross axis a) (cross axis b)
    then [(min a.id b.id, max a.id b.id)] else []

-- The inner loop breaks on a strict gap. A touching face still qualifies.
def row (axis : Axis) (a : Body) : List Body → List Pair
  | [] => []
  | b :: bs => if (primary axis a).hi < (primary axis b).lo then []
                else visit axis a b ++ row axis a bs

def sweep (axis : Axis) : List Body → List Pair
  | [] => []
  | a :: rest => row axis a rest ++ sweep axis rest

theorem gap (axis : Axis) (a b : Body)
    (h : (primary axis a).hi < (primary axis b).lo) : emit a b = [] := by
  cases axis <;> simp only [primary] at h
  · have hx : overlaps a.x b.x = false := by simp [overlaps, Nat.not_le_of_lt h]
    simp [emit, hit, hx]
  · have hz : overlaps a.z b.z = false := by simp [overlaps, Nat.not_le_of_lt h]
    simp [emit, hit, hz]

theorem active (axis : Axis) (a b : Body) (h : before axis a b)
    (hn : ¬(primary axis a).hi < (primary axis b).lo) :
    visit axis a b = emit a b := by
  have h1 := Nat.le_trans h (primary axis b).valid
  have yes : overlaps (primary axis a) (primary axis b) = true := by
    simp [overlaps, h1, Nat.le_of_not_gt hn]
  cases axis <;> simp only [primary] at yes
  · simp [visit, cross, emit, hit, yes]
  · simp [visit, cross, emit, hit, yes, Bool.and_comm]

theorem row_exact (axis : Axis) (a : Body) (bs : List Body)
    (sorted : (a :: bs).Pairwise (before axis)) :
    row axis a bs = bs.flatMap (emit a) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    obtain ⟨ha,hbs⟩ := List.pairwise_cons.mp sorted
    obtain ⟨hb,hrest⟩ := List.pairwise_cons.mp hbs
    rw [row, List.flatMap_cons]
    split
    · rename_i hgap
      have empty : bs.flatMap (emit a) = [] := by
        apply List.flatMap_eq_nil_iff.mpr
        intro c hc
        exact gap axis a c (Nat.lt_of_lt_of_le hgap (hb c hc))
      rw [gap axis a b hgap,empty]; rfl
    · rename_i activePair
      rw [active axis a b (ha b (by simp)) activePair]
      exact congrArg (List.append (emit a b)) (ih (List.pairwise_cons.mpr
        ⟨fun c hc => ha c (List.mem_cons_of_mem b hc), hrest⟩))

theorem sweep_exact (axis : Axis) (xs : List Body) (sorted : xs.Pairwise (before axis)) :
    sweep axis xs = exhaustive xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    rw [sweep, exhaustive, row_exact axis a xs sorted, ih (List.pairwise_cons.mp sorted).2]

def lex (a b : Pair) : Prop := a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 ≤ b.2)

-- Model the two sort calls by their contracts. No implementation of a sort is assumed.
theorem same_ordered_pairs (xs zs : List Body) (outX outZ : List Pair)
    (same : xs.Perm zs)
    (sx : xs.Pairwise (before .x)) (sz : zs.Pairwise (before .z))
    (px : outX.Perm (sweep .x xs)) (pz : outZ.Perm (sweep .z zs))
    (ox : outX.Pairwise lex) (oz : outZ.Pairwise lex) : outX = outZ := by
  rw [sweep_exact .x xs sx] at px
  rw [sweep_exact .z zs sz] at pz
  apply List.Perm.eq_of_pairwise _ ox oz (px.trans ((exhaustive_perm same).trans pz.symm))
  intro a b _ _ ab ba
  unfold lex at ab ba
  apply Prod.ext <;> omega

-- Stop just before the first strict gap. This list includes touching boxes.
def prefixBeforeGap (axis : Axis) (a : Body) (bs : List Body) : List Body :=
  bs.takeWhile (fun b => decide ((primary axis b).lo ≤ (primary axis a).hi))

theorem row_visits (axis : Axis) (a : Body) (bs : List Body) :
    row axis a bs = (prefixBeforeGap axis a bs).flatMap (visit axis a) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    unfold prefixBeforeGap at *
    by_cases h : (primary axis a).hi < (primary axis b).lo
    · simp [row, h, Nat.not_le_of_lt h]
    · simp [row, h, Nat.le_of_not_gt h, ih]

-- The sorted window check rules out position k in a zero-based suffix.
theorem bounded_row (a : Body) (bs : List Body) (k : Nat)
    (guard : ∀ h : k < bs.length, a.z.hi < bs[k].z.lo) :
    (prefixBeforeGap .z a bs).length ≤ k := by
  induction bs generalizing k with
  | nil => simp [prefixBeforeGap]
  | cons b bs ih =>
    cases k with
    | zero =>
      have gap : a.z.hi < b.z.lo := guard (by simp)
      simp [prefixBeforeGap, primary, Nat.not_le_of_lt gap]
    | succ k =>
      have tail := ih k (by
        intro h
        have bound := guard (by simpa using h)
        simpa using bound)
      simp only [prefixBeforeGap, primary] at *
      by_cases h : b.z.lo ≤ a.z.hi <;> simp [h, tail]

-- An active candidate yields either zero or one pair.
theorem emitted_le_candidates (a : Body) (bs : List Body) :
    (row .z a bs).length ≤ (prefixBeforeGap .z a bs).length := by
  induction bs with
  | nil => simp [row, prefixBeforeGap]
  | cons b bs ih =>
    simp only [prefixBeforeGap, primary] at *
    by_cases h : a.z.hi < b.z.lo
    · simp [row, primary, h]
    · have activeZ := Nat.le_of_not_gt h
      have one : (visit .z a b).length ≤ 1 := by
        unfold visit
        split <;> simp
      simp [row, primary, h, activeZ]
      omega

def guarded (k : Nat) : List Body → Prop
  | [] => True
  | a :: bs => (∀ h : k < bs.length, a.z.hi < bs[k].z.lo) ∧ guarded k bs

-- This bound applies before canonical sorting. The sort preserves length.
theorem bounded_output (xs : List Body) (k : Nat) (valid : guarded k xs) :
    (sweep .z xs).length ≤ xs.length * k := by
  induction xs with
  | nil => simp [sweep]
  | cons a bs ih =>
    obtain ⟨h, rest⟩ := valid
    rw [sweep, List.length_append, List.length_cons, Nat.succ_mul, Nat.add_comm (bs.length * k)]
    exact Nat.add_le_add (Nat.le_trans (emitted_le_candidates a bs) (bounded_row a bs k h)) (ih rest)

-- Count only the pairs that reach the remaining-axis checks. A failed
-- primary-axis test stops the row and is excluded on both paths.
def visits (axis : Axis) : List Body → Nat
  | [] => 0
  | a :: bs => (prefixBeforeGap axis a bs).length + visits axis bs

theorem visits_z (xs : List Body) (k : Nat) (valid : guarded k xs) :
    visits .z xs ≤ xs.length * k := by
  induction xs with
  | nil => simp [visits]
  | cons a bs ih =>
    obtain ⟨h, rest⟩ := valid
    rw [visits, List.length_cons, Nat.succ_mul, Nat.add_comm (bs.length * k)]
    exact Nat.add_le_add (bounded_row a bs k h) (ih rest)

theorem visits_x (xs : List Body) (p : Nat)
    (common : ∀ a ∈ xs, a.x.lo ≤ p ∧ p ≤ a.x.hi) :
    2 * visits .x xs + xs.length = xs.length * xs.length := by
  induction xs with
  | nil => simp [visits]
  | cons a bs ih =>
    have inside := (common a (by simp)).2
    have tail : ∀ b ∈ bs, b.x.lo ≤ p ∧ p ≤ b.x.hi :=
      fun b hb => common b (List.mem_cons_of_mem a hb)
    have full : bs.takeWhile (fun b => decide (b.x.lo ≤ a.x.hi)) = bs := by
      have ok : ∀ b ∈ bs, decide (b.x.lo ≤ a.x.hi) = true :=
        fun b hb => decide_eq_true (Nat.le_trans (tail b hb).1 inside)
      simpa using List.takeWhile_append_of_pos (l₂ := [])
        (p := fun (b : Body) => decide (b.x.lo ≤ a.x.hi)) ok
    specialize ih tail
    rw [visits]
    change 2 * ((bs.takeWhile (fun b => decide (b.x.lo ≤ a.x.hi))).length + visits .x bs)
      + (a :: bs).length = (a :: bs).length * (a :: bs).length
    rw [full]
    simp only [List.length_cons, Nat.succ_mul, Nat.mul_succ]
    omega

-- For the selector's least favorable accepted size, 512 entries, the bound
-- limits the Z visits to 4 / 511 of the X visits.
theorem visit_reduction (xs zs : List Body) (p k : Nat)
    (same : xs.Perm zs) (common : ∀ a ∈ xs, a.x.lo ≤ p ∧ p ≤ a.x.hi)
    (valid : guarded k zs) (large : 512 ≤ xs.length) (limit : k ≤ xs.length / 256) :
    511 * visits .z zs ≤ 4 * visits .x xs := by
  have x := visits_x xs p common
  have z := visits_z zs k valid
  rw [← same.length_eq] at z
  have hk : k * 256 ≤ xs.length := by omega
  have cap := Nat.mul_le_mul_left xs.length hk
  rw [← Nat.mul_assoc] at cap
  have size := Nat.mul_le_mul_left xs.length large
  rw [Nat.mul_comm xs.length 512] at size
  omega

#print axioms row_visits
#print axioms visit_reduction
#print axioms bounded_row
#print axioms bounded_output
#print axioms same_ordered_pairs
end Broadphase

import Std

/-!
Suffix Sweep. A word of obstacles in entity order. A contact can change
the query point discontinuously. Excluding an index is a promise about
the *current* point only. On contact discard the old word, recompute from
the new point and remove the entire consumed prefix. Never restart the
word and never reuse the old exclusions.

State can contain the surface point, position, any-push flag, ordered
transcript and an absorbing error. A Lean hit means a state update, including a
change to a fixed-query accumulator. In Rust the callback's Option only
signals a point refresh. Updating steer or maximum overlap and returning
Ok(None) corresponds to a hit with refresh = false.
-/
namespace SuffixSweep
abbrev Word := BitVec 64

def afterSlot (w : Word) (i : Nat) :=
  w &&& ((BitVec.allOnes 64 <<< i) <<< 1)

theorem after_bit (w : Word) (i j : Nat) (hj : j < 64) :
    (afterSlot w i).getLsbD j = true ↔ i < j ∧ w.getLsbD j = true := by
  simp only [afterSlot, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft,
    BitVec.getLsbD_allOnes, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq,
    decide_eq_false_iff_not]
  constructor
  · rintro ⟨h, _⟩
    exact ⟨by omega,h⟩
  · rintro ⟨h,b⟩
    exact ⟨b, by repeat' first | omega | constructor⟩

variable {S : Type} (contact : S → Nat → Option S) (mask : S → Word)

def advance (s : S) (i : Nat) : S := (contact s i).getD s

def scan : Nat → Nat → S → S
  | 0, _, s => s
  | n+1, k, s => scan n (k+1) (advance contact s k)

-- A second, independent way to price the scan. Walk *every* slot in
-- order and count its membership in the mask at the instant we reach it.
-- This definition never reads pending bits, clears a word or searches it.
def charge : Nat → Nat → S → Nat
  | 0, _, _ => 0
  | n+1, k, s =>
    (if (mask s).getLsbD k then 1 else 0) +
      charge n (k+1) (advance contact s k)

-- The pending word equals the candidate mask restricted to the unused suffix.
-- The candidate mask itself can still include false positives.
variable (stop : Nat)

def Bound : Prop := ∀ s i, i < 64 → (mask s).getLsbD i = true → i < stop

def covers (s : S) (k : Nat) (w : Word) : Prop :=
  ∀ i, i < 64 → (w.getLsbD i = true → k ≤ i ∧ i < stop ∧ (mask s).getLsbD i = true) ∧
    (k ≤ i → (mask s).getLsbD i = true → w.getLsbD i = true)

def Sound : Prop := ∀ s i, i < 64 → contact s i ≠ none → (mask s).getLsbD i = true

-- In the fixed-point scans a contact changes only the accumulator.
-- There is no reason to refresh a constant mask after such a write.
variable (refresh : Bool)

def sweep : Nat → Word → S → S × Nat
  | 0, _, s => (s,0)
  | n+1, w, s =>
    if w = 0 then (s,0)
    else
      let i := w.ctz.toNat
      let hit := contact s i
      let next := hit.getD s
      let updated := if refresh && hit.isSome then mask next else w
      let result := sweep n (afterSlot updated i) next
      (result.1, 1 + result.2)

theorem skipGap (s : S) (k j : Nat) (kj : k ≤ j) (hj : j ≤ stop)
    (blind : ∀ i, k ≤ i → i < j → contact s i = none)
    (empty : ∀ i, k ≤ i → i < j → (mask s).getLsbD i ≠ true) :
    scan contact (stop-k) k s = scan contact (stop-j) j s ∧
    charge contact mask (stop-k) k s = charge contact mask (stop-j) j s := by
  suffices ∀ n k, n = j - k → k ≤ j →
      (∀ i, k ≤ i → i < j → contact s i = none) →
      (∀ i, k ≤ i → i < j → (mask s).getLsbD i ≠ true) →
      scan contact (stop-k) k s = scan contact (stop-j) j s ∧
      charge contact mask (stop-k) k s = charge contact mask (stop-j) j s from
    this (j-k) k rfl kj blind empty
  intro n
  induction n with
  | zero =>
    intro l eq le _ _
    simp [show l = j by omega]
  | succ n ih =>
    intro l eq le inactive absent
    rw [show stop-l = stop-(l+1)+1 by omega, scan, charge,
      ite_eq_right (absent l (by omega) (by omega)), Nat.zero_add,
      advance, inactive l (by omega) (by omega)]
    exact ih (l+1) (by omega) (by omega)
      (fun i h => inactive i (by omega)) (fun i h => absent i (by omega))

def Stable : Prop := refresh = false → ∀ a b, mask a = mask b

theorem sweep_exact (length : stop ≤ 64) (bound : Bound mask stop)
    (valid : Sound contact mask) (fixed : Stable mask refresh)
    (fuel : Nat) (s : S) (k : Nat)
    (w : Word) (enough : stop-k ≤ fuel) (lo : k ≤ stop) (inv : covers mask stop s k w) :
    (sweep contact mask refresh fuel w s).1 = scan contact (stop-k) k s ∧
    (sweep contact mask refresh fuel w s).2 ≤ stop-k ∧
    (sweep contact mask refresh fuel w s).2 = charge contact mask (stop-k) k s := by
  induction fuel generalizing k w s with
  | zero =>
    simp [sweep, show stop-k = 0 by omega, scan, charge]
  | succ n ih =>
    by_cases zero : w = 0
    · have empty : ∀ i, k ≤ i → i < stop → (mask s).getLsbD i ≠ true := by
        intro i hk hi h
        have yes := (inv i (by omega)).2 hk h
        simp [zero] at yes
      have quiet : ∀ i, k ≤ i → i < stop → contact s i = none := by
        intro i hk hi
        exact Classical.byContradiction fun h => empty i hk hi (valid s i (by omega) h)
      obtain ⟨skip,free⟩ := skipGap contact mask stop s k stop lo (Nat.le_refl _) quiet empty
      rw [skip,free]
      simp [sweep, zero, scan, charge]
    let i := w.ctz.toNat
    have bit : w.getLsbD i = true := BitVec.getLsbD_true_ctz_of_ne_zero zero
    have hi : i < 64 := by
      have h := BitVec.ctz_lt_iff_ne_zero.mpr zero
      exact (show w.ctz.toNat < (64 : Word).toNat from h)
    obtain ⟨hk,upper,selected⟩ := (inv i hi).1 bit
    have empty : ∀ j, k ≤ j → j < i → (mask s).getLsbD j ≠ true := by
      intro j hj hji h
      have yes := (inv j (by omega)).2 hj h
      have no := BitVec.getLsbD_false_of_lt_ctz (x := w) hji
      rw [yes] at no
      contradiction
    have quiet : ∀ j, k ≤ j → j < i → contact s j = none := by
      intro j hj hji
      exact Classical.byContradiction fun h => empty j hj hji (valid s j (by omega) h)
    let next := advance contact s i
    let used := if refresh && (contact s i).isSome then mask next else w
    have keep : covers mask stop next (i+1) (afterSlot used i) := by
      intro j hj
      rw [after_bit _ _ _ hj]
      have eq (later : i < j) : used.getLsbD j = true ↔ (mask next).getLsbD j = true := by
        dsimp only [used]
        split
        · exact Iff.rfl
        · next no =>
          have same : mask next = mask s := by
            cases h : refresh with
            | false => exact fixed h next s
            | true =>
              have miss : contact s i = none := by simpa [h] using no
              simp [next,advance,miss]
          rw [same]
          exact ⟨fun h => ((inv j hj).1 h).2.2, (inv j hj).2 (by omega)⟩
      refine ⟨fun h => ?_, fun h r => ⟨h,(eq h).mpr r⟩⟩
      have yes := (eq h.1).mp h.2
      exact ⟨h.1,bound next j hj yes,yes⟩
    obtain ⟨same,cost,bill⟩ := ih next (i+1) (afterSlot used i) (by omega) (by omega) keep
    obtain ⟨skip,free⟩ := skipGap contact mask stop s k i hk (by omega) quiet empty
    rw [skip,free,
        show stop-i = stop-(i+1)+1 by omega, scan, charge, ite_eq_left selected,
        sweep, ite_eq_right zero]
    exact ⟨same, Nat.le_trans (Nat.add_le_add_left cost 1) (by omega),
      congrArg (1 + ·) bill⟩

-- Different blocks may use different masks and contacts. The next
-- block receives the final state of its predecessor. An optional final
-- short block is charged only for the occupied part.
structure Chunk (S : Type) where
  size : Nat
  small : size ≤ 64
  hit : S → Nat → Option S
  word : S → Word
  live : Bound word size
  sound : Sound hit word
  update : Bool
  useDirect : S → Bool
  fixed : Stable word update

def direct (c : Chunk S) (s : S) := scan c.hit c.size 0 s
-- Rust can bypass the entire index, for instance on tight clusters.
-- Even a different selection for each group would remain sound.
def jumped (c : Chunk S) (s : S) :=
  if c.useDirect s then (direct c s, c.size)
  else sweep c.hit c.word c.update c.size (c.word s) s

def price (c : Chunk S) (s : S) :=
  if c.useDirect s then c.size else charge c.hit c.word c.size 0 s

theorem block (c : Chunk S) (s : S) :
    (jumped c s).1 = direct c s ∧ (jumped c s).2 ≤ c.size ∧
    (jumped c s).2 = price c s := by
  unfold jumped price
  split
  · exact ⟨rfl, Nat.le_refl _, rfl⟩
  · exact sweep_exact c.hit c.word c.size c.update c.small c.live c.sound c.fixed c.size s 0
      (c.word s) (by simp) (by simp)
      (fun i hi => ⟨fun h => ⟨Nat.zero_le _, c.live s i hi h,h⟩, fun _ h => h⟩)

def visit : List (Chunk S) → S → S × Nat
  | [], s => (s,0)
  | c :: cs, s =>
    let (next,n) := jumped c s
    let (last,m) := visit cs next
    (last,n+m)

def total : List (Chunk S) → S → Nat
  | [], _ => 0
  | c :: cs, s => price c s + total cs (direct c s)

theorem visit_exact (cs : List (Chunk S)) (s : S) :
    (visit cs s).1 = cs.foldl (fun t c => direct c t) s ∧
    (visit cs s).2 ≤ (cs.map Chunk.size).sum ∧
    (visit cs s).2 = total cs s := by
  induction cs generalizing s with
  | nil => simp [visit, total]
  | cons c cs ih =>
    simp only [visit, total, List.foldl_cons, List.map_cons, List.sum_cons, (block c s).1]
    exact ⟨(ih _).1, Nat.add_le_add (block c s).2.1 (ih _).2.1,
      by rw [(block c s).2.2, (ih _).2.2]⟩

#print axioms after_bit
#print axioms block
#print axioms visit_exact

-- Fixed queries have an exact cost, even when the accumulator changes.
-- Count callback invocations. This does not price lookup or construction.
def ones (w : Word) : Nat → Nat
  | 0 => 0
  | n+1 => ones w n + if w.getLsbD n then 1 else 0

private theorem removed (w : Word) (i : Nat) (yes : w.getLsbD i = true)
    (low : ∀ j, j < i → w.getLsbD j = false) (k : Nat) (fit : k ≤ 64) :
    ones w k = ones (afterSlot w i) k + if i < k then 1 else 0 := by
  induction k with
  | zero => simp [ones]
  | succ n ih =>
    have h := after_bit w i n (by omega)
    rw [ones, ones, ih (by omega)]
    by_cases e : n = i
    · subst n
      simp [h,yes]
    · by_cases prev : n < i
      · have no := low n prev
        simp [h,no,show ¬i < n by omega,show ¬i < n+1 by omega]
      · have lt : i < n := by omega
        simp only [h,lt,true_and,show i < n+1 by omega,ite_true]
        omega

theorem fixed_cost (fuel : Nat) (w : Word) (s : S) (enough : ones w 64 ≤ fuel) :
    (sweep contact mask false fuel w s).2 = ones w 64 := by
  induction fuel generalizing w s with
  | zero => simp [sweep,show ones w 64 = 0 by omega]
  | succ n ih =>
    by_cases zero : w = 0
    · have empty (k : Nat) : ones (0#64) k = 0 := by
        induction k with
        | zero => rfl
        | succ m h => simp [ones,h]
      simp [zero,sweep,empty]
    let i := w.ctz.toNat
    have first : w.getLsbD i = true := BitVec.getLsbD_true_ctz_of_ne_zero zero
    have below : ∀ j, j < i → w.getLsbD j = false :=
      fun _ h => BitVec.getLsbD_false_of_lt_ctz (x := w) h
    have hi : i < 64 := by
      have h := BitVec.ctz_lt_iff_ne_zero.mpr zero
      exact (show w.ctz.toNat < (64 : Word).toNat from h)
    have eq := removed w i first below 64 (Nat.le_refl _)
    rw [ite_eq_left hi] at eq
    rw [sweep,ite_eq_right zero]
    change 1 + (sweep contact mask false n (afterSlot w i) ((contact s i).getD s)).2 = _
    rw [ih _ _ (by omega)]
    omega

#print axioms fixed_cost

-- A metre comprises U integer grid units. Binary32 inputs are exact
-- multiples of 2^-149. Cast to a signed integer by truncating toward
-- zero and saturating, then use arithmetic shift right by three.
def U : Int := 2^149
def metre (x : Int) : Int :=
  let z := if x < 0 then -((-x)/U) else x/U
  if z < -2147483648 then -2147483648 else if 2147483647 < z then 2147483647 else z
def cell (x : Int) : Int := metre x / 8
def lane (x : Int) : Int := cell x % 16

def nearby (x c : Int) : Prop :=
  lane c = (cell x - 1) % 16 ∨ lane c = lane x ∨ lane c = (cell x + 1) % 16

private theorem close_metres {x y : Int} (h : x-y < 8*U) :
    metre x - metre y ≤ 8 := by
  unfold metre U at *
  simp only [show (2^149 : Int) = 713623846352979940529142984724747568191373312 by decide] at *
  omega

theorem near_preserved (x y : Int) (lo : -(8*U) < x-y) (hi : x-y < 8*U) :
    nearby x y := by
  have a := close_metres hi
  have b := close_metres (x:=y) (y:=x) (by omega)
  have h : cell y = cell x - 1 ∨ cell y = cell x ∨ cell y = cell x + 1 := by
    unfold cell
    omega
  unfold nearby lane
  rcases h with h|h|h <;> simp [h]

-- A rejected obstacle is a validated cylinder of radius at most four.
-- The query radius is at most two. Larger entries and boxes bypass the
-- index. The steering disc uses ((cylinder + agent) + 1.5)^2.
-- For push-out, the first horizontal binary64 rejection compares the
-- absolute difference with the padded radius (at most seven metres).
-- These monotonicity and endpoint hypotheses are the numerical contract,
-- not a verification of a floating-point unit or compiler.
structure Grid where
  add : Int → Int
  product : Int → Int
  sub64 : Int → Int
  add_le : ∀ {a b}, a ≤ b → add a ≤ add b
  product_le : ∀ {a b}, a ≤ b → product a ≤ product b
  sub64_le : ∀ {a b}, a ≤ b → sub64 a ≤ sub64 b
  zero : add 0 = 0
  six : add (6*U) = 6*U
  broad : add (6*U + 3*U/2) = 15*U/2
  boundary : ∀ k, k = -(8*U) ∨ k = 8*U ∨ k = 64*U → add k = k
  exact64 : ∀ k, k = -(8*U) ∨ k = 8*U → sub64 k = k
  flat : product 0 = 0
  small : product ((15*U/2)*(15*U/2)) = 225*U/4
  large : product ((8*U)*(8*U)) = 64*U

variable (g : Grid)
def square (d : Int) := g.product (g.add d * g.add d)

private theorem sqle {a b : Int} (ha : 0 ≤ a) (hb : a ≤ b) : a*a ≤ b*b :=
  Int.le_trans (Int.mul_le_mul_of_nonneg_left hb ha)
    (Int.mul_le_mul_of_nonneg_right hb (Int.le_trans ha hb))

theorem excluded_axis (x c : Int) (outside : ¬nearby x c) :
    64*U ≤ square g (x-c) ∧
    (g.sub64 (x-c) < -(7*U) ∨ 7*U < g.sub64 (x-c)) := by
  have h : x-c ≤ -(8*U) ∨ 8*U ≤ x-c := by
    apply Classical.byContradiction
    intro hn
    exact outside (near_preserved x c (by omega) (by omega))
  have pos : 0 < U := by decide
  rw [square, ← g.large]
  rcases h with h|h
  · have f := g.add_le h
    have d := g.sub64_le h
    rw [g.boundary _ (.inl rfl)] at f
    rw [g.exact64 _ (.inl rfl)] at d
    have hh := sqle (a:=8*U) (b:= -g.add (x-c)) (by omega) (by omega)
    rw [Int.neg_mul_neg] at hh
    exact ⟨g.product_le hh,Or.inl (by omega)⟩
  · have f := g.add_le h
    have d := g.sub64_le h
    rw [g.boundary _ (.inr (.inl rfl))] at f
    rw [g.exact64 _ (.inr rfl)] at d
    exact ⟨g.product_le (sqle (by omega) f),Or.inr (by omega)⟩

#print axioms near_preserved
#print axioms excluded_axis
theorem disc_limit (hr r : Int) (hc : 0 ≤ hr ∧ hr ≤ 4*U) (ha : 0 ≤ r ∧ r ≤ 2*U) :
    let v := g.add (g.add (hr+r) + 3*U/2)
    g.product (v*v) < 64*U := by
  have bound := g.add_le (show hr+r ≤ 6*U by omega)
  rw [g.six] at bound
  have vhi := g.add_le (Int.add_le_add_left bound (3*U/2))
  have vlo := g.add_le (show 0 ≤ hr+r by omega)
  rw [g.zero] at vlo
  have pos : 0 < U := by decide
  have nonneg := g.add_le (show 0 ≤ g.add (hr+r) + 3*U/2 by omega)
  rw [g.zero] at nonneg
  rw [Int.add_comm, Int.add_comm (3*U/2), g.broad] at vhi
  have hh := g.product_le (sqle nonneg vhi)
  rw [g.small] at hh
  exact Int.lt_of_le_of_lt hh (by omega)

private theorem nonnegative (d : Int) : 0 ≤ square g d := by
  have pos : 0 ≤ g.add d * g.add d := by
    by_cases h : 0 ≤ g.add d
    · exact Int.mul_nonneg h h
    · rw [← Int.neg_mul_neg]
      exact Int.mul_nonneg (by omega) (by omega)
  have h := g.product_le pos
  rw [g.flat] at h
  exact h

-- The original two-endpoint steering gate needs rejection at both
-- endpoints. Its broad test is retained verbatim on the survivors.
theorem reject (x z cx cz hr r : Int)
    (hc : 0 ≤ hr ∧ hr ≤ 4*U) (ha : 0 ≤ r ∧ r ≤ 2*U)
    (outside : ¬(nearby x cx ∧ nearby z cz)) :
    let v := g.add (g.add (hr+r) + 3*U/2)
    g.product (v*v) < g.add (square g (x-cx) + square g (z-cz)) ∧
      (g.sub64 (x-cx) < -(7*U) ∨ 7*U < g.sub64 (x-cx) ∨
       g.sub64 (z-cz) < -(7*U) ∨ 7*U < g.sub64 (z-cz)) := by
  have lb := nonnegative g (x-cx)
  have rb := nonnegative g (z-cz)
  have both : 64*U ≤ square g (x-cx) + square g (z-cz) ∧
      (g.sub64 (x-cx) < -(7*U) ∨ 7*U < g.sub64 (x-cx) ∨
       g.sub64 (z-cz) < -(7*U) ∨ 7*U < g.sub64 (z-cz)) := by
    by_cases here : nearby x cx
    · have := excluded_axis g z cz (fun h => outside ⟨here,h⟩)
      omega
    · have := excluded_axis g x cx here
      omega
  have sum := g.add_le both.1
  rw [g.boundary _ (.inr (.inr rfl))] at sum
  exact ⟨Int.lt_of_lt_of_le (disc_limit g hr r hc ha) sum,both.2⟩

-- Encode an axis by placing each center in one of sixteen words. Stripes
-- repeat every 128 integer coordinates. Distant aliases can add work.
def gather (table : Int → Word) (p : Int) : Word :=
  table ((cell p - 1) % 16) ||| table (lane p) ||| table ((cell p + 1) % 16)

theorem gathered (table : Int → Word) (i p c : Int) (k : Nat)
    (pin : (table i).getLsbD k = true) (row : i = lane c) (near : nearby p c) :
    (gather table p).getLsbD k = true := by
  simp only [gather, BitVec.getLsbD_or, Bool.or_eq_true]
  rw [row] at pin
  rcases near with h|h|h <;> rw [h] at pin <;> simp [pin]

theorem keep_lane (xt zt : Int → Word) (always : Word) (x z cx cz : Int) (k : Nat)
    (pin : always.getLsbD k = true ∨
      ((xt (lane cx)).getLsbD k = true ∧ (zt (lane cz)).getLsbD k = true))
    (close : nearby x cx ∧ nearby z cz) :
    (always ||| (gather xt x &&& gather zt z)).getLsbD k = true := by
  simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, Bool.or_eq_true, Bool.and_eq_true]
  exact pin.imp_right (fun h =>
    ⟨gathered xt _ _ _ k h.1 rfl close.1, gathered zt _ _ _ k h.2 rfl close.2⟩)

#print axioms reject
#print axioms keep_lane

-- Link the two geometric rejection tests to the scan's Sound premise.
-- A single-point query supplies the same point twice. For deflection
-- the second point is the prediction. An always bit needs no geometry.
structure Point where
  x : Int
  z : Int

structure Table where
  x : Int → Word
  z : Int → Word
  always : Word

def lookup (t : Table) (p : Point) : Word :=
  t.always ||| (gather t.x p.x &&& gather t.z p.z)

def mayHit (p c : Point) (hr r : Int) : Prop :=
  let v := g.add (g.add (hr+r) + 3*U/2)
  g.add (square g (p.x-c.x) + square g (p.z-c.z)) ≤ g.product (v*v) ∨
    (-(7*U) ≤ g.sub64 (p.x-c.x) ∧ g.sub64 (p.x-c.x) ≤ 7*U ∧
     -(7*U) ≤ g.sub64 (p.z-c.z) ∧ g.sub64 (p.z-c.z) ≤ 7*U)

theorem lookup_hit (t : Table) (p c : Point) (hr r : Int) (i : Nat)
    (stored : (t.x (lane c.x)).getLsbD i = true ∧ (t.z (lane c.z)).getLsbD i = true)
    (hc : 0 ≤ hr ∧ hr ≤ 4*U) (ha : 0 ≤ r ∧ r ≤ 2*U) (hit : mayHit g p c hr r) :
    (lookup t p).getLsbD i = true := by
  apply keep_lane t.x t.z t.always p.x p.z c.x c.z i (.inr stored)
  apply Classical.byContradiction
  intro h
  have out := reject g p.x p.z c.x c.z hr r hc ha h
  simp only [mayHit] at hit
  omega

theorem candidate_sound (t : Table) (now predicted : S → Point)
    (obligation : ∀ s i, i < 64 → contact s i ≠ none →
      t.always.getLsbD i = true ∨
      ∃ c hr r, ((t.x (lane c.x)).getLsbD i = true ∧ (t.z (lane c.z)).getLsbD i = true) ∧
        (0 ≤ hr ∧ hr ≤ 4*U) ∧ (0 ≤ r ∧ r ≤ 2*U) ∧
        (mayHit g (now s) c hr r ∨ mayHit g (predicted s) c hr r)) :
    Sound contact (fun s => lookup t (now s) ||| lookup t (predicted s)) := by
  intro s i hi hit
  simp only [BitVec.getLsbD_or, Bool.or_eq_true]
  rcases obligation s i hi hit with always | ⟨c,hr,r,pin,hc,ha,h|h⟩
  · left
    simp [lookup, always]
  · exact .inl (lookup_hit g t _ _ _ _ _ pin hc ha h)
  · exact .inr (lookup_hit g t _ _ _ _ _ pin hc ha h)

#print axioms candidate_sound

-- Build each row exactly by OR'ing in the successive singleton bits.
-- Each input slot is either an indexed cylinder, with its center, or an
-- unconditional entry (none). No unused bit can escape a short block.
def assemble (keep : Nat → Bool) : Nat → Word
  | 0 => 0
  | n+1 => assemble keep n ||| (if keep n then (1#64) <<< n else 0)

theorem assembled (keep : Nat → Bool) (n i : Nat) (hi : i < 64) :
    (assemble keep n).getLsbD i = true ↔ i < n ∧ keep i = true := by
  induction n with
  | zero => simp [assemble]
  | succ n ih =>
    rw [assemble, BitVec.getLsbD_or, Bool.or_eq_true, ih]
    have single : ((1#64) <<< n).getLsbD i = true ↔ i = n := by
      rw [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_one]
      simp [hi]
      omega
    by_cases e : i = n
    · subst i
      split
      · next h => simp only [single, h]; simp
      · next h => simp [h]
    · have no : ((1#64) <<< n).getLsbD i ≠ true := fun h => e (single.mp h)
      have adj : i < n + 1 ↔ i < n := by omega
      split
      · rw [adj, or_iff_left no]
      · simp [adj]

def mark (slot : Nat → Option Point) (n : Nat) : Table where
  x j := assemble (fun i => (slot i).any (fun c => lane c.x == j)) n
  z j := assemble (fun i => (slot i).any (fun c => lane c.z == j)) n
  always := assemble (fun i => (slot i).isNone) n

theorem lookup_live (slot : Nat → Option Point) (n i : Nat) (hi : i < 64) (p : Point)
    (h : (lookup (mark slot n) p).getLsbD i = true) : i < n := by
  simp only [lookup, gather, mark, BitVec.getLsbD_or, BitVec.getLsbD_and,
    Bool.or_eq_true, Bool.and_eq_true, assembled _ _ _ hi] at h
  rcases h with h | ⟨(h|h)|h,_⟩ <;> exact h.1

-- This is the only geometric obligation on a caller. An effect names
-- a real slot. If indexed, it passed the steering gate at one endpoint
-- or both axis slabs of the original cylinder point test.
def guarded (slot : Nat → Option Point) (n : Nat) (now predicted : S → Point) : Prop :=
  ∀ s i, i < 64 → contact s i ≠ none →
    i < n ∧ ∀ c, slot i = some c → ∃ hr r,
      (0 ≤ hr ∧ hr ≤ 4*U) ∧ (0 ≤ r ∧ r ≤ 2*U) ∧
      (mayHit g (now s) c hr r ∨ mayHit g (predicted s) c hr r)

def wordAt (slot : Nat → Option Point) (n : Nat) (now predicted : S → Point) (s : S) :=
  lookup (mark slot n) (now s) ||| lookup (mark slot n) (predicted s)

theorem prepared (slot : Nat → Option Point) (n : Nat) (now predicted : S → Point)
    (h : guarded contact g slot n now predicted) :
    Sound contact (wordAt slot n now predicted) ∧ Bound (wordAt slot n now predicted) n := by
  constructor
  · apply candidate_sound contact g (mark slot n) now predicted
    intro s i hi hit
    obtain ⟨bound,gate⟩ := h s i hi hit
    cases hs : slot i with
    | none =>
      left
      apply (assembled _ n i hi).mpr
      exact ⟨bound, by simp [hs]⟩
    | some c =>
      obtain ⟨hr,r,hc,ha,active⟩ := gate c hs
      right
      refine ⟨c,hr,r,⟨?_,?_⟩,hc,ha,active⟩ <;>
        simp [mark, assembled _ _ _ hi, hs, bound]
  · intro s i hi bit
    rw [wordAt, BitVec.getLsbD_or, Bool.or_eq_true] at bit
    exact bit.elim (lookup_live slot n i hi _) (lookup_live slot n i hi _)

#print axioms assembled
#print axioms prepared

-- A query and an adjacent prediction touch at most four consecutive
-- stripes on either ring. Upper-bound work before building the table.
def close2 (p q : Point) : Prop := nearby p.x q.x ∧ nearby p.z q.z

def eligible (p q : Point) : Option Point → Prop
  | none => True
  | some c => close2 p c ∨ close2 q c

theorem slot_exact (slot : Nat → Option Point) (n i : Nat) (hi : i < 64) (live : i < n)
    (p q : Point) :
    (lookup (mark slot n) p ||| lookup (mark slot n) q).getLsbD i = true ↔
      eligible p q (slot i) := by
  cases h : slot i <;>
    simp [lookup,mark,gather,BitVec.getLsbD_or,BitVec.getLsbD_and,
      assembled _ _ _ hi,h,live,eligible,close2,nearby,or_assoc]

def inside (s x : Int) : Prop :=
  lane x = s ∨ lane x = (s+1)%16 ∨ lane x = (s+2)%16 ∨ lane x = (s+3)%16

theorem cover (p q : Int) (adj : nearby p q) :
    ∃ s, 0 ≤ s ∧ s < 16 ∧ ∀ x, nearby p x ∨ nearby q x → inside s x := by
  by_cases prev : lane q = (cell p - 1) % 16
  · refine ⟨(cell p - 2) % 16,by omega,by omega,?_⟩
    intro x either
    unfold nearby at either
    unfold inside
    unfold lane at *
    omega
  · refine ⟨(cell p - 1) % 16,by omega,by omega,?_⟩
    intro x either
    unfold nearby at adj either
    unfold inside
    unfold lane at *
    omega

open scoped Classical in
noncomputable def callbacks (p q : Point) (xs : List (Option Point)) :=
  (xs.map (fun c => if eligible p q c then 1 else 0)).sum

def forced (xs : List (Option Point)) : Nat := (xs.filter Option.isNone).length

def bin (f : Point → Int) (s : Int) (xs : List (Option Point)) : Nat :=
  (xs.filter (fun c => c.any fun a => lane (f a) == s)).length

def window (f : Point → Int) (s : Int) (xs : List (Option Point)) : Nat :=
  forced xs + bin f s xs + bin f ((s+1)%16) xs +
    bin f ((s+2)%16) xs + bin f ((s+3)%16) xs

theorem charge_window (p q : Point) (f : Point → Int) (s : Int)
    (inc : ∀ c, eligible p q (some c) → inside s (f c)) (xs : List (Option Point)) :
    callbacks p q xs ≤ window f s xs := by
  induction xs with
  | nil => simp [callbacks,window,bin,forced]
  | cons c xs ih =>
    unfold callbacks window at *
    unfold bin forced at *
    cases c with
    | none => simp [eligible] at ih ⊢; omega
    | some a =>
      by_cases h : eligible p q (some a)
      · have := inc a h
        unfold inside at this
        simp [h,List.filter_cons]
        all_goals repeat' first | omega | simp only [List.length_cons] | split
      · simp [h,List.filter_cons]
        all_goals repeat' first | omega | simp only [List.length_cons] | split

def sparse (f : Point → Int) (xs : List (Option Point)) : Prop :=
  ∀ s, 0 ≤ s → s < 16 → window f s xs ≤ xs.length / 2

theorem half (p q : Point) (adj : close2 p q) (xs : List (Option Point))
    (priced : sparse Point.x xs ∨ sparse Point.z xs) :
    2 * callbacks p q xs ≤ xs.length := by
  rcases priced with x | z
  · obtain ⟨s,lo,hi,inc⟩ := cover _ _ adj.1
    have sub := charge_window p q Point.x s (fun c h => inc c.x
      (Or.imp And.left And.left h)) xs
    have := x s lo hi
    omega
  · obtain ⟨s,lo,hi,inc⟩ := cover _ _ adj.2
    have sub := charge_window p q Point.z s (fun c h => inc c.z
      (Or.imp And.right And.right h)) xs
    have := z s lo hi
    omega

#print axioms slot_exact
#print axioms cover
#print axioms charge_window
#print axioms half

-- Sharp with only one axis known. Align the other coordinate and
-- choose the middle two stripes of any window, including at wrap.
theorem tight (f : Point → Int) (s : Int) (lo : 0 ≤ s) (hi : s < 16)
    (xs : List (Option Point)) :
    ∃ p q, close2 p q ∧
      callbacks p q (xs.map (fun c => c.map fun a => ⟨f a,0⟩)) = window f s xs := by
  have cell_ok (k : Int) (ha : 1 ≤ k) (hb : k ≤ 17) : cell (k * (8*U)) = k := by
    unfold cell metre U
    dsimp
    repeat' first | omega | split
  let p : Point := ⟨(s+1) * (8*U), 0⟩
  let q : Point := ⟨(s+2) * (8*U), 0⟩
  have a := cell_ok (s+1) (by omega) (by omega)
  have b := cell_ok (s+2) (by omega) (by omega)
  have z : nearby 0 0 := .inr (.inl rfl)
  refine ⟨p,q,⟨?_,z⟩,?_⟩
  · simp only [p,q,nearby,lane,a,b]
    omega
  have eq (c : Point) :
      eligible p q (some ⟨f c,0⟩) ↔ inside s (f c) := by
    simp only [eligible,close2,p,q,z,and_true]
    unfold nearby inside lane
    rw [a,b]
    omega
  induction xs with
  | nil => simp [callbacks,window,bin,forced]
  | cons c xs ih =>
    unfold callbacks window at *
    unfold bin forced at *
    cases c with
    | none => simp [eligible] at ih ⊢; omega
    | some d =>
      have same := eq d
      unfold inside at same
      by_cases h : eligible p q (some ⟨f d,0⟩)
      · have := same.mp h
        simp [h,List.filter_cons] at ih ⊢
        all_goals repeat' first | omega | simp only [List.length_cons] | split
      · have := mt same.mpr h
        simp [h,List.filter_cons] at ih ⊢
        all_goals repeat' first | omega | simp only [List.length_cons] | split

#print axioms tight

-- A nonempty arithmetic contract. Binary rounding is unnecessary for
-- this witness. Use exact sums and round the product down to its grid.
theorem inhabits : Nonempty Grid := by
  exact ⟨{
    add := id
    product := fun x => x / U
    sub64 := id
    add_le := fun h => h
    product_le := fun h => Int.ediv_le_ediv (by decide) h
    sub64_le := fun h => h
    zero := rfl
    six := rfl
    broad := by decide
    boundary := fun _ _ => rfl
    exact64 := fun _ _ => rfl
    flat := by decide
    small := by decide
    large := by decide
  }⟩

-- The two-post example in quarter metres. These scripted contacts isolate
-- traversal from collision arithmetic. Initial popcount underestimates work.
private def posts (i : Nat) : Option Point :=
  some ⟨(if i == 0 then 30 else 65) * (U/4), 0⟩
private def twoBits (x : Int) := lookup (mark posts 2) ⟨x * (U/4), 0⟩
private def push (x : Int) (i : Nat) : Option Int :=
  if x == 31 && i == 0 then some 54 else if x == 54 && i == 1 then some 41 else none

#guard twoBits 31 == 1 && twoBits 54 == 3
#guard scan push 2 0 31 == 41 && charge push twoBits 2 0 31 == 2
#guard sweep push twoBits true 2 (twoBits 31) 31 == (41,2)
#guard sweep push twoBits false 2 (twoBits 31) 31 == (54,1)

-- Finite bridge to the Rust test. All coordinates are in exact quarters.
def sampleSlot (i : Nat) : Option Point :=
  some ⟨((Int.ofNat i - 32) * 17 + 1) * (U/4), (Int.ofNat (i*5 % 16) - 8) * U⟩

def bits (x z : Int) : Nat :=
  (lookup (mark sampleSlot 64) ⟨x * (U/4), z * (U/4)⟩).toNat

#print axioms inhabits
def controls := [bits (-32) 0, bits 31 0, bits 54 0, bits 506 0, bits (-500) 32]

def pins (text : String) :=
  let compact := ((text.replace " " "").replace "\n" "").replace "\r" ""
  let rows := String.intercalate "," (controls.map toString)
  (compact.splitOn "letexpected:[u64;5]=[").length == 2 &&
    compact.contains ("letexpected:[u64;5]=[" ++ rows ++ ",];")

#guard pins (include_str "../crates/scrim-nav/src/steering/lanes.rs")
#guard !(pins "let expected: [u64; 5] = [0,0,0,0,0,];")
#guard (controls.all fun v => 0 < v && v < 2^64-1)
#guard afterSlot (BitVec.allOnes 64) 63 == 0
#guard afterSlot (BitVec.allOnes 64) 62 == 0x8000000000000000
end SuffixSweep

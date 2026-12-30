import Std

/- Contact Plan. A contact keeps fixed geometry g and a private accumulator
   a. The shared velocity state v includes angular velocity. Every update
   sees the current state, including changes by contacts earlier in this
   sweep. No linearity or exact-real arithmetic is assumed. -/
namespace ContactPlan

variable {G C A V : Type}

abbrev Row (G A : Type) := G × A
abbrev State (G A V : Type) := V × List (Row G A)

-- A substep fixes the row geometry. Only the velocity state and the
-- accumulated impulses flow between successive solver iterations.
def sweep (step : G → V → A → V × A) (v : V) :
    List (Row G A) → State G A V
  | [] => (v, [])
  | (g,a) :: rest =>
    let (w,b) := step g v a
    let (z,tail) := sweep step w rest
    (z, (g,b) :: tail)

def solve (step : G → V → A → V × A) :
    Nat → State G A V → State G A V
  | 0, s => s
  | k+1, (v, rows) => solve step k (sweep step v rows)

-- Sensors stay in the event list. Only the velocity schedule skips them.
-- Removing identity rows commutes with a sweep on the live rows, including
-- the final shared state. Applying this fact repeatedly covers all sweeps.
def solids (sensor : G → Bool) (s : State G A V) : State G A V :=
  (s.1, s.2.filter (fun row => !sensor row.1))

theorem skipSensors (step : G → V → A → V × A) (sensor : G → Bool)
    (identity : ∀ g v a, sensor g = true → step g v a = (v,a))
    (v : V) (rows : List (Row G A)) :
    sweep step v (solids sensor (v,rows)).2 = solids sensor (sweep step v rows) := by
  induction rows generalizing v with
  | nil => rfl
  | cons row xs ih =>
    rcases row with ⟨g,a⟩
    cases h : sensor g with
    | true =>
      simpa [solids, sweep, h, identity g v a h] using ih v
    | false =>
      have tail := ih (step g v a).1
      simp only [solids] at tail
      simp [solids, sweep, h, tail]

#print axioms skipSensors


-- Compile geometry to one immutable coefficient packet per contact.
-- Preserve each contact's identity even if different rows share coefficients.
def attach (prep : G → C) (s : State G A V) : State (G × C) A V :=
  (s.1, s.2.map (fun row => ((row.1, prep row.1), row.2)))

variable (prep : G → C) (update : G → C → V → A → V × A)
def serial (g : G) := update g (prep g)
def cached (gc : G × C) := update gc.1 gc.2

theorem sweep_eq (v : V) (rows : List (Row G A)) :
    sweep (cached update) v (attach prep (v,rows)).2 =
      attach prep (sweep (serial prep update) v rows) := by
  induction rows generalizing v with
  | nil => rfl
  | cons row rest ih =>
    rcases row with ⟨g,a⟩
    let next := update g (prep g) v a
    have h := ih next.1
    simp only [attach] at h
    simp only [sweep, attach, List.map_cons, cached, serial]
    simp only [next] at h
    rw [h]

theorem solve_eq (n : Nat) (s : State G A V) :
    solve (cached update) n (attach prep s) =
      attach prep (solve (serial prep update) n s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    rcases s with ⟨v,rows⟩
    have hv : (attach prep (v,rows)).1 = v := rfl
    rw [solve, solve, hv, sweep_eq prep update v rows, ih]

-- The count of evaluations of prep in these two schedules (one per row
-- per sweep, versus one per row). This counts work only.
theorem fewer (rows n : Nat) (someRows : 0 < rows) (repeats : 1 < n) :
    rows < n * rows := by
  simpa using Nat.mul_lt_mul_of_pos_right repeats someRows

-- A velocity-dependent "coefficient" cannot be frozen. Starting at
-- one and adding the current velocity twice produces four. Freezing it gives three.
example :
    (solve (fun (_ : Unit) (v : Nat) (a : Unit) => (v+v,a)) 2 (1,[((),())])).1 = 4 ∧
    (solve (fun (_ : Unit) (v : Nat) (a : Unit) => (v+1,a)) 2 (1,[((),())])).1 = 3 := by decide

-- A complete sweep may be cut short on *exact* quiescence. A conservative
-- flag can return true unnecessarily. A false negative would be unsound.
def quiet (step : G → V → A → V × A) (touch : G → V → A → Bool)
    (v : V) : List (Row G A) → Bool
  | [] => true
  | (g,a) :: xs => !touch g v a && quiet step touch (step g v a).1 xs

theorem quiet_eq (step : G → V → A → V × A) (touch : G → V → A → Bool)
    (guard : ∀ g v a, touch g v a = false → step g v a = (v,a))
    (v : V) (rows : List (Row G A)) (h : quiet step touch v rows = true) :
    sweep step v rows = (v,rows) := by
  induction rows generalizing v with
  | nil => rfl
  | cons row xs ih =>
    rcases row with ⟨g,a⟩
    simp only [quiet, Bool.and_eq_true, Bool.not_eq_true'] at h
    have eq := guard g v a h.1
    rw [eq] at h
    simp only [sweep, eq, ih v h.2]

theorem fixed (step : G → V → A → V × A) (v : V) (rows : List (Row G A))
    (h : sweep step v rows = (v,rows)) (n : Nat) :
    solve step n (v,rows) = (v,rows) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [solve, h, ih]

#print axioms quiet_eq
#print axioms fixed

-- Stage the coefficients during the first visit and collect a proof-relevant
-- flag for the full sweep. The recursion still visits the tail when the
-- first row was active. Boolean short circuiting must never skip a visit.
variable (touch : G → V → A → Bool)

def first (v : V) : List (Row G A) → State (G × C) A V × Bool
  | [] => ((v, []), true)
  | (g, a) :: rest =>
    let c := prep g
    let (w, b) := update g c v a
    let ((z, tail), still) := first w rest
    ((z, ((g, c), b) :: tail), !touch g v a && still)

theorem first_eq (v : V) (rows : List (Row G A)) :
    first prep update touch v rows =
      (attach prep (sweep (serial prep update) v rows),
       quiet (serial prep update) touch v rows) := by
  induction rows generalizing v with
  | nil => rfl
  | cons row rest ih =>
    rcases row with ⟨g,a⟩
    simp only [first, ih, attach, sweep, quiet, serial, List.map_cons]

-- One or more sweeps. The serial path for short runs needs no cache.
def planned (remaining : Nat) (v : V) (rows : List (Row G A)) :=
  let (afterOne, still) := first prep update touch v rows
  if still then afterOne else solve (cached update) remaining afterOne

theorem plan_eq
    (guard : ∀ g v a, touch g v a = false → serial prep update g v a = (v,a))
    (remaining : Nat) (v : V) (rows : List (Row G A)) :
    planned prep update touch remaining v rows =
      attach prep (solve (serial prep update) (remaining + 1) (v, rows)) := by
  unfold planned
  rw [first_eq, solve]
  cases h : quiet (serial prep update) touch v rows
  · exact solve_eq prep update remaining (sweep (serial prep update) v rows)
  · have eq := quiet_eq (serial prep update) touch guard v rows h
    rw [eq, fixed (serial prep update) v rows eq]
    rfl

-- Lazy friction data. Once a packet is filled, it must be the one
-- determined by this row's unchanged geometry, even on a late first use.
def valid (g : G) (slot : Option C) := slot = none ∨ slot = some (prep g)
def fill (g : G) (slot : Option C) := slot.getD (prep g)

theorem late (g : G) (slot : Option C) (h : valid prep g slot) :
    fill prep g slot = prep g ∧ valid prep g (some (fill prep g slot)) := by
  rcases h with h|h <;> subst slot <;> simp [valid, fill]

#print axioms first_eq
#print axioms plan_eq
#print axioms late


-- An independent physical reference for the two-contact fixture. The
-- lower mass contacts the floor first. A pair of unit masses then share
-- their normal velocity. Initial downward speed is 2^n * scale units.
-- In these units every division by two is exact through sweep n.
structure Stack where
  lower : Nat
  upper : Nat
  floorImpulse : Nat
  pairImpulse : Nat
  deriving DecidableEq

def press (s : Stack) : Stack :=
  -- The floor arrests the lower mass. Equal and opposite impulses transfer
  -- half the upper mass's speed to the stationary lower mass.
  let j := s.upper / 2
  ⟨j, s.upper - j, s.floorImpulse + s.lower, s.pairImpulse + j⟩

def repeatPress : Nat → Stack → Stack
  | 0, s => s
  | k+1, s => press (repeatPress k s)

theorem twoMasses (n scale : Nat) :
    let speed := 2^n * scale
    repeatPress n ⟨speed, speed, 0, 0⟩ =
      ⟨scale, scale, 2 * (speed - scale), speed - scale⟩ := by
  induction n generalizing scale with
  | zero => simp [repeatPress]
  | succ n ih =>
    simp only [Nat.pow_succ, Nat.mul_assoc, repeatPress]
    rw [ih (2 * scale)]
    have h : 2 * scale ≤ 2^n * (2 * scale) :=
      Nat.le_mul_of_pos_left _ (Nat.two_pow_pos n)
    simp only [press]
    congr 1 <;> omega

#print axioms twoMasses

-- Analytic floor order. Let the body pair share speed before the
-- lower mass hits the floor. Only cases with upper ≥ lower are needed.
def pairFirst (s : Stack) : Stack :=
  let j := (s.upper - s.lower) / 2
  ⟨0, s.upper - j, s.floorImpulse + s.lower + j, s.pairImpulse + j⟩

def repeatPair : Nat → Stack → Stack
  | 0, s => s
  | k+1, s => pairFirst (repeatPair k s)

theorem floorLast (n scale : Nat) :
    let speed := 2^n * scale
    repeatPair (n+1) ⟨speed, speed, 0, 0⟩ =
      ⟨0, scale, speed + (speed - scale), speed - scale⟩ := by
  induction n generalizing scale with
  | zero => simp [repeatPair, pairFirst]
  | succ n ih =>
    rw [Nat.pow_succ]
    change pairFirst (repeatPair (n+1)
      ⟨2^n * 2 * scale, 2^n * 2 * scale, 0, 0⟩) = _
    rw [Nat.mul_assoc, ih (2 * scale)]
    have h : 2 * scale ≤ 2^n * (2 * scale) :=
      Nat.le_mul_of_pos_left _ (Nat.two_pow_pos n)
    simp only [pairFirst]
    congr 1 <;> omega

#print axioms floorLast


#print axioms sweep_eq
#print axioms solve_eq
#print axioms fewer

-- Executable drift check for the complete Rust scheduling function.
-- The proof above operates on abstract visits. This check cannot decide
-- whether the solver mapped each field or implemented each visit correctly.
def expectedRust := r#"pub(super) fn sweep_contacts(
    bodies: &mut [BodyState],
    contacts: &mut [SolverContact],
    vel_f64: &mut [[f64; 3]],
    iterations: u32,
    rows: &mut Vec<ContactPlan>,
) {
    rows.clear();
    // Reuse the joint solver's serial pass for short solves.
    if iterations <= 2 {
        for _ in 0..iterations {
            solve_contact_pgs_f64(contacts, bodies, vel_f64);
        }
        return;
    }

    // Mixed sensor and solid lists can be large. Skip the same no-op
    // rows in every sweep and keep only one packet per solid contact.
    let count = contacts.iter().filter(|c| !c.sensor).count();
    if count == 0 {
        return;
    }

    // Reuse capacity only. Geometry can change at the next substep.
    rows.reserve(count);
    let mut touched = false;
    for c in contacts.iter_mut().filter(|c| !c.sensor) {
        let mut row = ContactPlan::prepare(c, bodies);
        touched |= row.visit(c, bodies, vel_f64);
        rows.push(row);
    }
    // A negative flag from every row of this complete first sweep means
    // the shared velocities and all impulse bits are unchanged. A later
    // sweep would see identical inputs. See proofs/ContactPlan.lean.
    if !touched {
        return;
    }
    for _ in 1..iterations {
        for (c, row) in contacts
            .iter_mut()
            .filter(|c| !c.sensor)
            .zip(rows.iter_mut())
        {
            row.visit(c, bodies, vel_f64);
        }
    }
}

#[cfg(test)]
mod tests;
"#
def dispatch := r#"        } else if prepared_constraints.is_empty() {
            // 6-DOF rotational normal + anisotropic 2x2 Coulomb friction solve strictly in f64
            // so linear velocity and angular velocity share identical f64 precision across all
            // PGS iterations (avoiding sub-ULP f32 linear loss on fast light props).
            let mut vel_f64: Vec<[f64; 3]> = bodies.iter().map(|b| v3_to_f64(b.vel)).collect();
            // With no intervening constraints an unchanged first contact
            // sweep is a fixed point. A joint impulse could wake a quiet row.
            contact_plan::sweep_contacts(
                &mut bodies,
                &mut contacts,
                &mut vel_f64,
                cfg.solver_iterations,
                &mut contact_plan,
            );
            for (b, v) in bodies.iter_mut().zip(vel_f64) {
                if b.kind == BodyKind::Dynamic {
                    b.vel = f64_to_v3(v);
                }
            }
        } else {
            // Joint contact + constraint PGS solve strictly in f64.
            let mut vel_f64: Vec<[f64; 3]> = bodies
                .iter()
                .map(|b| {
                    if b.kind == BodyKind::Static {
                        [0.0; 3]
                    } else {
                        v3_to_f64(b.vel)
                    }
                })
                .collect();
            for _ in 0..cfg.solver_iterations {
                solve_contact_pgs_f64(&mut contacts, &mut bodies, &mut vel_f64);
                for c in &mut prepared_constraints {
"#
def parent := include_str "../crates/scrim-physics/src/solver.rs"
def guarded (s : String) := (s.splitOn dispatch).length == 2 &&
  (s.splitOn "contact_plan::sweep_contacts(").length == 2
#guard guarded parent
#guard !(guarded (parent.replace "else if prepared_constraints.is_empty()" "else if true"))

def rust := include_str "../crates/scrim-physics/src/solver/contact_plan.rs"
def wired (s : String) := s.endsWith expectedRust &&
  (s.splitOn "fn sweep_contacts(").length == 2

#guard wired rust
#guard !(wired (rust.replace "touched |= row.visit" "touched = row.visit"))
#guard !(wired (rust.replace "zip(rows.iter_mut())" "zip(rows.iter_mut().rev())"))
-- Why joint solves stay serial. A moving pin resets the downward speed
-- of a unit mass to one after each floor visit. Initially the mass rests
-- on the floor, so the first floor visit alone makes no change. The next
-- visit must record another unit of support impulse.
def pin : Nat → Nat × Nat
  | 0 => (0,0)
  | k+1 =>
    let s := pin k
    (1, s.2 + s.1)

theorem movingPin (k : Nat) : pin (k+1) = (1,k) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [pin, ih]

#print axioms movingPin
end ContactPlan

namespace ContactPlan.Coverage

/- A test is an input AND an observation. Study only the final vertical
   velocities in tests/contact_plan.rs. This fault family changes the order
   and/or caps the sweeps independently for each floor type. One shared
   shortcut can stop after sweep one for small frictionless impulses.
   It models no other mistakes. -/
structure Rule where
  order : Bool → Bool
  cap : Bool → Nat
  tiny : Bool

inductive Case where
  | regular (last : Bool) (i : Fin 32)
  | light (last : Bool)
  deriving DecidableEq

open Case
-- Downward speed in units of 2⁻³⁴ m/s. Every halving here is exact.
def view (last : Bool) (speed k : Nat) : Nat × Nat :=
  let init : Stack := ⟨speed, speed, 0, 0⟩
  let s := if last then repeatPair k init else repeatPress k init
  (s.lower, s.upper)

def law : Rule := ⟨id, fun _ => 32, false⟩
def impatient : Rule := { law with tiny := true }
def limit (r : Rule) (b : Bool) (k : Nat) := min k (max 1 (r.cap b))

-- Ordinary cases are frictional. In the light cases both masses are
-- 1/256 kg at 1/4 m/s, without friction. The largest impulse in the
-- first sweep is 1/1024 N·s for either order, below the 0.001 cutoff.
def run (r : Rule) : Case → Nat × Nat
  | regular b i => view (r.order b) (2^34) (limit r b (i.val + 1))
  | light b =>
    let k := limit r b 6
    view (r.order b) (2^32) (if r.tiny && k > 2 then 1 else k)

def passes (r : Rule) (q : Case) := run r q = run law q
def top (b : Bool) := regular b 31

theorem missed (b : Bool) (i : Fin 32) : passes impatient (regular b i) := rfl

theorem exposed (b : Bool) : ¬ passes impatient (light b) := by
  cases b <;> unfold passes <;> decide

-- Full-budget outcomes distinguish the two orders and every shorter
-- budget. The kernel computes the small table using the two recurrences.
set_option maxHeartbeats 1500000 in
private theorem identify : ∀ b c : Bool, ∀ n : Fin 33, 1 ≤ n.val →
    view c (2^34) n.val = view b (2^34) 32 → c = b ∧ n.val = 32 := by
  decide +kernel

private theorem fixes (r : Rule) (b : Bool) (h : passes r (top b)) :
    r.order b = b ∧ 32 ≤ r.cap b := by
  have hi : 1 ≤ limit r b 32 := by unfold limit; omega
  have lo : limit r b 32 < 33 := by unfold limit; omega
  have g := identify b (r.order b) ⟨limit r b 32, lo⟩ hi h
  change r.order b = b ∧ limit r b 32 = 32 at g
  unfold limit at g
  exact ⟨g.1, by omega⟩

def sufficient (s : List Case) :=
  ∀ r : Rule, (∀ q ∈ s, passes r q) → ∀ q, passes r q

theorem three (b : Bool) : sufficient [top false, top true, light b] := by
  intro r h
  have key : ∀ o, r.order o = o ∧ 32 ≤ r.cap o := by
    intro o
    exact fixes r o (h (top o) (by cases o <;> simp))
  have full (o : Bool) (k : Nat) (hk : k ≤ 32) : limit r o k = k := by
    have := (key o).2
    unfold limit
    omega
  have tiny : r.tiny = false := by
    have hs := h (light b) (by simp)
    cases e : r.tiny with
    | false => rfl
    | true =>
      apply False.elim
      apply exposed b
      unfold passes at *
      have same : limit impatient b 6 = 6 := rfl
      have order : impatient.order b = b := rfl
      have fast : impatient.tiny = true := rfl
      simpa only [run, e, (key b).1, full b 6 (by decide), order, fast, same] using hs
  intro q
  cases q with
  | regular o i =>
    have bound : i.val + 1 ≤ 32 := i.isLt
    simp only [passes, run, (key o).1, full o _ bound]
    have hh : limit law o (i.val + 1) = i.val + 1 := Nat.min_eq_left bound
    rw [hh]
    rfl
  | light o =>
    simp only [passes, run, (key o).1, tiny, full o 6 (by decide)]
    rfl

-- A cap at 31 on just one floor type gives a private witness for each
-- full-budget case. The small-impulse shortcut needs at least one light case.
def capped (b : Bool) : Rule :=
  { law with cap := fun o => if b = o then 31 else 32 }

private theorem hides (b : Bool) (q : Case) (h : q ≠ top b) :
    passes (capped b) q := by
  cases q with
  | regular o i =>
    by_cases he : b = o
    · subst o
      have hi : i.val + 1 ≤ 31 := by
        simp only [top, ne_eq, regular.injEq, true_and] at h
        omega
      have ha : limit (capped b) b (i.val + 1) = i.val + 1 := by
        simp [limit, capped, Nat.min_eq_left hi]
      have hb : limit law b (i.val + 1) = i.val + 1 := Nat.min_eq_left i.isLt
      simp only [passes, run, ha, hb]
      rfl
    · simp [passes, run, capped, law, limit, he]
  | light o => cases b <;> cases o <;> rfl

theorem atLeastThree (s : List Case) (h : sufficient s) : 3 ≤ s.length := by
  have req (b : Bool) : top b ∈ s := by
    by_cases ht : top b ∈ s
    · exact ht
    · have g := h (capped b) (fun q hq => hides b q (by rintro rfl; contradiction))
      have := (fixes _ b (g (top b))).2
      simp [capped] at this
  have small : ∃ b, light b ∈ s := by
    by_cases hl : ∃ b, light b ∈ s
    · exact hl
    · have bad : ∀ q ∈ s, passes impatient q := by
        intro q hq
        cases q with
        | regular o i => exact missed o i
        | light o => exact (hl ⟨o, hq⟩).elim
      exact (exposed false (h impatient bad (light false))).elim
  obtain ⟨b, hb⟩ := small
  have sub : [top false, top true, light b] ⊆ s := by
    intro x hx
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hx
    rcases hx with rfl | rfl | rfl
    · exact req false
    · exact req true
    · exact hb
  have nd : [top false, top true, light b].Nodup := by simp [top]
  exact nd.length_le_of_subset sub

#print axioms missed
#print axioms exposed
#print axioms three
#print axioms atLeastThree

-- An iteration-specific bug lies outside Rule. This one drops the last
-- sweep at exactly seven. It escapes all three witnesses and fails at seven.
def skipSeven : Case → Nat × Nat
  | regular b i => view b (2^34) (if i.val = 6 then 6 else i.val + 1)
  | light b => run law (light b)

theorem outside (b : Bool) :
    skipSeven (top b) = run law (top b) ∧
    skipSeven (light b) = run law (light b) ∧
    skipSeven (regular b 6) ≠ run law (regular b 6) := by
  cases b <;> decide
#print axioms outside

end ContactPlan.Coverage

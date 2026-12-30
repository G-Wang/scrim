import Std

/-! Horizon Ring. Search the clipping programs before touching the floating
point helpers. Instructions emit *directed* cut and vertex tokens. The proof
preserves their order and multiplicity even for a non-associative consumer. -/
namespace HorizonRing

inductive Op where | vertex | cut
  deriving DecidableEq, Repr
open Op

-- Specification from the nested branches of ltc_accum_clip_edge.
-- The flags test strictly positive z at the source and destination.
def oldEdge (a b : Bool) : List Op :=
  if a then
    if b then [vertex] else [cut]
  else
    if b then [cut, vertex] else []

-- One instruction can conditionally emit one token. A guard is its
-- four-bit truth table, indexed by the two signs (00, 01, 10, 11).
abbrev Instr := Nat × Op
def fires (g : Nat) (a b : Bool) : Bool := g.testBit (2 * a.toNat + b.toNat)
def exec (p : List Instr) (a b : Bool) : List Op :=
  p.filterMap fun (g, op) => if fires g a b then some op else none

def matchesTable (p : List Instr) : Bool :=
  [false, true].all fun a => [false, true].all fun b =>
    decide (exec p a b = oldEdge a b)

-- Search both orders of the two required tokens over all 16 × 16 pairs
-- of Boolean functions. No preferred predicate or sign pattern.
def search : List Instr :=
  let candidates := [vertex, cut].flatMap fun first =>
    (List.range 16).flatMap fun g => (List.range 16).map fun h =>
      [(g, first), (h, if first = vertex then cut else vertex)]
  (candidates.find? matchesTable).getD []

-- A small, kernel-checked certificate also makes the code printer short.
def solution : List Instr := [(6, cut), (10, vertex)]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
theorem synthesized : search = solution := by decide

theorem exactEdge (a b : Bool) : exec solution a b = oldEdge a b := by
  cases a <;> cases b <;> decide

theorem shortest (p : List Instr) (h : ∀ a b, exec p a b = oldEdge a b) :
    solution.length ≤ p.length := by
  have bound : (exec p false true).length ≤ p.length := List.length_filterMap_le _ _
  rw [h] at bound
  exact bound

-- The shader pushes the cut of the directed edge or its destination.
-- push can implement arbitrary rounding, normalization and accumulation.
theorem sameFold {α β : Type} (push : α → β → Op → α) (s : α)
    (flags : β → Bool × Bool) (edges : List β) :
    edges.foldl (fun z e =>
      (exec search (flags e).1 (flags e).2).foldl (fun acc => push acc e) z) s =
    edges.foldl (fun z e =>
      (oldEdge (flags e).1 (flags e).2).foldl (fun acc => push acc e) z) s := by
  simp only [synthesized, exactEdge]

-- The mask 10101 (bit 0 first) gives seven pushes. Do not assume that
-- arbitrary float comparisons imply a convex six-vertex bound.
example : (oldEdge true false ++ oldEdge false true ++ oldEdge true false ++
    oldEdge false true ++ oldEdge true true).length = 7 := by rfl

def guardText : Nat → String
  | 6 => "in_a != in_b"
  | 10 => "in_b"
  | _ => "unsupported_guard"

theorem guards (a b : Bool) :
    fires 6 a b = (a != b) ∧ fires 10 a b = b := by
  cases a <;> cases b <;> decide

def emit (i : Instr) : String :=
  let arg := match i.2 with
    | vertex => "b"
    | cut => "ltc_clip_horizon_edge(a, b)"
  "    if " ++ guardText i.1 ++ " {\n" ++
  "        out = ltc_accum_push(out, " ++ arg ++ ");\n    }\n"

def worker : String :=
  "fn ltc_accum_clip_edge(acc: LtcClipAccum, a: vec3<f32>, b: vec3<f32>) -> LtcClipAccum {\n" ++
  "    let in_a = a.z > 0.0;\n    let in_b = b.z > 0.0;\n    var out = acc;\n" ++
  String.join (search.map emit) ++ "    return out;\n}"

inductive Term where
  | v (i : Nat)
  | crossing (a b : Nat)
  deriving DecidableEq
open Term

-- Frozen cases from clip_quad_horizon_unrolled. [] models valid == 0.
def table (mask : Nat) : List Term :=
  match mask with
  | 1  => [v 0, crossing 0 1, crossing 3 0, crossing 3 0, crossing 3 0]
  | 2  => [v 1, crossing 1 2, crossing 0 1, crossing 0 1, crossing 0 1]
  | 3  => [v 0, v 1, crossing 1 2, crossing 3 0, crossing 3 0]
  | 4  => [v 2, crossing 2 3, crossing 1 2, crossing 1 2, crossing 1 2]
  | 6  => [v 1, v 2, crossing 2 3, crossing 0 1, crossing 0 1]
  | 7  => [v 0, v 1, v 2, crossing 2 3, crossing 3 0]
  | 8  => [v 3, crossing 3 0, crossing 2 3, crossing 2 3, crossing 2 3]
  | 9  => [v 3, v 0, crossing 0 1, crossing 2 3, crossing 2 3]
  | 11 => [v 3, v 0, v 1, crossing 1 2, crossing 2 3]
  | 12 => [v 2, v 3, crossing 3 0, crossing 1 2, crossing 1 2]
  | 13 => [v 2, v 3, v 0, crossing 0 1, crossing 1 2]
  | 14 => [v 1, v 2, v 3, crossing 3 0, crossing 0 1]
  | 15 => [v 0, v 1, v 2, v 3, v 3]
  | _  => []

-- Search for a rotation (0..3) and visible run length (1..3) that
-- reproduce each row. The directed entry cut is from d to a.
def layout (a b c d n : Nat) : List Term :=
  let entry := crossing d a
  if n = 1 then [v a, crossing a b, entry, entry, entry] else
  if n = 2 then [v a, v b, crossing b c, entry, entry] else
  [v a, v b, v c, crossing c d, entry]

def findPlan (m : Nat) : Nat × Nat :=
  let plans := (List.range 4).flatMap fun r => [1,2,3].map fun n => (r,n)
  (plans.find? fun (r,n) =>
    decide (layout r ((r+1)%4) ((r+2)%4) ((r+3)%4) n = table m)).getD (0,0)

def pack (p : Nat × Nat → Bool) : Nat :=
  (List.range 16).foldl (fun word m =>
    if p (findPlan m) then word ||| (1 <<< m) else word) 0

def planes : Nat × Nat × Nat × Nat :=
  (pack fun z => z.1.testBit 1, pack fun z => z.1.testBit 0,
   pack fun z => z.2 == 1, pack fun z => z.2 == 3)

-- Recompute the certificate from the specification in the kernel.
def certificate : Nat × Nat × Nat × Nat := (15120, 19268, 278, 26752)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 4000000 in
theorem derived : planes = certificate := by decide

def quad (straight : Bool) (bits : Nat × Nat × Nat × Nat) (m : Nat) : List Term :=
  if m = 0 ∨ m = 5 ∨ m = 10 then [] else
  if m = 15 then [v 0, v 1, v 2, v 3, v 3] else
  let (hi, lo, short, long) := bits
  let bit := 1 <<< m
  let two := (hi &&& bit) != 0
  let one := (lo &&& bit) != 0
  let r0 := if two then 2 else 0
  let r1 := if two then 3 else 1
  let r2 := if two then 0 else 2
  let r3 := if two then 1 else 3
  let a := if one then r1 else r0
  let b := if one then r2 else r1
  let c := if one then r3 else r2
  let d := if one then r0 else r3
  let single := (short &&& bit) != 0
  let triple := (long &&& bit) != 0
  if !straight then layout a b c d (if single then 1 else if triple then 3 else 2) else
  let entry := crossing d a
  let src := if single then a else if triple then c else b
  let dst := if single then b else if triple then d else c
  let leave := crossing src dst
  [v a, if single then leave else v b, if single then entry else if triple then v c else leave,
   if triple then leave else entry, entry]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
theorem physical : ∀ straight : Bool, ∀ m : Fin 16,
    quad straight certificate m.val = table m.val := by decide

theorem sameValues {α : Type} (eval : Term → α) (straight : Bool) (m : Fin 16) :
    (quad straight planes m.val).map eval = (table m.val).map eval := by
  rw [derived, physical straight m]

def emitQuad (straight : Bool) : String :=
  let (hi, lo, short, long) := planes
  r#"fn clip_quad_horizon_unrolled(
    q0: vec3<f32>,
    q1: vec3<f32>,
    q2: vec3<f32>,
    q3: vec3<f32>,
) -> LtcClippedPentagon {
    let mask = select(0u, 1u, q0.z > 0.0)
        | select(0u, 2u, q1.z > 0.0)
        | select(0u, 4u, q2.z > 0.0)
        | select(0u, 8u, q3.z > 0.0);
    if mask == 0u || mask == 5u || mask == 10u {
        return LtcClippedPentagon(
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            vec3<f32>(0.0),
            0u,
        );
    }

    if mask == 15u {
        return LtcClippedPentagon(q0, q1, q2, q3, q3, 1u);
    }

    // The four bitsets encode a two-stage rotation and the visible run length.
    // Derive them from the original directed cases in proofs/HorizonRing.lean.
    let bit = 1u << mask;
"# ++
  s!"    let by_two = (bit & {hi}u) != 0u;\n" ++
  s!"    let by_one = (bit & {lo}u) != 0u;\n" ++
  s!"    let single = (bit & {short}u) != 0u;\n" ++
  s!"    let triple = (bit & {long}u) != 0u;\n" ++
  r#"    let r0 = select(q0, q2, by_two);
    let r1 = select(q1, q3, by_two);
    let r2 = select(q2, q0, by_two);
    let r3 = select(q3, q1, by_two);
    let a = select(r0, r1, by_one);
    let b = select(r1, r2, by_one);
    let c = select(r2, r3, by_one);
    let d = select(r3, r0, by_one);

    let entry = ltc_clip_horizon_edge(d, a);
"# ++
  if straight then
    r#"    let src = select(select(b, c, triple), a, single);
    let dst = select(select(c, d, triple), b, single);
    let leave = ltc_clip_horizon_edge(src, dst);
    return LtcClippedPentagon(
        a, select(b, leave, single), select(select(leave, c, triple), entry, single),
        select(entry, leave, triple), entry, 1u,
    );
}"#
  else
    r#"    if single {
        return LtcClippedPentagon(a, ltc_clip_horizon_edge(a, b), entry, entry, entry, 1u);
    }
    if triple {
        return LtcClippedPentagon(a, b, c, ltc_clip_horizon_edge(c, d), entry, 1u);
    }
    return LtcClippedPentagon(a, b, ltc_clip_horizon_edge(b, c), entry, entry, 1u);
}"#

-- The guards connect these models to the checked-in WGSL. They run in the
-- Lean tool, separately from the kernel theorems. The independent, tagged
-- GPU test also executes both functions from the production shader source.
def shader := include_str "../crates/scrim-render/src/shader.wgsl"
def one (s p : String) := (s.splitOn p).length == 2

def wired (s : String) : Bool :=
  one s "fn ltc_accum_clip_edge(" && one s worker &&
  one s "fn clip_quad_horizon_unrolled(" && one s (emitQuad true)

#guard wired shader
#guard !(wired (shader.replace "if in_a != in_b" "if in_a == in_b"))
#guard !(wired (shader.replace "let entry = ltc_clip_horizon_edge(d, a);"
                               "let entry = ltc_clip_horizon_edge(a, d);"))

#print axioms synthesized
#print axioms sameFold
#print axioms shortest
#print axioms derived
#print axioms sameValues
end HorizonRing

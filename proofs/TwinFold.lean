import Std

/- Interleaving two independent folds. No arithmetic assumptions are needed.
   The accumulators may have different initial values, and the ordering of
   inputs within each fold is significant. In particular, this does not
   treat a byte digest as associative, commutative or collision-free. -/
namespace TwinFold

variable {α β : Type} (step : β → α → β)

def paired (p : β × β) (xs ys : List α) : β × β :=
  (xs.zip ys).foldl (fun r xy => (step r.1 xy.1, step r.2 xy.2)) p

theorem lanes (p : β × β) (xs ys : List α) (eq : xs.length = ys.length) :
    paired step p xs ys = (xs.foldl step p.1, ys.foldl step p.2) := by
  induction xs generalizing ys p with
  | nil =>
    have h : ys = [] := List.eq_nil_of_length_eq_zero eq.symm
    subst ys
    rfl
  | cons x xs ih =>
    cases ys with
    | nil => simp at eq
    | cons y ys =>
      exact ih (step p.1 x, step p.2 y) ys (Nat.succ.inj eq)

-- The two domains and element-count prefixes have already been mixed into
-- p by the caller. List.zip models the iterator zip after the two chains.
theorem mesh (p : β × β) (vertices indices : List α) :
    paired step p (vertices ++ indices) (indices ++ vertices) =
      ((vertices ++ indices).foldl step p.1, (indices ++ vertices).foldl step p.2) := by
  apply lanes
  simp only [List.length_append, Nat.add_comm vertices.length indices.length]

-- Render the very same schedule we interpret. A field denotes all of
-- its raw bytes. Both lanes use the same single-byte update function.
inductive Field where | vertices | indices
open Field
abbrev Schedule := (Field × Field) × (Field × Field)
def plan : Schedule := ((vertices, indices), (indices, vertices))

def input (vs ix : List α) : Field → List α
  | vertices => vs
  | indices => ix

def run (s : Schedule) (p : β × β) (vs ix : List α) : β × β :=
  let bytes := fun q : Field × Field => input vs ix q.1 ++ input vs ix q.2
  paired step p (bytes s.1) (bytes s.2)

theorem chosen (p : β × β) (vs ix : List α) :
    run step plan p vs ix =
      ((vs ++ ix).foldl step p.1, (ix ++ vs).foldl step p.2) :=
  mesh step p vs ix

def field : Field → String
  | vertices => "v_bytes"
  | indices => "i_bytes"

def rust (s : Schedule) : String :=
  r#"// Checked against proofs/TwinFold.lean. Cargo uses this file directly.
use super::MeshData;

impl MeshData {
    /// Computes a deterministic 128-bit content hash (two independent seeded FNV-1a streams)
    /// over raw vertex and index bytes plus element counts for GPU cache invalidation.
    #[doc(hidden)]
    pub fn content_hash(&self) -> [u64; 2] {
        use scrim_math::hash::Fnv1a64;

        let v_bytes: &[u8] = bytemuck::cast_slice(&self.vertices);
        let i_bytes: &[u8] = bytemuck::cast_slice(&self.indices);

        let mut a = Fnv1a64::new();
        a.write_str("scrim-custom-mesh-a-v1");
        a.write_u64(self.vertices.len() as u64);
        a.write_u64(self.indices.len() as u64);

        let mut b = Fnv1a64::new();
        b.write_str("scrim-custom-mesh-b-v1");
        b.write_u64(self.indices.len() as u64);
        b.write_u64(self.vertices.len() as u64);

        // The two byte orders have the same length. Zip keeps both multiply
        // chains in flight without changing either lane's input or allocating.
"# ++
  s!"        for (&x, &y) in {field s.1.1}\n" ++
  "            .iter()\n" ++
  s!"            .chain({field s.1.2})\n" ++
  s!"            .zip({field s.2.1}.iter().chain({field s.2.2}))\n" ++
  r#"        {
            a.write_u8(x);
            b.write_u8(y);
        }
        [a.finish(), b.finish()]
    }
}
"#

def source := include_str "../crates/scrim-render-ir/src/mesh/content_hash.rs"

-- Executable source guards are separate from the theorem. Even an
-- inactive copy in a comment would change the complete module text.
def checked (src : String) : Bool := src == rust plan

def once (src part : String) := (src.splitOn part).length == 2
def mixer := include_str "../crates/scrim-math/src/hash.rs"

#guard checked source
#guard !(checked (source.replace "b.write_u8(y);" "b.write_u8(x);"))
#guard !(checked (source.replace ".zip(i_bytes.iter().chain(v_bytes))" ".zip(v_bytes.iter().chain(i_bytes))"))

-- The serial oracle calls write_bytes, the interleaved loop calls
-- write_u8. Refuse drift at either side of that interface.
#guard once mixer r#"pub fn fnv64_extend(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
    }
    h
}"#
#guard once mixer r#"pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.0 = fnv64_extend(self.0, bytes);
    }"#
#guard once mixer r#"pub fn write_u8(&mut self, v: u8) {
        self.0 = (self.0 ^ u64::from(v)).wrapping_mul(FNV_PRIME);
    }"#

#print axioms chosen
end TwinFold

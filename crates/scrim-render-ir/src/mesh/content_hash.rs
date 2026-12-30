// Checked against proofs/TwinFold.lean. Cargo uses this file directly.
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
        for (&x, &y) in v_bytes
            .iter()
            .chain(i_bytes)
            .zip(i_bytes.iter().chain(v_bytes))
        {
            a.write_u8(x);
            b.write_u8(y);
        }
        [a.finish(), b.finish()]
    }
}

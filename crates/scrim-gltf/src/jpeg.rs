//! Clean-room, `#![forbid(unsafe_code)]`, `wasm32`-clean, pure-scalar integer
//! ITU-T T.81 (ISO/IEC 10918-1) JPEG decoder (`#[cfg(feature = "jpeg")]`).
//!
//! Supports 8-bit Baseline Sequential (`SOF0`), Extended Sequential (`SOF1`), and
//! Progressive (`SOF2`) JPEGs in 1-channel Grayscale and 3-channel YCbCr / Adobe RGB,
//! with `1×1` (4:4:4), `2×1` (4:2:2), `1×2` (4:4:0), `2×2` (4:2:0), and `4:1:1`
//! subsampling and `DRI`/`RST0..RST7` restart markers.
//!
//! All IDCT, chroma upsampling, and BT.601 YCbCr-to-RGB math uses pure scalar integer
//! arithmetic (`i32`/`i64`) with zero floating-point operations and zero SIMD, ensuring
//! bit-exact cross-architecture determinism (`x86_64 == arm64 == wasm32`).

use scrim_core::Error;

use crate::asset_err;

/// Maximum JPEG progressive scans accepted per image (guards against scan-bomb DoS).
const MAX_SCANS: usize = 64;
/// Hard ceiling on total `i16` DCT coefficient buffer bytes for progressive JPEGs (128 MiB).
const MAX_PROGRESSIVE_COEFF_BYTES: usize = 128 * 1024 * 1024;
/// Fast lookup table width in bits for Huffman decoding.
const HUFF_FAST_BITS: u32 = 9;
const HUFF_FAST_SIZE: usize = 1 << HUFF_FAST_BITS;

/// Standard ITU-T T.81 Table A.1 zig-zag scan order (zig-zag index -> row-major 8×8 index).
#[rustfmt::skip]
const ZIGZAG_TO_NATURAL: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Exact 14-bit fixed-point cosine basis `round(16384 * c_k * cos((2n + 1) * k * pi / 16))`
/// for separable 8-point IDCT (`c_0 = 1/sqrt(2)`, `c_{k>0} = 1`).
#[rustfmt::skip]
const IDCT_COS_14: [[i64; 8]; 8] = [
    [11585,  11585,  11585,  11585,  11585,  11585,  11585,  11585],
    [16069,  13623,   9102,   3196,  -3196,  -9102, -13623, -16069],
    [15137,   6270,  -6270, -15137, -15137,  -6270,   6270,  15137],
    [13623,  -3196, -16069,  -9102,   9102,  16069,   3196, -13623],
    [11585, -11585, -11585,  11585,  11585, -11585, -11585,  11585],
    [ 9102, -16069,   3196,  13623, -13623,  -3196,  16069,  -9102],
    [ 6270, -15137,  15137,  -6270,  -6270,  15137, -15137,   6270],
    [ 3196,  -9102,  13623, -16069,  16069, -13623,   9102,  -3196],
];

/// Returns `true` if `bytes` begins with the canonical 3-byte JPEG SOI+marker signature (`FF D8 FF`).
#[inline]
pub(crate) fn has_jpeg_signature(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameMode {
    Baseline,
    ExtendedSequential,
    Progressive,
}

#[derive(Clone, Copy, Debug)]
struct QuantTable {
    /// Quantization entries in zig-zag order (`0..64`).
    values: [u16; 64],
    is_16bit: bool,
}

#[derive(Clone, Debug)]
struct HuffmanTable {
    /// Fast lookup indexed by the top `HUFF_FAST_BITS` bits:
    /// low byte = symbol, high byte = bit length (`0` means slow path `len > HUFF_FAST_BITS`).
    fast: [u16; HUFF_FAST_SIZE],
    /// Minimum canonical code for bit length `l` (indexed by `l`, `1..=16`).
    min_code: [i32; 17],
    /// Maximum canonical code for bit length `l` (`-1` if no codes of length `l`).
    max_code: [i32; 17],
    /// Starting offset into `values` for bit length `l`.
    val_ptr: [usize; 17],
    /// Symbol list ordered by canonical code length.
    values: Vec<u8>,
}

impl HuffmanTable {
    fn build(counts: &[u8; 16], values: Vec<u8>) -> Result<Self, Error> {
        let mut fast = [0u16; HUFF_FAST_SIZE];
        let mut min_code = [0i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_ptr = [0usize; 17];

        let mut code: u32 = 0;
        let mut idx: usize = 0;
        for len in 1..=16usize {
            let count = usize::from(counts[len - 1]);
            if count > 0 {
                let end = code
                    .checked_add(count as u32)
                    .ok_or_else(|| asset_err("JPEG Huffman code space overflow"))?;
                if end > (1u32 << len) {
                    return Err(asset_err(format!(
                        "invalid JPEG Huffman table: code overflow at bit length {len}"
                    )));
                }
                min_code[len] = code as i32;
                max_code[len] = (end - 1) as i32;
                val_ptr[len] = idx;

                if (len as u32) <= HUFF_FAST_BITS {
                    let shift = HUFF_FAST_BITS - (len as u32);
                    let fill_count = 1usize << shift;
                    for j in 0..count {
                        let sym = values[idx + j];
                        let entry = ((len as u16) << 8) | u16::from(sym);
                        let base = ((code + j as u32) as usize) << shift;
                        for slot in &mut fast[base..base + fill_count] {
                            *slot = entry;
                        }
                    }
                }
                idx += count;
                code = end;
            }
            code <<= 1;
        }

        if idx != values.len() {
            return Err(asset_err("JPEG Huffman table symbol count mismatch"));
        }

        Ok(Self {
            fast,
            min_code,
            max_code,
            val_ptr,
            values,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct ComponentSpec {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// Unpadded component sample width `ceil(width * h / max_h)`.
    comp_w: usize,
    /// Unpadded component sample height `ceil(height * v / max_v)`.
    comp_h: usize,
    /// Number of 8×8 blocks horizontally in non-interleaved scans (`ceil(comp_w / 8)`).
    comp_blocks_x: usize,
    /// Number of 8×8 blocks vertically in non-interleaved scans (`ceil(comp_h / 8)`).
    comp_blocks_y: usize,
    /// Allocated block grid width (`mcu_cols * h >= comp_blocks_x`).
    alloc_blocks_x: usize,
    /// Allocated block grid height (`mcu_rows * v >= comp_blocks_y`).
    alloc_blocks_y: usize,
}

struct FrameHeader {
    mode: FrameMode,
    width: usize,
    height: usize,
    max_h: usize,
    max_v: usize,
    mcu_cols: usize,
    mcu_rows: usize,
    components: Vec<ComponentSpec>,
}

struct ScanComponent {
    comp_idx: usize,
    td: usize,
    ta: usize,
}

/// MSB-first entropy bitstream reader with strict ITU-T T.81 byte-stuffing and
/// marker preservation (never silently fabricates zero bits past a marker or EOF).
struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bits_left: u32,
    hit_marker: Option<u8>,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bit_buf: 0,
            bits_left: 0,
            hit_marker: None,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bits_left <= 56 && self.hit_marker.is_none() && self.pos < self.data.len() {
            let b = self.data[self.pos];
            if b == 0xFF {
                if self.pos + 1 >= self.data.len() {
                    // Bare trailing 0xFF at EOF: stop feeding so truncation is caught cleanly.
                    break;
                }
                let next = self.data[self.pos + 1];
                if next == 0x00 {
                    // Byte-stuffed literal 0xFF.
                    self.bit_buf |= 0xFFu64 << (56 - self.bits_left);
                    self.bits_left += 8;
                    self.pos += 2;
                } else {
                    // Skip any fill 0xFF bytes preceding the marker code.
                    let mut p = self.pos + 1;
                    while p < self.data.len() && self.data[p] == 0xFF {
                        p += 1;
                    }
                    if p < self.data.len() {
                        self.hit_marker = Some(self.data[p]);
                        self.pos = p + 1;
                    }
                    break;
                }
            } else {
                self.bit_buf |= u64::from(b) << (56 - self.bits_left);
                self.bits_left += 8;
                self.pos += 1;
            }
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, Error> {
        if n == 0 {
            return Ok(0);
        }
        debug_assert!(n <= 16);
        if self.bits_left < n {
            self.fill();
            if self.bits_left < n {
                return Err(asset_err("truncated JPEG entropy bitstream"));
            }
        }
        let val = (self.bit_buf >> (64 - n)) as u32;
        self.bit_buf <<= n;
        self.bits_left -= n;
        Ok(val)
    }

    #[inline]
    fn decode_huff(&mut self, table: &HuffmanTable) -> Result<u8, Error> {
        if self.bits_left < 16 {
            self.fill();
        }
        if self.bits_left == 0 {
            return Err(asset_err("truncated JPEG Huffman bitstream"));
        }

        // Fast path for codes up to HUFF_FAST_BITS bits.
        let top = (self.bit_buf >> (64 - HUFF_FAST_BITS)) as usize;
        let entry = table.fast[top];
        let fast_len = u32::from(entry >> 8);
        if fast_len != 0 {
            if fast_len > self.bits_left {
                return Err(asset_err("truncated JPEG Huffman code"));
            }
            self.bit_buf <<= fast_len;
            self.bits_left -= fast_len;
            return Ok((entry & 0xFF) as u8);
        }

        // Slow path for 10..=16 bit codes (ITU-T T.81 Figure F.16).
        let mut code: i32 = 0;
        for len in 1..=16usize {
            if self.bits_left == 0 {
                self.fill();
                if self.bits_left == 0 {
                    return Err(asset_err("truncated JPEG Huffman code"));
                }
            }
            let bit = (self.bit_buf >> 63) as i32;
            self.bit_buf <<= 1;
            self.bits_left -= 1;
            code = (code << 1) | bit;
            if code <= table.max_code[len] {
                let offset = table.val_ptr[len] + (code - table.min_code[len]) as usize;
                return table
                    .values
                    .get(offset)
                    .copied()
                    .ok_or_else(|| asset_err("JPEG Huffman table lookup out of bounds"));
            }
        }
        Err(asset_err("invalid JPEG Huffman code in entropy stream"))
    }

    #[inline]
    fn receive_extend(&mut self, s: u32) -> Result<i32, Error> {
        if s == 0 {
            return Ok(0);
        }
        if s > 15 {
            return Err(asset_err(format!(
                "invalid JPEG coefficient bit category {s} (must be <= 15)"
            )));
        }
        let v = self.read_bits(s)? as i32;
        let threshold = 1i32 << (s - 1);
        if v < threshold {
            Ok(v - ((1i32 << s) - 1))
        } else {
            Ok(v)
        }
    }

    /// Consumes byte-boundary padding and validates the expected `RST0..RST7` marker.
    fn consume_restart_marker(&mut self, expected_rst: u8) -> Result<(), Error> {
        if self.bits_left >= 8 {
            return Err(asset_err(
                "unexpected unread entropy bytes before JPEG restart marker",
            ));
        }
        self.bit_buf = 0;
        self.bits_left = 0;

        let marker = if let Some(m) = self.hit_marker.take() {
            m
        } else {
            read_next_marker(self.data, &mut self.pos)?
        };
        let expected_code = 0xD0 + (expected_rst & 7);
        if marker != expected_code {
            return Err(asset_err(format!(
                "JPEG restart marker mismatch: expected 0xFF{expected_code:02X}, got 0xFF{marker:02X}"
            )));
        }
        Ok(())
    }

    /// Finishes the scan, rejecting unread trailing entropy bytes (`>= 8` bits,
    /// matching ITU-T T.81 §F.1.2.3 sub-byte `0..=7` padding) and returning the
    /// updated byte cursor plus any lookahead marker already consumed during refill.
    fn finish(self) -> Result<(usize, Option<u8>), Error> {
        if self.bits_left >= 8 {
            return Err(asset_err(
                "unexpected unread trailing entropy bytes at end of JPEG scan",
            ));
        }
        Ok((self.pos, self.hit_marker))
    }
}

/// Reads the next marker byte after skipping any ITU-T T.81 `0xFF` fill bytes.
fn read_next_marker(data: &[u8], pos: &mut usize) -> Result<u8, Error> {
    if *pos >= data.len() {
        return Err(asset_err("unexpected EOF while reading JPEG marker"));
    }
    if data[*pos] != 0xFF {
        return Err(asset_err(format!(
            "expected JPEG marker prefix 0xFF at byte offset {}, got 0x{:02X}",
            *pos, data[*pos]
        )));
    }
    while *pos < data.len() && data[*pos] == 0xFF {
        *pos += 1;
    }
    if *pos >= data.len() {
        return Err(asset_err("truncated JPEG marker after 0xFF prefix"));
    }
    let marker = data[*pos];
    *pos += 1;
    if marker == 0x00 || marker == 0xFF {
        return Err(asset_err(format!(
            "invalid JPEG marker code 0xFF{marker:02X}"
        )));
    }
    Ok(marker)
}

/// Reads a 2-byte big-endian segment length and returns the segment payload slice.
fn read_segment_payload<'a>(
    data: &'a [u8],
    pos: &mut usize,
    marker: u8,
) -> Result<&'a [u8], Error> {
    if *pos + 2 > data.len() {
        return Err(asset_err(format!(
            "truncated JPEG segment length for marker 0xFF{marker:02X}"
        )));
    }
    let seg_len = usize::from(u16::from_be_bytes([data[*pos], data[*pos + 1]]));
    if seg_len < 2 {
        return Err(asset_err(format!(
            "invalid JPEG segment length {seg_len} for marker 0xFF{marker:02X}"
        )));
    }
    let payload_start = *pos + 2;
    let payload_end = (*pos)
        .checked_add(seg_len)
        .ok_or_else(|| asset_err("JPEG segment length overflow"))?;
    if payload_end > data.len() {
        return Err(asset_err(format!(
            "truncated JPEG segment payload for marker 0xFF{marker:02X} ({payload_end} > {})",
            data.len()
        )));
    }
    *pos = payload_end;
    Ok(&data[payload_start..payload_end])
}

fn parse_dqt(payload: &[u8], quant_tables: &mut [Option<QuantTable>; 4]) -> Result<(), Error> {
    if payload.is_empty() {
        return Err(asset_err("empty JPEG DQT segment"));
    }
    let mut i = 0usize;
    while i < payload.len() {
        let hdr = payload[i];
        i += 1;
        let pq = hdr >> 4;
        let tq = usize::from(hdr & 0x0F);
        if pq > 1 {
            return Err(asset_err(format!(
                "unsupported JPEG DQT precision {pq} (expected 0 or 1)"
            )));
        }
        if tq > 3 {
            return Err(asset_err(format!(
                "invalid JPEG DQT table id {tq} (must be 0..=3)"
            )));
        }
        let mut values = [0u16; 64];
        if pq == 0 {
            if i + 64 > payload.len() {
                return Err(asset_err("truncated 8-bit JPEG DQT table"));
            }
            for k in 0..64 {
                let v = u16::from(payload[i + k]);
                if v == 0 {
                    return Err(asset_err(format!(
                        "invalid JPEG DQT table {tq} entry[{k}]=0 (must be >= 1)"
                    )));
                }
                values[k] = v;
            }
            i += 64;
        } else {
            if i + 128 > payload.len() {
                return Err(asset_err("truncated 16-bit JPEG DQT table"));
            }
            for k in 0..64 {
                let v = u16::from_be_bytes([payload[i + 2 * k], payload[i + 2 * k + 1]]);
                if v == 0 {
                    return Err(asset_err(format!(
                        "invalid JPEG DQT table {tq} entry[{k}]=0 (must be >= 1)"
                    )));
                }
                values[k] = v;
            }
            i += 128;
        }
        quant_tables[tq] = Some(QuantTable {
            values,
            is_16bit: pq == 1,
        });
    }
    Ok(())
}

fn parse_dht(
    payload: &[u8],
    dc_tables: &mut [Option<HuffmanTable>; 4],
    ac_tables: &mut [Option<HuffmanTable>; 4],
) -> Result<(), Error> {
    if payload.is_empty() {
        return Err(asset_err("empty JPEG DHT segment"));
    }
    let mut i = 0usize;
    while i < payload.len() {
        let hdr = payload[i];
        i += 1;
        let tc = hdr >> 4;
        let th = usize::from(hdr & 0x0F);
        if tc > 1 {
            return Err(asset_err(format!(
                "invalid JPEG DHT table class {tc} (expected 0=DC or 1=AC)"
            )));
        }
        if th > 3 {
            return Err(asset_err(format!(
                "invalid JPEG DHT table id {th} (must be 0..=3)"
            )));
        }
        if i + 16 > payload.len() {
            return Err(asset_err("truncated JPEG DHT bit-length counts"));
        }
        let mut counts = [0u8; 16];
        counts.copy_from_slice(&payload[i..i + 16]);
        i += 16;

        let total: usize = counts.iter().map(|&c| usize::from(c)).sum();
        if total > 256 {
            return Err(asset_err(format!(
                "JPEG DHT symbol count {total} exceeds 256"
            )));
        }
        if i + total > payload.len() {
            return Err(asset_err("truncated JPEG DHT symbol list"));
        }
        let values = payload[i..i + total].to_vec();
        i += total;

        let table = HuffmanTable::build(&counts, values)?;
        if tc == 0 {
            dc_tables[th] = Some(table);
        } else {
            ac_tables[th] = Some(table);
        }
    }
    Ok(())
}

fn parse_sof(
    mode: FrameMode,
    payload: &[u8],
    max_dim: u32,
    max_decompressed_bytes: usize,
) -> Result<FrameHeader, Error> {
    if payload.len() < 6 {
        return Err(asset_err("truncated JPEG SOF header"));
    }
    let precision = payload[0];
    if precision != 8 {
        return Err(asset_err(format!(
            "unsupported JPEG sample precision {precision}-bit (only 8-bit JPEG is supported)"
        )));
    }
    let height = usize::from(u16::from_be_bytes([payload[1], payload[2]]));
    let width = usize::from(u16::from_be_bytes([payload[3], payload[4]]));
    let num_components = usize::from(payload[5]);

    if height == 0 {
        return Err(asset_err(
            "JPEG height is 0 (DNL deferred-height JPEGs are unsupported)",
        ));
    }
    if width == 0 || width > (max_dim as usize) || height > (max_dim as usize) {
        return Err(asset_err(format!(
            "JPEG dimensions {width}x{height} must be in 1..={max_dim}"
        )));
    }
    // Enforce decompressed RGBA8 byte cap BEFORE allocating any sample/coefficient buffers.
    let rgba_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| asset_err("JPEG RGBA8 byte count overflow"))?;
    if rgba_bytes > max_decompressed_bytes {
        return Err(asset_err(format!(
            "JPEG RGBA8 byte count {rgba_bytes} exceeds MAX_DECOMPRESSED_IMAGE_BYTES={max_decompressed_bytes}"
        )));
    }

    match num_components {
        1 | 3 => {}
        4 => {
            return Err(asset_err(
                "unsupported 4-component JPEG color space (CMYK/YCCK is not supported; use 1-channel Grayscale or 3-channel RGB/YCbCr)",
            ));
        }
        other => {
            return Err(asset_err(format!(
                "unsupported JPEG component count {other} (expected 1=Grayscale or 3=RGB/YCbCr)"
            )));
        }
    }

    let expected_len = 6 + 3 * num_components;
    if payload.len() != expected_len {
        return Err(asset_err(format!(
            "JPEG SOF payload length {} does not match component count {num_components} (expected {expected_len})",
            payload.len()
        )));
    }

    let mut raw_comps = Vec::with_capacity(num_components);
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    for c in 0..num_components {
        let base = 6 + 3 * c;
        let id = payload[base];
        let hv = payload[base + 1];
        let h = usize::from(hv >> 4);
        let v = usize::from(hv & 0x0F);
        let tq = usize::from(payload[base + 2]);
        if raw_comps.iter().any(|&(prev_id, _, _, _)| prev_id == id) {
            return Err(asset_err(format!(
                "duplicate JPEG component id {id} in SOF"
            )));
        }
        if !matches!(h, 1 | 2 | 4) || !matches!(v, 1 | 2 | 4) {
            return Err(asset_err(format!(
                "unsupported JPEG sampling factor {h}x{v} for component {id} (supported factors are 1, 2, or 4)"
            )));
        }
        if tq > 3 {
            return Err(asset_err(format!(
                "invalid JPEG quantization table selector {tq} for component {id}"
            )));
        }
        max_h = max_h.max(h);
        max_v = max_v.max(v);
        raw_comps.push((id, h, v, tq));
    }

    for &(id, h, v, _) in &raw_comps {
        if !max_h.is_multiple_of(h) || !max_v.is_multiple_of(v) {
            return Err(asset_err(format!(
                "unsupported non-divisible JPEG sampling factor {h}x{v} against max {max_h}x{max_v} for component {id}"
            )));
        }
    }

    let mcu_cols = width.div_ceil(8 * max_h);
    let mcu_rows = height.div_ceil(8 * max_v);

    let mut components = Vec::with_capacity(num_components);
    for (id, h, v, tq) in raw_comps {
        let comp_w = (width * h).div_ceil(max_h);
        let comp_h = (height * v).div_ceil(max_v);
        let comp_blocks_x = comp_w.div_ceil(8);
        let comp_blocks_y = comp_h.div_ceil(8);
        let alloc_blocks_x = mcu_cols * h;
        let alloc_blocks_y = mcu_rows * v;
        components.push(ComponentSpec {
            id,
            h,
            v,
            tq,
            comp_w,
            comp_h,
            comp_blocks_x,
            comp_blocks_y,
            alloc_blocks_x,
            alloc_blocks_y,
        });
    }

    Ok(FrameHeader {
        mode,
        width,
        height,
        max_h,
        max_v,
        mcu_cols,
        mcu_rows,
        components,
    })
}

/// Pure-scalar 14-bit fixed-point separable 8×8 IDCT (`i64` intermediates, overflow-proof,
/// bit-exact identical across `x86_64`, `arm64`, and `wasm32`).
///
/// `zz_coeffs` holds quantized coefficients in zig-zag order (`0..64`); `qt` holds the
/// quantization table in zig-zag order. Writes 64 level-shifted `u8` samples directly
/// into `plane` at block `(bx, by)` with row stride `stride_x`.
fn idct_block_into_plane(
    zz_coeffs: &[i16; 64],
    qt: &[u16; 64],
    plane: &mut [u8],
    stride_x: usize,
    bx: usize,
    by: usize,
) {
    // Dequantize and un-zigzag into row-major 8×8 block.
    let mut block = [0i64; 64];
    for k in 0..64 {
        let c = zz_coeffs[k];
        if c != 0 {
            block[ZIGZAG_TO_NATURAL[k]] = i64::from(c) * i64::from(qt[k]);
        }
    }

    // Pass 1: 1D IDCT across rows, keeping 2 fractional bits (scale = 4); the
    // 2D separable (1/2)*(1/2) = 1/4 factor is folded into Pass 2's >> 18 shift.
    let mut tmp = [0i64; 64];
    for row in 0..8 {
        let base = row * 8;
        let mut acc = [0i64; 8];
        for k in 0..8 {
            let x = block[base + k];
            if x != 0 {
                let basis = &IDCT_COS_14[k];
                for n in 0..8 {
                    acc[n] += x * basis[n];
                }
            }
        }
        for n in 0..8 {
            tmp[base + n] = (acc[n] + (1i64 << 11)) >> 12;
        }
    }

    // Pass 2: 1D IDCT down columns, round to integer, level-shift +128, clamp to [0, 255].
    let dst_y0 = by * 8;
    let dst_x0 = bx * 8;
    for col in 0..8 {
        let mut acc = [0i64; 8];
        for k in 0..8 {
            let x = tmp[k * 8 + col];
            if x != 0 {
                let basis = &IDCT_COS_14[k];
                for r in 0..8 {
                    acc[r] += x * basis[r];
                }
            }
        }
        for r in 0..8 {
            let s = ((acc[r] + (1i64 << 17)) >> 18) + 128;
            plane[(dst_y0 + r) * stride_x + dst_x0 + col] = s.clamp(0, 255) as u8;
        }
    }
}

/// Decodes one sequential 8×8 block (zig-zag order) from `reader`.
fn decode_sequential_block(
    reader: &mut BitReader<'_>,
    dc_table: &HuffmanTable,
    ac_table: &HuffmanTable,
    dc_pred: &mut i32,
    out_zz: &mut [i16; 64],
) -> Result<(), Error> {
    out_zz.fill(0);

    // DC coefficient.
    let s = u32::from(reader.decode_huff(dc_table)?);
    let diff = reader.receive_extend(s)?;
    let dc = dc_pred
        .checked_add(diff)
        .ok_or_else(|| asset_err("JPEG DC predictor overflow"))?;
    let dc_i16 = i16::try_from(dc)
        .map_err(|_| asset_err("JPEG DC coefficient exceeds 16-bit signed range"))?;
    *dc_pred = dc;
    out_zz[0] = dc_i16;

    // AC coefficients (indices 1..=63 in zig-zag order).
    let mut k = 1usize;
    while k < 64 {
        let rs = reader.decode_huff(ac_table)?;
        let r = usize::from(rs >> 4);
        let s = u32::from(rs & 0x0F);
        if s == 0 {
            if r == 15 {
                // ZRL: 16 consecutive zeros.
                k += 16;
                if k > 64 {
                    return Err(asset_err("JPEG sequential AC ZRL exceeds 64 coefficients"));
                }
            } else if r == 0 {
                // EOB: remainder of block is zero.
                break;
            } else {
                return Err(asset_err(format!(
                    "invalid sequential JPEG AC symbol 0x{rs:02X}"
                )));
            }
        } else {
            k += r;
            if k >= 64 {
                return Err(asset_err("JPEG sequential AC run exceeds 64 coefficients"));
            }
            let val = reader.receive_extend(s)?;
            out_zz[k] = i16::try_from(val)
                .map_err(|_| asset_err("JPEG AC coefficient exceeds 16-bit signed range"))?;
            k += 1;
        }
    }
    Ok(())
}

/// Decodes one progressive DC block (first scan `ah == 0` or refinement scan `ah != 0`).
fn decode_progressive_dc_block(
    reader: &mut BitReader<'_>,
    dc_table: Option<&HuffmanTable>,
    dc_pred: &mut i32,
    ah: u8,
    al: u8,
    block_zz: &mut [i16],
) -> Result<(), Error> {
    if ah == 0 {
        let table = dc_table.ok_or_else(|| asset_err("missing JPEG DC Huffman table"))?;
        let s = u32::from(reader.decode_huff(table)?);
        let diff = reader.receive_extend(s)?;
        let dc = dc_pred
            .checked_add(diff)
            .ok_or_else(|| asset_err("JPEG progressive DC predictor overflow"))?;
        *dc_pred = dc;
        let shifted = dc
            .checked_shl(u32::from(al))
            .ok_or_else(|| asset_err("JPEG progressive DC point-transform shift overflow"))?;
        block_zz[0] = i16::try_from(shifted)
            .map_err(|_| asset_err("JPEG progressive DC coefficient exceeds 16-bit range"))?;
    } else {
        let bit = reader.read_bits(1)? as i16;
        block_zz[0] |= bit << al;
    }
    Ok(())
}

/// Decodes one progressive AC first-scan block (`ah == 0`, `1 <= ss <= se <= 63`).
fn decode_progressive_ac_first(
    reader: &mut BitReader<'_>,
    ac_table: &HuffmanTable,
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut u32,
    block_zz: &mut [i16],
) -> Result<(), Error> {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = ss;
    while k <= se {
        let rs = reader.decode_huff(ac_table)?;
        let r = usize::from(rs >> 4);
        let s = u32::from(rs & 0x0F);
        if s == 0 {
            if r == 15 {
                k += 16;
                if k > se + 1 {
                    return Err(asset_err("JPEG progressive AC ZRL exceeds spectral band"));
                }
            } else {
                let extra = reader.read_bits(r as u32)?;
                *eobrun = (1u32 << r) + extra - 1;
                break;
            }
        } else {
            k += r;
            if k > se {
                return Err(asset_err("JPEG progressive AC run exceeds spectral band"));
            }
            let val = reader.receive_extend(s)?;
            let shifted = val
                .checked_shl(u32::from(al))
                .ok_or_else(|| asset_err("JPEG progressive AC shift overflow"))?;
            block_zz[k] = i16::try_from(shifted)
                .map_err(|_| asset_err("JPEG progressive AC coefficient exceeds 16-bit range"))?;
            k += 1;
        }
    }
    Ok(())
}

/// Decodes one progressive AC refinement-scan block (`ah == al + 1`, `1 <= ss <= se <= 63`).
#[allow(clippy::too_many_arguments)]
fn decode_progressive_ac_refine(
    reader: &mut BitReader<'_>,
    ac_table: &HuffmanTable,
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut u32,
    block_zz: &mut [i16],
) -> Result<(), Error> {
    let p1 = 1i16 << al;
    let m1 = -p1;
    let mut k = ss;

    if *eobrun == 0 {
        while k <= se {
            let rs = reader.decode_huff(ac_table)?;
            let mut r = usize::from(rs >> 4);
            let s = rs & 0x0F;
            let new_val: i16 = if s != 0 {
                if s != 1 {
                    return Err(asset_err(format!(
                        "invalid JPEG progressive AC refinement magnitude category {s} (must be 1)"
                    )));
                }
                if reader.read_bits(1)? != 0 { p1 } else { m1 }
            } else if r != 15 {
                let extra = reader.read_bits(r as u32)?;
                *eobrun = (1u32 << r) + extra;
                break;
            } else {
                0
            };

            loop {
                if k > se {
                    return Err(asset_err(
                        "JPEG progressive AC refinement exceeds spectral band",
                    ));
                }
                let coeff = block_zz[k];
                if coeff != 0 {
                    if reader.read_bits(1)? != 0 {
                        block_zz[k] = if coeff > 0 {
                            coeff.saturating_add(p1)
                        } else {
                            coeff.saturating_add(m1)
                        };
                    }
                } else {
                    if r == 0 {
                        break;
                    }
                    r -= 1;
                }
                k += 1;
            }
            if new_val != 0 {
                block_zz[k] = new_val;
            }
            k += 1;
        }
    }

    if *eobrun > 0 {
        while k <= se {
            let coeff = block_zz[k];
            if coeff != 0 && reader.read_bits(1)? != 0 {
                block_zz[k] = if coeff > 0 {
                    coeff.saturating_add(p1)
                } else {
                    coeff.saturating_add(m1)
                };
            }
            k += 1;
        }
        *eobrun -= 1;
    }

    Ok(())
}

/// Samples a component plane at output pixel `(x, y)` using a uniform centered integer
/// 3:1 / 1:3 triangle filter for 2× subsampling (matching libjpeg fancy upsampling for
/// standard widths `>= 5`, whereas libjpeg switches to nearest/box replication for narrow
/// widths `<= 4`) and exact integer mapping for 1× or 4× factors.
#[inline]
fn sample_component_plane(
    plane: &[u8],
    spec: &ComponentSpec,
    max_h: usize,
    max_v: usize,
    x: usize,
    y: usize,
) -> u8 {
    let stride = spec.alloc_blocks_x * 8;
    let cw = spec.comp_w;
    let ch = spec.comp_h;
    let h_scale = max_h / spec.h;
    let v_scale = max_v / spec.v;

    match (h_scale, v_scale) {
        (1, 1) => plane[y * stride + x],
        (2, 1) => {
            let cx = (x >> 1).min(cw - 1);
            let cx_far = if (x & 1) == 0 {
                cx.saturating_sub(1)
            } else {
                (cx + 1).min(cw - 1)
            };
            let row = y * stride;
            let near = i32::from(plane[row + cx]);
            let far = i32::from(plane[row + cx_far]);
            ((3 * near + far + 2) >> 2) as u8
        }
        (1, 2) => {
            let cy = (y >> 1).min(ch - 1);
            let cy_far = if (y & 1) == 0 {
                cy.saturating_sub(1)
            } else {
                (cy + 1).min(ch - 1)
            };
            let near = i32::from(plane[cy * stride + x]);
            let far = i32::from(plane[cy_far * stride + x]);
            ((3 * near + far + 2) >> 2) as u8
        }
        (2, 2) => {
            let cx = (x >> 1).min(cw - 1);
            let cx_far = if (x & 1) == 0 {
                cx.saturating_sub(1)
            } else {
                (cx + 1).min(cw - 1)
            };
            let cy = (y >> 1).min(ch - 1);
            let cy_far = if (y & 1) == 0 {
                cy.saturating_sub(1)
            } else {
                (cy + 1).min(ch - 1)
            };
            let r0 = cy * stride;
            let r1 = cy_far * stride;
            let c00 = i32::from(plane[r0 + cx]);
            let c10 = i32::from(plane[r0 + cx_far]);
            let c01 = i32::from(plane[r1 + cx]);
            let c11 = i32::from(plane[r1 + cx_far]);
            ((9 * c00 + 3 * c10 + 3 * c01 + c11 + 8) >> 4) as u8
        }
        _ => {
            let cx = ((x * spec.h) / max_h).min(cw - 1);
            let cy = ((y * spec.v) / max_v).min(ch - 1);
            plane[cy * stride + cx]
        }
    }
}

/// Decodes raw JPEG bytes into tightly-packed RGBA8 pixels with strict pre-allocation
/// dimension and decompression-bomb byte bounds.
pub(crate) fn decode_jpeg_rgba8(
    bytes: &[u8],
    max_dim: u32,
    max_decompressed_bytes: usize,
) -> Result<(u32, u32, Vec<u8>), Error> {
    if !has_jpeg_signature(bytes) {
        return Err(asset_err(
            "invalid JPEG signature (expected leading `FF D8 FF`)",
        ));
    }

    let mut pos = 2usize; // Skip SOI (`FF D8`).
    let mut pending_marker: Option<u8> = None;

    let mut quant_tables: [Option<QuantTable>; 4] = [None, None, None, None];
    let mut dc_tables: [Option<HuffmanTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<HuffmanTable>; 4] = [None, None, None, None];
    let mut restart_interval: usize = 0;
    let mut adobe_transform: Option<u8> = None;

    let mut frame: Option<FrameHeader> = None;
    let mut planes: Vec<Vec<u8>> = Vec::new();
    let mut prog_coeffs: Vec<Vec<i16>> = Vec::new();
    let mut comp_al: Vec<[i8; 64]> = Vec::new();
    let mut comp_has_scan: Vec<bool> = Vec::new();
    let mut comp_has_dc: Vec<bool> = Vec::new();
    let mut scan_count: usize = 0;

    loop {
        let marker = if let Some(m) = pending_marker.take() {
            m
        } else {
            read_next_marker(bytes, &mut pos)?
        };

        match marker {
            0x00 | 0xFF => {
                return Err(asset_err(format!(
                    "invalid JPEG marker code 0xFF{marker:02X}"
                )));
            }
            0xD9 => {
                // EOI
                break;
            }
            0xD8 => {
                return Err(asset_err("unexpected duplicate JPEG SOI marker"));
            }
            0x01 | 0xD0..=0xD7 => {
                return Err(asset_err(format!(
                    "unexpected JPEG marker 0xFF{marker:02X} outside entropy scan"
                )));
            }
            0xCC => {
                return Err(asset_err(
                    "unsupported JPEG arithmetic coding (DAC marker 0xFFCC)",
                ));
            }
            0xDB => {
                let payload = read_segment_payload(bytes, &mut pos, marker)?;
                parse_dqt(payload, &mut quant_tables)?;
            }
            0xC4 => {
                let payload = read_segment_payload(bytes, &mut pos, marker)?;
                parse_dht(payload, &mut dc_tables, &mut ac_tables)?;
            }
            0xDD => {
                let payload = read_segment_payload(bytes, &mut pos, marker)?;
                if payload.len() != 2 {
                    return Err(asset_err(format!(
                        "invalid JPEG DRI payload length {} (expected 2)",
                        payload.len()
                    )));
                }
                restart_interval = usize::from(u16::from_be_bytes([payload[0], payload[1]]));
            }
            0xEE => {
                // Adobe APP14 color transform marker.
                let payload = read_segment_payload(bytes, &mut pos, marker)?;
                if payload.len() >= 12 && &payload[..5] == b"Adobe" {
                    adobe_transform = Some(payload[11]);
                }
            }
            0xE0..=0xED | 0xEF | 0xFE => {
                // JFIF/EXIF/ICC/other APPn or COM segment: skip bounded payload.
                let _ = read_segment_payload(bytes, &mut pos, marker)?;
            }
            0xC0..=0xC2 => {
                if frame.is_some() {
                    return Err(asset_err("duplicate JPEG SOF frame header"));
                }
                let mode = match marker {
                    0xC0 => FrameMode::Baseline,
                    0xC1 => FrameMode::ExtendedSequential,
                    _ => FrameMode::Progressive,
                };
                let payload = read_segment_payload(bytes, &mut pos, marker)?;
                let hdr = parse_sof(mode, payload, max_dim, max_decompressed_bytes)?;
                let ncomp = hdr.components.len();

                // Enforce pre-allocation memory bounds at SOF, while deferring actual
                // buffer allocation until the first validated SOS scan.
                if mode == FrameMode::Progressive {
                    let mut total_coeff_bytes = 0usize;
                    let coeff_budget = max_decompressed_bytes
                        .saturating_mul(2)
                        .clamp(64 * 1024, MAX_PROGRESSIVE_COEFF_BYTES);
                    for c in &hdr.components {
                        let comp_bytes = c
                            .alloc_blocks_x
                            .checked_mul(c.alloc_blocks_y)
                            .and_then(|b| b.checked_mul(64))
                            .and_then(|n| n.checked_mul(2))
                            .ok_or_else(|| {
                                asset_err("JPEG progressive coefficient buffer size overflow")
                            })?;
                        total_coeff_bytes =
                            total_coeff_bytes.checked_add(comp_bytes).ok_or_else(|| {
                                asset_err("JPEG progressive coefficient total size overflow")
                            })?;
                    }
                    if total_coeff_bytes > coeff_budget {
                        return Err(asset_err(format!(
                            "JPEG progressive coefficient memory ({total_coeff_bytes} bytes) exceeds budget ({coeff_budget} bytes)"
                        )));
                    }
                    comp_al = vec![[-1i8; 64]; ncomp];
                } else {
                    for c in &hdr.components {
                        let _plane_len = c
                            .alloc_blocks_x
                            .checked_mul(8)
                            .and_then(|w| w.checked_mul(c.alloc_blocks_y))
                            .and_then(|n| n.checked_mul(8))
                            .ok_or_else(|| asset_err("JPEG sample plane size overflow"))?;
                    }
                }
                comp_has_scan = vec![false; ncomp];
                comp_has_dc = vec![false; ncomp];
                frame = Some(hdr);
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(asset_err(format!(
                    "unsupported JPEG coding mode marker 0xFF{marker:02X} (only 8-bit Baseline SOF0, Extended Sequential SOF1, and Progressive SOF2 are supported)"
                )));
            }
            0xDC => {
                return Err(asset_err("JPEG DNL markers are unsupported"));
            }
            0xDA => {
                // SOS: Start of Scan.
                let hdr = frame.as_ref().ok_or_else(|| {
                    asset_err("JPEG SOS marker encountered before SOF frame header")
                })?;
                scan_count += 1;
                if scan_count > MAX_SCANS {
                    return Err(asset_err(format!(
                        "JPEG scan count exceeds MAX_SCANS={MAX_SCANS}"
                    )));
                }
                let payload = read_segment_payload(bytes, &mut pos, marker)?;
                if payload.is_empty() {
                    return Err(asset_err("empty JPEG SOS segment"));
                }
                let ns = usize::from(payload[0]);
                if ns == 0 || ns > hdr.components.len() {
                    return Err(asset_err(format!(
                        "invalid JPEG SOS component count {ns} (frame has {} components)",
                        hdr.components.len()
                    )));
                }
                let expected_len = 1 + 2 * ns + 3;
                if payload.len() != expected_len {
                    return Err(asset_err(format!(
                        "JPEG SOS payload length {} does not match component count {ns} (expected {expected_len})",
                        payload.len()
                    )));
                }

                let mut scan_comps = Vec::with_capacity(ns);
                let mut seen_comp_mask = 0u8;
                let mut blocks_per_mcu = 0usize;
                for s_idx in 0..ns {
                    let cs = payload[1 + 2 * s_idx];
                    let tdta = payload[2 + 2 * s_idx];
                    let td = usize::from(tdta >> 4);
                    let ta = usize::from(tdta & 0x0F);
                    if td > 3 || ta > 3 {
                        return Err(asset_err(format!(
                            "invalid JPEG SOS Huffman table selector td={td}, ta={ta}"
                        )));
                    }
                    let comp_idx =
                        hdr.components
                            .iter()
                            .position(|c| c.id == cs)
                            .ok_or_else(|| {
                                asset_err(format!("JPEG SOS references unknown component id {cs}"))
                            })?;
                    let bit = 1u8 << comp_idx;
                    if (seen_comp_mask & bit) != 0 {
                        return Err(asset_err(format!(
                            "duplicate component id {cs} in JPEG SOS header"
                        )));
                    }
                    seen_comp_mask |= bit;
                    blocks_per_mcu += hdr.components[comp_idx].h * hdr.components[comp_idx].v;
                    scan_comps.push(ScanComponent { comp_idx, td, ta });
                }
                if ns > 1 && blocks_per_mcu > 10 {
                    return Err(asset_err(format!(
                        "JPEG interleaved MCU block count {blocks_per_mcu} exceeds ITU-T T.81 limit of 10"
                    )));
                }

                let ss = usize::from(payload[1 + 2 * ns]);
                let se = usize::from(payload[2 + 2 * ns]);
                let ahal = payload[3 + 2 * ns];
                let ah = ahal >> 4;
                let al = ahal & 0x0F;

                let mut reader = BitReader::new(bytes, pos);
                let mut dc_pred = [0i32; 3];
                let mut eobrun = 0u32;
                let mut rst_num = 0u8;

                if hdr.mode != FrameMode::Progressive {
                    if ss != 0 || se != 63 || ah != 0 || al != 0 {
                        return Err(asset_err(format!(
                            "invalid sequential JPEG SOS spectral/approximation parameters ss={ss}, se={se}, ah={ah}, al={al}"
                        )));
                    }
                    for sc in &scan_comps {
                        let qt = quant_tables[hdr.components[sc.comp_idx].tq].ok_or_else(|| {
                            asset_err(format!(
                                "missing JPEG quantization table {} for component {}",
                                hdr.components[sc.comp_idx].tq, hdr.components[sc.comp_idx].id
                            ))
                        })?;
                        if qt.is_16bit {
                            return Err(asset_err(
                                "16-bit JPEG quantization table (Pq=1) is invalid for 8-bit JPEG",
                            ));
                        }
                        if dc_tables[sc.td].is_none() || ac_tables[sc.ta].is_none() {
                            return Err(asset_err(format!(
                                "missing JPEG Huffman table (dc={}, ac={}) in sequential scan",
                                sc.td, sc.ta
                            )));
                        }
                        comp_has_scan[sc.comp_idx] = true;
                        comp_has_dc[sc.comp_idx] = true;
                    }
                    if planes.is_empty() {
                        planes = Vec::with_capacity(hdr.components.len());
                        for c in &hdr.components {
                            let plane_len = c
                                .alloc_blocks_x
                                .checked_mul(8)
                                .and_then(|w| w.checked_mul(c.alloc_blocks_y))
                                .and_then(|n| n.checked_mul(8))
                                .ok_or_else(|| asset_err("JPEG sample plane size overflow"))?;
                            planes.push(vec![0u8; plane_len]);
                        }
                    }

                    let mut zz = [0i16; 64];
                    if ns == 1 {
                        let sc = &scan_comps[0];
                        let spec = &hdr.components[sc.comp_idx];
                        let qt = &quant_tables[spec.tq].unwrap().values;
                        let dc_t = dc_tables[sc.td].as_ref().unwrap();
                        let ac_t = ac_tables[sc.ta].as_ref().unwrap();
                        let stride_x = spec.alloc_blocks_x * 8;
                        let plane = &mut planes[sc.comp_idx];
                        let total_mcus = spec.comp_blocks_x * spec.comp_blocks_y;
                        let mut mcu_idx = 0usize;

                        for by in 0..spec.comp_blocks_y {
                            for bx in 0..spec.comp_blocks_x {
                                decode_sequential_block(
                                    &mut reader,
                                    dc_t,
                                    ac_t,
                                    &mut dc_pred[sc.comp_idx],
                                    &mut zz,
                                )?;
                                idct_block_into_plane(&zz, qt, plane, stride_x, bx, by);
                                mcu_idx += 1;
                                if restart_interval > 0
                                    && mcu_idx < total_mcus
                                    && mcu_idx.is_multiple_of(restart_interval)
                                {
                                    reader.consume_restart_marker(rst_num)?;
                                    rst_num = rst_num.wrapping_add(1);
                                    dc_pred = [0; 3];
                                }
                            }
                        }
                    } else {
                        let total_mcus = hdr.mcu_cols * hdr.mcu_rows;
                        let mut mcu_idx = 0usize;
                        for my in 0..hdr.mcu_rows {
                            for mx in 0..hdr.mcu_cols {
                                for sc in &scan_comps {
                                    let spec = &hdr.components[sc.comp_idx];
                                    let qt = &quant_tables[spec.tq].unwrap().values;
                                    let dc_t = dc_tables[sc.td].as_ref().unwrap();
                                    let ac_t = ac_tables[sc.ta].as_ref().unwrap();
                                    let stride_x = spec.alloc_blocks_x * 8;
                                    let plane = &mut planes[sc.comp_idx];
                                    for bv in 0..spec.v {
                                        for bh in 0..spec.h {
                                            let bx = mx * spec.h + bh;
                                            let by = my * spec.v + bv;
                                            decode_sequential_block(
                                                &mut reader,
                                                dc_t,
                                                ac_t,
                                                &mut dc_pred[sc.comp_idx],
                                                &mut zz,
                                            )?;
                                            idct_block_into_plane(&zz, qt, plane, stride_x, bx, by);
                                        }
                                    }
                                }
                                mcu_idx += 1;
                                if restart_interval > 0
                                    && mcu_idx < total_mcus
                                    && mcu_idx.is_multiple_of(restart_interval)
                                {
                                    reader.consume_restart_marker(rst_num)?;
                                    rst_num = rst_num.wrapping_add(1);
                                    dc_pred = [0; 3];
                                }
                            }
                        }
                    }
                } else {
                    // Progressive SOF2 scan validation per ITU-T T.81 §G.1.1.1.
                    if ss > se || se > 63 || ah > 13 || al > 13 {
                        return Err(asset_err(format!(
                            "invalid progressive JPEG SOS parameters ss={ss}, se={se}, ah={ah}, al={al}"
                        )));
                    }
                    if ah != 0 && ah != al + 1 {
                        return Err(asset_err(format!(
                            "invalid progressive JPEG successive approximation ah={ah}, al={al} (expected ah == al + 1)"
                        )));
                    }
                    let is_dc_scan = ss == 0;
                    if is_dc_scan && se != 0 {
                        return Err(asset_err(format!(
                            "progressive JPEG DC scan must have se=0, got se={se}"
                        )));
                    }
                    if !is_dc_scan && ns != 1 {
                        return Err(asset_err(format!(
                            "progressive JPEG AC scan must contain exactly 1 component, got {ns}"
                        )));
                    }
                    // Validate exact per-component, per-coefficient bit-plane progression state
                    // before allocating or mutating coefficient buffers.
                    for sc in &scan_comps {
                        for (offset, &prev_al) in comp_al[sc.comp_idx][ss..=se].iter().enumerate() {
                            let k = ss + offset;
                            if ah == 0 {
                                if prev_al != -1 {
                                    return Err(asset_err(format!(
                                        "duplicate or overlapping progressive JPEG first scan for component {} coeff {k} (already decoded to al={prev_al})",
                                        hdr.components[sc.comp_idx].id
                                    )));
                                }
                            } else if prev_al != (ah as i8) {
                                return Err(asset_err(format!(
                                    "invalid progressive JPEG bit-plane transition for component {} coeff {k} (prior al={prev_al}, scan ah={ah}, al={al})",
                                    hdr.components[sc.comp_idx].id
                                )));
                            }
                        }
                    }
                    if is_dc_scan {
                        if ah == 0 {
                            for sc in &scan_comps {
                                if dc_tables[sc.td].is_none() {
                                    return Err(asset_err(format!(
                                        "missing JPEG DC Huffman table {} in progressive scan",
                                        sc.td
                                    )));
                                }
                            }
                        }
                    } else if ac_tables[scan_comps[0].ta].is_none() {
                        return Err(asset_err(format!(
                            "missing JPEG AC Huffman table {} in progressive AC scan",
                            scan_comps[0].ta
                        )));
                    }

                    // All scan headers and Huffman tables validated: lazily allocate coefficient
                    // planes and commit progression state.
                    if prog_coeffs.is_empty() {
                        prog_coeffs = hdr
                            .components
                            .iter()
                            .map(|c| vec![0i16; c.alloc_blocks_x * c.alloc_blocks_y * 64])
                            .collect();
                    }
                    for sc in &scan_comps {
                        comp_has_scan[sc.comp_idx] = true;
                        if is_dc_scan && ah == 0 {
                            comp_has_dc[sc.comp_idx] = true;
                        }
                        comp_al[sc.comp_idx][ss..=se].fill(al as i8);
                    }

                    if is_dc_scan {
                        if ns == 1 {
                            let sc = &scan_comps[0];
                            let spec = &hdr.components[sc.comp_idx];
                            let dc_t = dc_tables[sc.td].as_ref();
                            let coeffs = &mut prog_coeffs[sc.comp_idx];
                            let total_mcus = spec.comp_blocks_x * spec.comp_blocks_y;
                            let mut mcu_idx = 0usize;
                            for by in 0..spec.comp_blocks_y {
                                for bx in 0..spec.comp_blocks_x {
                                    let off = (by * spec.alloc_blocks_x + bx) * 64;
                                    decode_progressive_dc_block(
                                        &mut reader,
                                        dc_t,
                                        &mut dc_pred[sc.comp_idx],
                                        ah,
                                        al,
                                        &mut coeffs[off..off + 64],
                                    )?;
                                    mcu_idx += 1;
                                    if restart_interval > 0
                                        && mcu_idx < total_mcus
                                        && mcu_idx.is_multiple_of(restart_interval)
                                    {
                                        reader.consume_restart_marker(rst_num)?;
                                        rst_num = rst_num.wrapping_add(1);
                                        dc_pred = [0; 3];
                                    }
                                }
                            }
                        } else {
                            let total_mcus = hdr.mcu_cols * hdr.mcu_rows;
                            let mut mcu_idx = 0usize;
                            for my in 0..hdr.mcu_rows {
                                for mx in 0..hdr.mcu_cols {
                                    for sc in &scan_comps {
                                        let spec = &hdr.components[sc.comp_idx];
                                        let dc_t = dc_tables[sc.td].as_ref();
                                        let coeffs = &mut prog_coeffs[sc.comp_idx];
                                        for bv in 0..spec.v {
                                            for bh in 0..spec.h {
                                                let bx = mx * spec.h + bh;
                                                let by = my * spec.v + bv;
                                                let off = (by * spec.alloc_blocks_x + bx) * 64;
                                                decode_progressive_dc_block(
                                                    &mut reader,
                                                    dc_t,
                                                    &mut dc_pred[sc.comp_idx],
                                                    ah,
                                                    al,
                                                    &mut coeffs[off..off + 64],
                                                )?;
                                            }
                                        }
                                    }
                                    mcu_idx += 1;
                                    if restart_interval > 0
                                        && mcu_idx < total_mcus
                                        && mcu_idx.is_multiple_of(restart_interval)
                                    {
                                        reader.consume_restart_marker(rst_num)?;
                                        rst_num = rst_num.wrapping_add(1);
                                        dc_pred = [0; 3];
                                    }
                                }
                            }
                        }
                    } else {
                        // Progressive AC scan (validated as single-component with ac_table present).
                        let sc = &scan_comps[0];
                        let ac_t = ac_tables[sc.ta].as_ref().unwrap();
                        let spec = &hdr.components[sc.comp_idx];
                        let coeffs = &mut prog_coeffs[sc.comp_idx];
                        let total_mcus = spec.comp_blocks_x * spec.comp_blocks_y;
                        let mut mcu_idx = 0usize;

                        for by in 0..spec.comp_blocks_y {
                            for bx in 0..spec.comp_blocks_x {
                                let off = (by * spec.alloc_blocks_x + bx) * 64;
                                if ah == 0 {
                                    decode_progressive_ac_first(
                                        &mut reader,
                                        ac_t,
                                        ss,
                                        se,
                                        al,
                                        &mut eobrun,
                                        &mut coeffs[off..off + 64],
                                    )?;
                                } else {
                                    decode_progressive_ac_refine(
                                        &mut reader,
                                        ac_t,
                                        ss,
                                        se,
                                        al,
                                        &mut eobrun,
                                        &mut coeffs[off..off + 64],
                                    )?;
                                }
                                mcu_idx += 1;
                                if restart_interval > 0
                                    && mcu_idx < total_mcus
                                    && mcu_idx.is_multiple_of(restart_interval)
                                {
                                    reader.consume_restart_marker(rst_num)?;
                                    rst_num = rst_num.wrapping_add(1);
                                    eobrun = 0;
                                }
                            }
                        }
                    }
                }

                let (next_pos, lookahead) = reader.finish()?;
                pos = next_pos;
                pending_marker = lookahead;
            }
            other => {
                return Err(asset_err(format!(
                    "unsupported or reserved JPEG marker 0xFF{other:02X}"
                )));
            }
        }
    }

    let hdr = frame.ok_or_else(|| asset_err("JPEG stream missing SOF frame header"))?;
    if scan_count == 0
        || comp_has_scan.iter().any(|&seen| !seen)
        || comp_has_dc.iter().any(|&has_dc| !has_dc)
    {
        return Err(asset_err(
            "JPEG stream is missing image scan data for one or more components",
        ));
    }

    // For Progressive JPEGs, run the shared integer IDCT once across all component blocks,
    // releasing each component's i16 coefficient plane immediately after IDCT.
    if hdr.mode == FrameMode::Progressive {
        planes = Vec::with_capacity(hdr.components.len());
        for (spec, coeffs) in hdr.components.iter().zip(prog_coeffs) {
            let qt = quant_tables[spec.tq].ok_or_else(|| {
                asset_err(format!(
                    "missing JPEG quantization table {} for progressive component {}",
                    spec.tq, spec.id
                ))
            })?;
            if qt.is_16bit {
                return Err(asset_err(
                    "16-bit JPEG quantization table (Pq=1) is invalid for 8-bit progressive JPEG",
                ));
            }
            let stride_x = spec.alloc_blocks_x * 8;
            let plane_len = stride_x
                .checked_mul(spec.alloc_blocks_y)
                .and_then(|n| n.checked_mul(8))
                .ok_or_else(|| asset_err("JPEG progressive plane size overflow"))?;
            let mut plane = vec![0u8; plane_len];
            let mut zz = [0i16; 64];
            for by in 0..spec.comp_blocks_y {
                for bx in 0..spec.comp_blocks_x {
                    let off = (by * spec.alloc_blocks_x + bx) * 64;
                    zz.copy_from_slice(&coeffs[off..off + 64]);
                    idct_block_into_plane(&zz, &qt.values, &mut plane, stride_x, bx, by);
                }
            }
            planes.push(plane);
        }
    }

    // Upsample and convert to tightly-packed RGBA8 using pure integer BT.601 math.
    let width = hdr.width;
    let height = hdr.height;
    let mut rgba = vec![0u8; width * height * 4];

    if hdr.components.len() == 1 {
        let spec = &hdr.components[0];
        let stride = spec.alloc_blocks_x * 8;
        let plane = &planes[0];
        for y in 0..height {
            let row = y * stride;
            let dst_row = y * width * 4;
            for x in 0..width {
                let g = plane[row + x];
                let d = dst_row + x * 4;
                rgba[d] = g;
                rgba[d + 1] = g;
                rgba[d + 2] = g;
                rgba[d + 3] = 255;
            }
        }
    } else {
        // 3 components: Adobe APP14 transform=0 or literal 'R','G','B' IDs => direct RGB;
        // transform=1 or absent => full-range JFIF/ITU-R BT.601 YCbCr -> RGB;
        // any other Adobe transform (e.g. 2=YCCK) is rejected cleanly.
        let is_rgb = match adobe_transform {
            Some(0) => true,
            Some(1) => false,
            Some(other) => {
                return Err(asset_err(format!(
                    "unsupported Adobe APP14 color transform {other} for 3-component JPEG (expected 0=RGB or 1=YCbCr)"
                )));
            }
            None => {
                hdr.components[0].id == b'R'
                    && hdr.components[1].id == b'G'
                    && hdr.components[2].id == b'B'
            }
        };
        let s0 = &hdr.components[0];
        let s1 = &hdr.components[1];
        let s2 = &hdr.components[2];
        let p0 = &planes[0];
        let p1 = &planes[1];
        let p2 = &planes[2];

        for y in 0..height {
            let dst_row = y * width * 4;
            for x in 0..width {
                let c0 = sample_component_plane(p0, s0, hdr.max_h, hdr.max_v, x, y);
                let c1 = sample_component_plane(p1, s1, hdr.max_h, hdr.max_v, x, y);
                let c2 = sample_component_plane(p2, s2, hdr.max_h, hdr.max_v, x, y);

                let (r, g, b) = if is_rgb {
                    (c0, c1, c2)
                } else {
                    let yv = i32::from(c0);
                    let cb = i32::from(c1) - 128;
                    let cr = i32::from(c2) - 128;
                    let r = (yv + ((91_881 * cr + 32_768) >> 16)).clamp(0, 255) as u8;
                    let g =
                        (yv + ((-22_554 * cb - 46_802 * cr + 32_768) >> 16)).clamp(0, 255) as u8;
                    let b = (yv + ((116_130 * cb + 32_768) >> 16)).clamp(0, 255) as u8;
                    (r, g, b)
                };
                let d = dst_row + x * 4;
                rgba[d] = r;
                rgba[d + 1] = g;
                rgba[d + 2] = b;
                rgba[d + 3] = 255;
            }
        }
    }

    Ok((width as u32, height as u32, rgba))
}

#[cfg(test)]
mod tests {
    use super::decode_jpeg_rgba8;

    #[test]
    fn progressive_coeff_budget_rejects_before_allocation() {
        // 1024x1 with 4x4 sampling on 3 components:
        // rgba_bytes = 1024 * 1 * 4 = 4096 <= max_decompressed_bytes (4096),
        // so the RGBA check passes, while padded progressive i16 coefficients require
        // 3 * (32*4) * (1*4) * 64 * 2 = 196,608 bytes > coeff_budget (65,536 bytes).
        let jpg = [
            0xFF, 0xD8, // SOI
            0xFF, 0xC2, 0x00, 0x11, // SOF2 len=17
            8, 0, 1, 4, 0, 3, // 8-bit, height=1, width=1024, 3 components
            1, 0x44, 0, // Y 4x4
            2, 0x44, 0, // Cb 4x4
            3, 0x44, 0, // Cr 4x4
            0xFF, 0xD9, // EOI
        ];
        let err = decode_jpeg_rgba8(&jpg, 4096, 4096).unwrap_err();
        assert_eq!(err.code, "E-ASSET");
        assert!(
            err.message.contains("progressive coefficient memory")
                && err.message.contains("exceeds budget"),
            "expected progressive coeff_budget diagnostic, got: {}",
            err.message
        );
    }
}

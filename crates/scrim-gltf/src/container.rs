//! Clean-room GLB 2.0 binary container parser, strict RFC 4648 base64 `data:` URI
//! decoder, and bounded symlink/traversal-resistant file loader.

use std::collections::BTreeMap;

use scrim_core::Error;

use crate::asset_err;
use crate::schema::GltfRoot;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF" little-endian
const GLB_VERSION: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"

/// Parsed slices of a GLB 2.0 binary container.
pub(crate) struct GlbChunks<'a> {
    pub json: &'a [u8],
    pub bin: Option<&'a [u8]>,
}

/// Strictly parses a GLB 2.0 container per glTF 2.0 §4.4.
pub(crate) fn parse_glb(bytes: &[u8], max_bytes: u64) -> Result<GlbChunks<'_>, Error> {
    if (bytes.len() as u64) > max_bytes {
        return Err(asset_err(format!(
            "GLB payload size {} exceeds max_bytes={max_bytes}",
            bytes.len()
        )));
    }
    if bytes.len() < 12 {
        return Err(asset_err(format!(
            "GLB payload too short ({} bytes; minimum 12-byte header required)",
            bytes.len()
        )));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let declared_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;

    if magic != GLB_MAGIC {
        return Err(asset_err(format!(
            "invalid GLB magic 0x{magic:08x} (expected 0x{GLB_MAGIC:08x} \"glTF\")"
        )));
    }
    if version != GLB_VERSION {
        return Err(asset_err(format!(
            "unsupported GLB version {version} (expected {GLB_VERSION})"
        )));
    }
    if declared_len != bytes.len() {
        return Err(asset_err(format!(
            "GLB header length {declared_len} does not match actual buffer length {}",
            bytes.len()
        )));
    }
    if !declared_len.is_multiple_of(4) {
        return Err(asset_err(format!(
            "GLB length {declared_len} must be 4-byte aligned"
        )));
    }

    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    let mut chunk_index = 0usize;

    while offset < bytes.len() {
        if bytes.len() - offset < 8 {
            return Err(asset_err(format!(
                "truncated GLB chunk[{chunk_index}] header at byte offset {offset}"
            )));
        }
        let chunk_len = u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let chunk_type = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]);
        offset += 8;

        if !chunk_len.is_multiple_of(4) {
            return Err(asset_err(format!(
                "GLB chunk[{chunk_index}] length {chunk_len} is not 4-byte aligned"
            )));
        }
        let end = offset
            .checked_add(chunk_len)
            .ok_or_else(|| asset_err("GLB chunk length overflow"))?;
        if end > bytes.len() {
            return Err(asset_err(format!(
                "GLB chunk[{chunk_index}] overruns container ({end} > {})",
                bytes.len()
            )));
        }
        let data = &bytes[offset..end];
        offset = end;

        if chunk_index == 0 {
            if chunk_type != CHUNK_JSON {
                return Err(asset_err(format!(
                    "first GLB chunk must be JSON (0x{CHUNK_JSON:08x}), got 0x{chunk_type:08x}"
                )));
            }
            json_chunk = Some(data);
        } else if chunk_type == CHUNK_BIN {
            if bin_chunk.is_some() {
                return Err(asset_err("GLB contains duplicate BIN chunks"));
            }
            bin_chunk = Some(data);
        } else if chunk_type == CHUNK_JSON {
            return Err(asset_err("GLB contains duplicate JSON chunks"));
        }
        // Per glTF 2.0 §4.4.2, unrecognized non-first chunks are safely skipped.
        chunk_index += 1;
    }

    let json = json_chunk.ok_or_else(|| asset_err("GLB container is missing JSON chunk"))?;
    Ok(GlbChunks {
        json,
        bin: bin_chunk,
    })
}

/// Strictly decodes a `data:<mediatype>;base64,<payload>` URI with bounded output length.
pub(crate) fn decode_data_uri(uri: &str, max_bytes: usize) -> Result<(String, Vec<u8>), Error> {
    let Some(rest) = uri.strip_prefix("data:") else {
        return Err(asset_err("URI is not a data: URI"));
    };
    let Some((meta, payload)) = rest.split_once(";base64,") else {
        return Err(asset_err(
            "data: URI must use base64 encoding (`data:<mime>;base64,...`)",
        ));
    };
    let decoded = decode_base64_strict(payload, max_bytes)?;
    Ok((meta.to_string(), decoded))
}

/// Clean-room strict RFC 4648 base64 decoder (rejects whitespace, non-alphabet chars,
/// bad padding, non-zero trailing pad bits, and outputs exceeding `max_bytes`).
pub(crate) fn decode_base64_strict(input: &str, max_bytes: usize) -> Result<Vec<u8>, Error> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(asset_err(format!(
            "invalid base64 length {} (must be a multiple of 4)",
            bytes.len()
        )));
    }
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let quads = bytes.len() / 4;
    let pad = if bytes[bytes.len() - 1] == b'=' {
        if bytes[bytes.len() - 2] == b'=' { 2 } else { 1 }
    } else {
        0
    };
    let out_len = quads
        .checked_mul(3)
        .and_then(|n| n.checked_sub(pad))
        .ok_or_else(|| asset_err("base64 decoded length overflow"))?;
    if out_len > max_bytes {
        return Err(asset_err(format!(
            "base64 decoded payload ({out_len} bytes) exceeds limit {max_bytes}"
        )));
    }

    let decode_val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };

    let mut out = Vec::with_capacity(out_len);
    for (qi, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = qi + 1 == quads;
        let a = decode_val(chunk[0])
            .ok_or_else(|| asset_err(format!("invalid base64 byte at quad {qi}")))?;
        let b = decode_val(chunk[1])
            .ok_or_else(|| asset_err(format!("invalid base64 byte at quad {qi}")))?;

        if is_last && chunk[2] == b'=' && chunk[3] == b'=' {
            if (b & 0x0F) != 0 {
                return Err(asset_err("base64 has non-zero canonical padding bits"));
            }
            out.push((a << 2) | (b >> 4));
        } else if is_last && chunk[3] == b'=' {
            let c = decode_val(chunk[2])
                .ok_or_else(|| asset_err(format!("invalid base64 byte at quad {qi}")))?;
            if (c & 0x03) != 0 {
                return Err(asset_err("base64 has non-zero canonical padding bits"));
            }
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = decode_val(chunk[2])
                .ok_or_else(|| asset_err(format!("invalid base64 byte at quad {qi}")))?;
            let d = decode_val(chunk[3])
                .ok_or_else(|| asset_err(format!("invalid base64 byte at quad {qi}")))?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

/// Validates a relative resource URI (no absolute paths, `..`, backslashes, query/fragment,
/// percent-encoded escapes, or URL schemes).
pub(crate) fn validate_relative_uri(uri: &str) -> Result<(), Error> {
    if uri.is_empty() {
        return Err(asset_err("glTF external URI must not be empty"));
    }
    if uri.starts_with('/')
        || uri.starts_with('\\')
        || uri.contains('\\')
        || uri.contains('\0')
        || uri.contains(':')
        || uri.contains('?')
        || uri.contains('#')
        || uri.contains('%')
    {
        return Err(asset_err(format!(
            "glTF external URI `{uri}` must be a plain relative path without schemes, escapes, or backslashes"
        )));
    }
    for seg in uri.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(asset_err(format!(
                "glTF external URI `{uri}` contains disallowed path segment `{seg}`"
            )));
        }
    }
    Ok(())
}

/// Resolves all glTF `buffers[]` entries against an optional GLB BIN chunk, `data:` URIs,
/// and caller-supplied external buffer map, enforcing `remaining_bytes` total budget and
/// returning `(resolved_buffers, total_buffer_bytes)`.
pub(crate) fn resolve_buffers(
    doc: &GltfRoot,
    glb_bin: Option<&[u8]>,
    external: &BTreeMap<String, Vec<u8>>,
    remaining_bytes: u64,
) -> Result<(Vec<Vec<u8>>, u64), Error> {
    let mut resolved = Vec::with_capacity(doc.buffers.len());
    let mut total_bytes = 0u64;

    for (bi, buf) in doc.buffers.iter().enumerate() {
        let data: Vec<u8> = match buf.uri.as_deref() {
            None => {
                if bi != 0 {
                    return Err(asset_err(format!(
                        "glTF buffer[{bi}] has no URI (only buffer[0] may reference GLB BIN chunk)"
                    )));
                }
                let bin = glb_bin.ok_or_else(|| {
                    asset_err("glTF buffer[0] has no URI and no GLB BIN chunk was provided")
                })?;
                if bin.len() < buf.byte_length {
                    return Err(asset_err(format!(
                        "GLB BIN chunk ({} bytes) is shorter than buffer[0].byteLength ({})",
                        bin.len(),
                        buf.byte_length
                    )));
                }
                bin[..buf.byte_length].to_vec()
            }
            Some(uri) if uri.starts_with("data:") => {
                let remaining = remaining_bytes.saturating_sub(total_bytes) as usize;
                let (_, bytes) = decode_data_uri(uri, remaining)?;
                if bytes.len() < buf.byte_length {
                    return Err(asset_err(format!(
                        "glTF buffer[{bi}] data: URI decoded to {} bytes < declared byteLength {}",
                        bytes.len(),
                        buf.byte_length
                    )));
                }
                bytes[..buf.byte_length].to_vec()
            }
            Some(uri) => {
                validate_relative_uri(uri)?;
                let ext = external.get(uri).ok_or_else(|| {
                    asset_err(format!(
                        "glTF buffer[{bi}] references missing external URI `{uri}`"
                    ))
                })?;
                if ext.len() < buf.byte_length {
                    return Err(asset_err(format!(
                        "glTF external buffer `{uri}` ({} bytes) is shorter than declared byteLength {}",
                        ext.len(),
                        buf.byte_length
                    )));
                }
                ext[..buf.byte_length].to_vec()
            }
        };

        total_bytes = total_bytes
            .checked_add(data.len() as u64)
            .ok_or_else(|| asset_err("total glTF buffer bytes overflow"))?;
        if total_bytes > remaining_bytes {
            return Err(asset_err(format!(
                "total glTF asset bytes exceeds configured max_bytes budget (buffers={total_bytes}, remaining={remaining_bytes})"
            )));
        }
        resolved.push(data);
    }

    Ok((resolved, total_bytes))
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn read_file_bounded_no_symlink(
    path: &std::path::Path,
    max_bytes: u64,
) -> Result<Vec<u8>, Error> {
    use std::fs;
    use std::io::Read;

    let meta = fs::symlink_metadata(path)
        .map_err(|e| asset_err(format!("failed to stat `{}`: {e}", path.display())))?;
    if meta.file_type().is_symlink() {
        return Err(asset_err(format!(
            "refusing to follow symlink `{}`",
            path.display()
        )));
    }
    if !meta.is_file() {
        return Err(asset_err(format!(
            "asset path `{}` is not a regular file",
            path.display()
        )));
    }
    if meta.len() > max_bytes {
        return Err(asset_err(format!(
            "asset file `{}` size {} exceeds max_bytes={max_bytes}",
            path.display(),
            meta.len()
        )));
    }

    let file = fs::File::open(path)
        .map_err(|e| asset_err(format!("failed to open `{}`: {e}", path.display())))?;
    let open_meta = file
        .metadata()
        .map_err(|e| asset_err(format!("failed to stat open `{}`: {e}", path.display())))?;
    if !open_meta.is_file() {
        return Err(asset_err(format!(
            "open asset handle `{}` is not a regular file",
            path.display()
        )));
    }
    let mut buf = Vec::with_capacity((open_meta.len().min(max_bytes) as usize).min(1024 * 1024));
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| asset_err(format!("failed to read `{}`: {e}", path.display())))?;
    if (buf.len() as u64) > max_bytes {
        return Err(asset_err(format!(
            "asset file `{}` grew beyond max_bytes={max_bytes} during read",
            path.display()
        )));
    }
    Ok(buf)
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn load_external_uri_confined(
    base_dir_canon: &std::path::Path,
    uri: &str,
    max_bytes: u64,
) -> Result<Vec<u8>, Error> {
    use std::fs;

    validate_relative_uri(uri)?;
    // Walk every intermediate path segment to reject directory symlinks as well as file symlinks.
    let mut cur = base_dir_canon.to_path_buf();
    for seg in uri.split('/') {
        cur.push(seg);
        let meta = fs::symlink_metadata(&cur)
            .map_err(|e| asset_err(format!("failed to access external resource `{uri}`: {e}")))?;
        if meta.file_type().is_symlink() {
            return Err(asset_err(format!(
                "refusing to follow symlink in external resource `{uri}`"
            )));
        }
    }
    let resolved = fs::canonicalize(&cur).map_err(|e| {
        asset_err(format!(
            "failed to canonicalize external resource `{uri}`: {e}"
        ))
    })?;
    if !resolved.starts_with(base_dir_canon) {
        return Err(asset_err(format!(
            "external resource `{uri}` escapes asset base directory"
        )));
    }
    read_file_bounded_no_symlink(&resolved, max_bytes)
}

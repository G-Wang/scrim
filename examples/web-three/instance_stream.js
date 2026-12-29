/**
 * Pure ES module decoder for Scrim's opt-in `scrim-frame-typed-v1` binary instance stream
 * (`"SCRI"` v1, 32-byte little-endian header + fixed 128-byte per-instance records +
 * optional sparse record-index-keyed `material_ext` sidecar) and custom-surface inspector
 * helpers.
 *
 * Zero DOM / Three.js / bundler dependencies — shared directly between `viewer.js` and
 * headless Node.js test harnesses.
 *
 * WASM linear-memory lifetime note:
 *   Callers reading from WebAssembly linear memory MUST copy the slice immediately with
 *   `new Uint8Array(memory.buffer, ptr, len).slice()` (producing a detached-safe, 8-byte
 *   aligned ArrayBuffer) or decode synchronously before calling any subsequent WASM export
 *   that might grow linear memory and detach views over `memory.buffer`.
 */

export const INSTANCE_STREAM_MAGIC_BYTES = [0x53, 0x43, 0x52, 0x49]; // "SCRI"
export const INSTANCE_STREAM_VERSION = 1;
export const INSTANCE_STREAM_HEADER_BYTES = 32;
export const INSTANCE_STREAM_RECORD_STRIDE = 128;
export const INSTANCE_STREAM_NONE_U32 = 0xffffffff;
export const INSTANCE_FLAG_CAST_SHADOW = 1 << 0;

// Per-instance 128-byte record field byte offsets (all naturally aligned).
export const REC_OFF_ID = 0;
export const REC_OFF_ENTITY_INDEX = 8;
export const REC_OFF_MESH_IDX = 12;
export const REC_OFF_LABEL_IDX = 16;
export const REC_OFF_TEX_IDX = 20;
export const REC_OFF_FLAGS = 24;
export const REC_OFF_RESERVED = 28;
export const REC_OFF_POSITION = 32;
export const REC_OFF_ROTATION = 44;
export const REC_OFF_SCALE = 60;
export const REC_OFF_ALBEDO = 72;
export const REC_OFF_METALLIC = 88;
export const REC_OFF_ROUGHNESS = 92;
export const REC_OFF_EMISSIVE = 96;
export const REC_OFF_CHECKER_SCALE = 108;
export const REC_OFF_UV_SCALE = 112;
export const REC_OFF_UV_OFFSET = 120;

const U64_MAX = 0xffff_ffff_ffff_ffffn;
const CANONICAL_UINT_RE = /^(0|[1-9]\d*)$/;
const LOWER_HEX_128_RE = /^[0-9a-f]{32}$/;
const SURFACE_PARAM_LANES = ['x', 'y', 'z', 'w'];
const NATIVE_ONLY_WGSL_FALLBACK =
  'Base PBR material shown; custom WGSL eval_surface runs only in native scrim-render';

function isPlainObject(v) {
  return v !== null && typeof v === 'object' && !Array.isArray(v);
}

function isCanonicalU64Decimal(s) {
  if (typeof s !== 'string' || !CANONICAL_UINT_RE.test(s)) return false;
  return BigInt(s) <= U64_MAX;
}

function zeroSurfaceParams() {
  return [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];
}

function isZeroSurfaceParams(params) {
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      if (params[r][c] !== 0) return false;
    }
  }
  return true;
}

/**
 * Strictly validates and clones a 4x4 `surface_params` f32 matrix, canonicalizing `-0` to `0`.
 */
export function validateSurfaceParams4x4(raw, ctx = 'surface_params') {
  if (!Array.isArray(raw) || raw.length !== 4) {
    throw new Error(`${ctx}: expected 4x4 array of finite numbers`);
  }
  const out = new Array(4);
  for (let r = 0; r < 4; r += 1) {
    const row = raw[r];
    if (!Array.isArray(row) || row.length !== 4) {
      throw new Error(`${ctx}[${r}]: expected 4-element row of finite numbers`);
    }
    const dst = new Array(4);
    for (let c = 0; c < 4; c += 1) {
      const v = row[c];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        throw new Error(`${ctx}[${r}][${c}]: expected finite number`);
      }
      const f = Math.fround(v);
      if (!Number.isFinite(f)) {
        throw new Error(`${ctx}[${r}][${c}]: value ${v} overflows f32 range`);
      }
      dst[c] = f === 0 ? 0 : f;
    }
    out[r] = dst;
  }
  return out;
}

/**
 * Strictly validates and deep-clones a single `MaterialExtMeta` entry.
 */
export function validateMaterialExtEntry(raw, ctx = 'material_ext') {
  if (!isPlainObject(raw)) {
    throw new Error(`${ctx}: expected plain object`);
  }
  const keys = Object.keys(raw);
  if (keys.length === 0) {
    throw new Error(`${ctx}: must not be empty`);
  }
  for (const key of keys) {
    if (key !== 'custom_surface') {
      throw new Error(`${ctx}: unknown extension field "${key}"`);
    }
  }
  const csRaw = raw.custom_surface;
  if (!isPlainObject(csRaw)) {
    throw new Error(`${ctx}.custom_surface: expected plain object`);
  }
  const csKeys = Object.keys(csRaw);
  const allowedCs = new Set(['surface_shader', 'content_hash', 'surface_params']);
  for (const key of csKeys) {
    if (!allowedCs.has(key)) {
      throw new Error(`${ctx}.custom_surface: unknown field "${key}"`);
    }
  }
  if (
    !Object.prototype.hasOwnProperty.call(csRaw, 'surface_shader') ||
    !Object.prototype.hasOwnProperty.call(csRaw, 'content_hash') ||
    !Object.prototype.hasOwnProperty.call(csRaw, 'surface_params')
  ) {
    throw new Error(
      `${ctx}.custom_surface: missing required surface_shader/content_hash/surface_params fields`,
    );
  }

  let surfaceShader = null;
  if (csRaw.surface_shader !== null) {
    if (!isCanonicalU64Decimal(csRaw.surface_shader)) {
      throw new Error(
        `${ctx}.custom_surface.surface_shader: "${csRaw.surface_shader}" is not a canonical base-10 u64 string`,
      );
    }
    surfaceShader = csRaw.surface_shader;
  }

  let contentHash = null;
  if (csRaw.content_hash !== null) {
    if (surfaceShader === null) {
      throw new Error(
        `${ctx}.custom_surface.content_hash: cannot be non-null when surface_shader is null`,
      );
    }
    if (typeof csRaw.content_hash !== 'string' || !LOWER_HEX_128_RE.test(csRaw.content_hash)) {
      throw new Error(
        `${ctx}.custom_surface.content_hash: expected 32-char lowercase hex digest`,
      );
    }
    contentHash = csRaw.content_hash;
  }

  const surfaceParams = validateSurfaceParams4x4(
    csRaw.surface_params,
    `${ctx}.custom_surface.surface_params`,
  );
  if (surfaceShader === null && isZeroSurfaceParams(surfaceParams)) {
    throw new Error(
      `${ctx}.custom_surface: null surface_shader with all-zero surface_params is invalid`,
    );
  }

  return {
    custom_surface: {
      surface_shader: surfaceShader,
      content_hash: contentHash,
      surface_params: surfaceParams,
    },
  };
}

function validateMaterialExtMap(rawMap, instanceCount) {
  if (!isPlainObject(rawMap)) {
    throw new Error('decodeInstancesBin: frame.material_ext must be a plain object when present');
  }
  const byRecord = new Map();
  for (const key of Object.keys(rawMap)) {
    if (!CANONICAL_UINT_RE.test(key)) {
      throw new Error(`decodeInstancesBin: material_ext key "${key}" is not a canonical record index`);
    }
    const idx = Number(key);
    if (!Number.isSafeInteger(idx) || idx < 0 || idx >= instanceCount) {
      throw new Error(
        `decodeInstancesBin: material_ext record index ${key} out of bounds for instance_count ${instanceCount}`,
      );
    }
    byRecord.set(idx, validateMaterialExtEntry(rawMap[key], `material_ext[${key}]`));
  }
  return byRecord;
}

function validateSurfaceShadersMeta(rawMap) {
  if (!isPlainObject(rawMap)) {
    throw new Error('decodeTypedFrameEnvelope: frame.surface_shaders must be a plain object');
  }
  const allowedEntryKeys = new Set(['byte_size', 'content_hash']);
  const out = {};
  for (const key of Object.keys(rawMap)) {
    if (!isCanonicalU64Decimal(key)) {
      throw new Error(
        `decodeTypedFrameEnvelope: surface_shaders key "${key}" is not a canonical base-10 u64 string`,
      );
    }
    const entry = rawMap[key];
    if (!isPlainObject(entry)) {
      throw new Error(`decodeTypedFrameEnvelope: surface_shaders["${key}"] must be an object`);
    }
    for (const ek of Object.keys(entry)) {
      if (!allowedEntryKeys.has(ek)) {
        throw new Error(
          `decodeTypedFrameEnvelope: surface_shaders["${key}"] has unknown field "${ek}"`,
        );
      }
    }
    if (
      typeof entry.byte_size !== 'number' ||
      !Number.isSafeInteger(entry.byte_size) ||
      entry.byte_size < 0
    ) {
      throw new Error(
        `decodeTypedFrameEnvelope: surface_shaders["${key}"].byte_size must be a non-negative integer`,
      );
    }
    if (typeof entry.content_hash !== 'string' || !LOWER_HEX_128_RE.test(entry.content_hash)) {
      throw new Error(
        `decodeTypedFrameEnvelope: surface_shaders["${key}"].content_hash must be a 32-char lowercase hex digest`,
      );
    }
    out[key] = {
      byte_size: entry.byte_size,
      content_hash: entry.content_hash,
    };
  }
  return out;
}

function cloneMaterialExt(ext) {
  return {
    custom_surface: {
      surface_shader: ext.custom_surface.surface_shader,
      content_hash: ext.custom_surface.content_hash,
      surface_params: ext.custom_surface.surface_params.map((row) => row.slice()),
    },
  };
}

function toUint8Array(bin) {
  if (bin instanceof Uint8Array) return bin;
  if (bin instanceof ArrayBuffer) return new Uint8Array(bin);
  if (ArrayBuffer.isView(bin)) {
    return new Uint8Array(bin.buffer, bin.byteOffset, bin.byteLength);
  }
  throw new Error('typed instance stream must be a Uint8Array, ArrayBuffer, or TypedArray view');
}

/**
 * Validates and parses the 32-byte `"SCRI"` v1 binary header without allocating per-instance objects.
 */
export function readInstanceHeader(bin) {
  const bytes = toUint8Array(bin);
  if (bytes.byteLength < INSTANCE_STREAM_HEADER_BYTES) {
    throw new Error(
      `typed instance stream too short: ${bytes.byteLength} < ${INSTANCE_STREAM_HEADER_BYTES}`,
    );
  }
  for (let i = 0; i < 4; i += 1) {
    if (bytes[i] !== INSTANCE_STREAM_MAGIC_BYTES[i]) {
      throw new Error('typed instance stream magic mismatch (expected "SCRI")');
    }
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint32(4, true);
  if (version !== INSTANCE_STREAM_VERSION) {
    throw new Error(`unsupported typed instance stream version ${version}`);
  }
  const instanceCount = dv.getUint32(8, true);
  const recordStride = dv.getUint32(12, true);
  if (recordStride !== INSTANCE_STREAM_RECORD_STRIDE) {
    throw new Error(
      `unexpected typed instance record stride ${recordStride} (expected ${INSTANCE_STREAM_RECORD_STRIDE})`,
    );
  }
  const meshDictLen = dv.getUint32(16, true);
  const labelDictLen = dv.getUint32(20, true);
  const textureDictLen = dv.getUint32(24, true);
  const headerFlags = dv.getUint32(28, true);
  if (headerFlags !== 0) {
    throw new Error(`unsupported typed instance stream header flags 0x${headerFlags.toString(16)}`);
  }
  const expectedLen = INSTANCE_STREAM_HEADER_BYTES + instanceCount * INSTANCE_STREAM_RECORD_STRIDE;
  if (bytes.byteLength !== expectedLen) {
    throw new Error(
      `typed instance stream byte length ${bytes.byteLength} != expected ${expectedLen}`,
    );
  }
  return {
    version,
    instanceCount,
    recordStride,
    meshDictLen,
    labelDictLen,
    textureDictLen,
    headerFlags,
  };
}

/**
 * Decodes a `scrim-frame-typed-v1` binary instance buffer, its metadata dictionaries, and
 * optional sparse `material_ext` sidecar into the exact instance object array shape emitted
 * by `scrim-frame-v1` (`wasm_frame_json`).
 */
export function decodeInstancesBin(frameMeta, bin) {
  if (!frameMeta || typeof frameMeta !== 'object') {
    throw new Error('decodeInstancesBin: missing frame metadata object');
  }
  const bytes = toUint8Array(bin);
  const hdr = readInstanceHeader(bytes);

  if (frameMeta.stream_version !== undefined && frameMeta.stream_version !== hdr.version) {
    throw new Error(
      `typed stream version mismatch: envelope=${frameMeta.stream_version}, bin=${hdr.version}`,
    );
  }
  if (
    frameMeta.stream_header_bytes !== undefined &&
    frameMeta.stream_header_bytes !== INSTANCE_STREAM_HEADER_BYTES
  ) {
    throw new Error(`typed stream header bytes mismatch: ${frameMeta.stream_header_bytes}`);
  }
  if (
    frameMeta.instance_stride_bytes !== undefined &&
    frameMeta.instance_stride_bytes !== hdr.recordStride
  ) {
    throw new Error(
      `typed stream stride mismatch: envelope=${frameMeta.instance_stride_bytes}, bin=${hdr.recordStride}`,
    );
  }
  if (frameMeta.instance_count !== undefined && frameMeta.instance_count !== hdr.instanceCount) {
    throw new Error(
      `typed stream instance_count mismatch: envelope=${frameMeta.instance_count}, bin=${hdr.instanceCount}`,
    );
  }

  const meshDict = frameMeta.mesh_dict;
  const labelDict = frameMeta.label_dict;
  const texDict = frameMeta.texture_key_dict;
  if (!Array.isArray(meshDict) || !Array.isArray(labelDict) || !Array.isArray(texDict)) {
    throw new Error('decodeInstancesBin: frame metadata missing mesh_dict/label_dict/texture_key_dict');
  }
  if (
    meshDict.length !== hdr.meshDictLen ||
    labelDict.length !== hdr.labelDictLen ||
    texDict.length !== hdr.textureDictLen
  ) {
    throw new Error('typed instance stream dictionary lengths do not match metadata envelope');
  }

  const extByRecord =
    frameMeta.material_ext !== undefined
      ? validateMaterialExtMap(frameMeta.material_ext, hdr.instanceCount)
      : null;

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const out = new Array(hdr.instanceCount);

  for (let i = 0; i < hdr.instanceCount; i += 1) {
    const base = INSTANCE_STREAM_HEADER_BYTES + i * INSTANCE_STREAM_RECORD_STRIDE;
    const idStr = dv.getBigUint64(base + REC_OFF_ID, true).toString();
    const entityRaw = dv.getUint32(base + REC_OFF_ENTITY_INDEX, true);
    const entityIndex = entityRaw === INSTANCE_STREAM_NONE_U32 ? null : entityRaw;
    const meshIdx = dv.getUint32(base + REC_OFF_MESH_IDX, true);
    const labelIdx = dv.getUint32(base + REC_OFF_LABEL_IDX, true);
    const texRaw = dv.getUint32(base + REC_OFF_TEX_IDX, true);
    const flags = dv.getUint32(base + REC_OFF_FLAGS, true);
    const reserved = dv.getUint32(base + REC_OFF_RESERVED, true);

    if ((flags & ~INSTANCE_FLAG_CAST_SHADOW) !== 0 || reserved !== 0) {
      throw new Error(
        `typed instance ${i}: unknown flags (0x${flags.toString(16)}) or reserved bits (0x${reserved.toString(16)})`,
      );
    }
    if (meshIdx >= meshDict.length) {
      throw new Error(`typed instance ${i}: mesh_idx ${meshIdx} out of bounds (${meshDict.length})`);
    }
    if (labelIdx >= labelDict.length) {
      throw new Error(
        `typed instance ${i}: label_idx ${labelIdx} out of bounds (${labelDict.length})`,
      );
    }
    let baseColorTexture = null;
    if (texRaw !== INSTANCE_STREAM_NONE_U32) {
      if (texRaw >= texDict.length) {
        throw new Error(`typed instance ${i}: tex_idx ${texRaw} out of bounds (${texDict.length})`);
      }
      baseColorTexture = texDict[texRaw];
    }

    const material = {
      albedo: [
        dv.getFloat32(base + REC_OFF_ALBEDO, true),
        dv.getFloat32(base + REC_OFF_ALBEDO + 4, true),
        dv.getFloat32(base + REC_OFF_ALBEDO + 8, true),
        dv.getFloat32(base + REC_OFF_ALBEDO + 12, true),
      ],
      metallic: dv.getFloat32(base + REC_OFF_METALLIC, true),
      roughness: dv.getFloat32(base + REC_OFF_ROUGHNESS, true),
      emissive: [
        dv.getFloat32(base + REC_OFF_EMISSIVE, true),
        dv.getFloat32(base + REC_OFF_EMISSIVE + 4, true),
        dv.getFloat32(base + REC_OFF_EMISSIVE + 8, true),
      ],
      checker_scale: dv.getFloat32(base + REC_OFF_CHECKER_SCALE, true),
      base_color_texture: baseColorTexture,
      uv_scale: [
        dv.getFloat32(base + REC_OFF_UV_SCALE, true),
        dv.getFloat32(base + REC_OFF_UV_SCALE + 4, true),
      ],
      uv_offset: [
        dv.getFloat32(base + REC_OFF_UV_OFFSET, true),
        dv.getFloat32(base + REC_OFF_UV_OFFSET + 4, true),
      ],
    };
    const ext = extByRecord ? extByRecord.get(i) : undefined;
    if (ext !== undefined) {
      material.ext = cloneMaterialExt(ext);
    }

    out[i] = {
      id: idStr,
      entity_index: entityIndex,
      label: labelDict[labelIdx],
      mesh: meshDict[meshIdx],
      position: [
        dv.getFloat32(base + REC_OFF_POSITION, true),
        dv.getFloat32(base + REC_OFF_POSITION + 4, true),
        dv.getFloat32(base + REC_OFF_POSITION + 8, true),
      ],
      rotation: [
        dv.getFloat32(base + REC_OFF_ROTATION, true),
        dv.getFloat32(base + REC_OFF_ROTATION + 4, true),
        dv.getFloat32(base + REC_OFF_ROTATION + 8, true),
        dv.getFloat32(base + REC_OFF_ROTATION + 12, true),
      ],
      scale: [
        dv.getFloat32(base + REC_OFF_SCALE, true),
        dv.getFloat32(base + REC_OFF_SCALE + 4, true),
        dv.getFloat32(base + REC_OFF_SCALE + 8, true),
      ],
      material,
      cast_shadow: (flags & INSTANCE_FLAG_CAST_SHADOW) !== 0,
    };
  }
  return out;
}

/**
 * Enforces strict consistency between an instance's `custom_surface` metadata and
 * `frame.surface_shaders`:
 *   - If `frame.surface_shaders[key]` provides a `content_hash`, `cs.content_hash` MUST equal it
 *     (rejecting both `null` and mismatched digests).
 *   - If `key` is absent from `frame.surface_shaders` (or `frame.surface_shaders` is omitted),
 *     `cs.content_hash` MUST be `null` (preventing dangling shaders from masquerading as resolved).
 */
export function assertCustomSurfaceMatchesFrameShaders(
  cs,
  frameSurfaceShaders,
  ctx = 'material.ext',
) {
  if (!cs || cs.surface_shader === null) return;
  const key = cs.surface_shader;
  const hasMap = isPlainObject(frameSurfaceShaders);
  const shaderEntry =
    hasMap && Object.prototype.hasOwnProperty.call(frameSurfaceShaders, key)
      ? frameSurfaceShaders[key]
      : null;
  if (shaderEntry === null) {
    if (cs.content_hash !== null) {
      throw new Error(
        `${ctx}.custom_surface.content_hash (${cs.content_hash}) cannot be non-null when shader key "${key}" is missing from frame.surface_shaders`,
      );
    }
    return;
  }
  const frameHash =
    typeof shaderEntry.content_hash === 'string' && LOWER_HEX_128_RE.test(shaderEntry.content_hash)
      ? shaderEntry.content_hash
      : null;
  if (frameHash !== null) {
    if (cs.content_hash !== frameHash) {
      throw new Error(
        `${ctx}.custom_surface.content_hash (${cs.content_hash}) does not match frame.surface_shaders["${key}"].content_hash (${frameHash})`,
      );
    }
  } else if (cs.content_hash !== null) {
    throw new Error(
      `${ctx}.custom_surface.content_hash (${cs.content_hash}) cannot be non-null when frame.surface_shaders["${key}"] has no content_hash`,
    );
  }
}

/**
 * Combines a parsed `scrim-frame-typed-v1` metadata envelope with its `"SCRI"` v1 binary
 * buffer into a viewer-compatible envelope containing `frame.instances`.
 */
export function decodeTypedFrameEnvelope(typedEnvelope, bin) {
  if (!typedEnvelope || typeof typedEnvelope !== 'object') {
    throw new Error('decodeTypedFrameEnvelope: expected parsed envelope object');
  }
  if (typedEnvelope.format !== 'scrim-frame-typed-v1') {
    throw new Error(
      `decodeTypedFrameEnvelope: unexpected format "${typedEnvelope.format}" (expected "scrim-frame-typed-v1")`,
    );
  }
  const f = typedEnvelope.frame;
  const instances = decodeInstancesBin(f, bin);
  const frameOut = {
    tick: f.tick,
    elapsed_s: f.elapsed_s,
    camera: f.camera,
    environment: f.environment,
    sun: f.sun,
    point_lights: f.point_lights,
    custom_mesh_names: f.custom_mesh_names,
    textures: f.textures,
  };
  let surfaceShaders = null;
  if (f.surface_shaders !== undefined) {
    surfaceShaders = validateSurfaceShadersMeta(f.surface_shaders);
    frameOut.surface_shaders = surfaceShaders;
  }
  for (let i = 0; i < instances.length; i += 1) {
    const cs = instances[i].material.ext?.custom_surface;
    if (cs) {
      assertCustomSurfaceMatchesFrameShaders(cs, surfaceShaders, `decodeTypedFrameEnvelope: material_ext[${i}]`);
    }
  }
  frameOut.instances = instances;
  return {
    format: typedEnvelope.format,
    seed: typedEnvelope.seed,
    tick_hz: typedEnvelope.tick_hz,
    tick: typedEnvelope.tick,
    elapsed_s: typedEnvelope.elapsed_s,
    sim_hash: typedEnvelope.sim_hash,
    ir_hash: typedEnvelope.ir_hash,
    entries_count: typedEnvelope.entries_count,
    frame: frameOut,
  };
}

// ---------------------------------------------------------------------------
// Custom Surface Inspector Helpers (Zero DOM / Zero Three.js)
// ---------------------------------------------------------------------------

function normalizeRawShaderKey(raw) {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'string') {
    return isCanonicalU64Decimal(raw) ? raw : null;
  }
  if (typeof raw === 'number' && Number.isSafeInteger(raw) && raw >= 0) {
    return String(raw);
  }
  return null;
}

/**
 * Extracts normalized custom-surface inspector metadata from either:
 *   1. Packed `scrim-frame-v1` / decoded `scrim-frame-typed-v1` (`inst.material.ext.custom_surface`), or
 *   2. Raw offline Rust `serde_json::to_string(&Frame)` dumps (`inst.material.surface_shader` / `surface_params`).
 *
 * Throws loudly on malformed `material.ext`, conflicting `material.ext` + raw surface fields,
 * or inconsistent `content_hash` between `material.ext` and `frame.surface_shaders`.
 * Returns `null` for plain base PBR instances with no custom surface shader or parameters.
 */
export function normalizeCustomSurface(inst, frame = null) {
  const mat = inst?.material;
  if (!isPlainObject(mat)) return null;

  const hasExt = mat.ext !== undefined;
  const hasRawField = mat.surface_shader !== undefined || mat.surface_params !== undefined;
  if (hasExt && hasRawField) {
    throw new Error(
      'material cannot carry both material.ext and raw material.surface_shader/surface_params',
    );
  }

  if (hasExt) {
    const validated = validateMaterialExtEntry(mat.ext, 'material.ext').custom_surface;
    if (frame !== null) {
      assertCustomSurfaceMatchesFrameShaders(validated, frame.surface_shaders, 'material.ext');
    }
    const shaderEntry =
      validated.surface_shader !== null &&
      isPlainObject(frame?.surface_shaders) &&
      Object.prototype.hasOwnProperty.call(frame.surface_shaders, validated.surface_shader)
        ? frame.surface_shaders[validated.surface_shader]
        : null;
    const hasSource = typeof shaderEntry?.source === 'string';
    const contentHash = validated.content_hash;
    const out = {
      native_only_wgsl: true,
      webgl_fallback: NATIVE_ONLY_WGSL_FALLBACK,
      surface_shader: validated.surface_shader,
      content_hash: contentHash,
      shader_missing: validated.surface_shader !== null && contentHash === null && !hasSource,
      surface_params: validated.surface_params,
    };
    if (hasSource) {
      out.source_bytes = new TextEncoder().encode(shaderEntry.source).length;
    }
    return out;
  }

  const hasRawShader = mat.surface_shader !== undefined && mat.surface_shader !== null;
  const hasRawParams = mat.surface_params !== undefined && mat.surface_params !== null;
  if (!hasRawShader && !hasRawParams) return null;

  const surfaceShader = normalizeRawShaderKey(mat.surface_shader);
  if (hasRawShader && surfaceShader === null) {
    throw new Error(`invalid raw material.surface_shader key: ${String(mat.surface_shader)}`);
  }
  const surfaceParams = hasRawParams
    ? validateSurfaceParams4x4(mat.surface_params, 'material.surface_params')
    : zeroSurfaceParams();
  if (surfaceShader === null && isZeroSurfaceParams(surfaceParams)) {
    return null;
  }

  const shaderEntry =
    surfaceShader !== null &&
    isPlainObject(frame?.surface_shaders) &&
    Object.prototype.hasOwnProperty.call(frame.surface_shaders, surfaceShader)
      ? frame.surface_shaders[surfaceShader]
      : null;
  const hasSource = typeof shaderEntry?.source === 'string';
  const contentHash =
    typeof shaderEntry?.content_hash === 'string' && LOWER_HEX_128_RE.test(shaderEntry.content_hash)
      ? shaderEntry.content_hash
      : null;
  const out = {
    native_only_wgsl: true,
    webgl_fallback: NATIVE_ONLY_WGSL_FALLBACK,
    surface_shader: surfaceShader,
    content_hash: contentHash,
    shader_missing: surfaceShader !== null && contentHash === null && !hasSource,
    surface_params: surfaceParams,
  };
  if (hasSource) {
    out.source_bytes = new TextEncoder().encode(shaderEntry.source).length;
  }
  return out;
}

/**
 * Compares two 4x4 `surface_params` matrices lane-by-lane and returns all differing slots.
 */
export function diffSurfaceParams(currentParams, peerParams) {
  const deltas = [];
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      const cur = currentParams[r][c] === 0 ? 0 : currentParams[r][c];
      const peer = peerParams[r][c] === 0 ? 0 : peerParams[r][c];
      if (!Object.is(cur, peer)) {
        deltas.push({
          row: r,
          col: c,
          slot: `params[${r}].${SURFACE_PARAM_LANES[c]}`,
          current: cur,
          peer,
          delta: cur - peer,
        });
      }
    }
  }
  return deltas;
}

/**
 * Builds the inspector summary for `frame.instances[recordIndex]`, including native-only
 * WGSL flagging, non-zero `surface_params` lanes, and per-slot deltas against all peer
 * instances in `frame` sharing the same `surface_shader` key (keyed by record index so
 * repeated `Instance::id` values never collide).
 */
export function summarizeCustomSurfaceForInspector(frame, recordIndex) {
  if (
    !frame ||
    !Array.isArray(frame.instances) ||
    !Number.isInteger(recordIndex) ||
    recordIndex < 0 ||
    recordIndex >= frame.instances.length
  ) {
    return null;
  }
  const inst = frame.instances[recordIndex];
  const cs = normalizeCustomSurface(inst, frame);
  if (!cs) return null;

  const nonZeroParams = [];
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      const val = cs.surface_params[r][c];
      if (val !== 0) {
        nonZeroParams.push({
          row: r,
          col: c,
          slot: `params[${r}].${SURFACE_PARAM_LANES[c]}`,
          value: val,
        });
      }
    }
  }

  const sharedShaderPeers = [];
  if (cs.surface_shader !== null) {
    for (let i = 0; i < frame.instances.length; i += 1) {
      if (i === recordIndex) continue;
      const peerInst = frame.instances[i];
      const peerCs = normalizeCustomSurface(peerInst, frame);
      if (!peerCs || peerCs.surface_shader !== cs.surface_shader) continue;
      const paramDeltas = diffSurfaceParams(cs.surface_params, peerCs.surface_params);
      sharedShaderPeers.push({
        record_index: i,
        id: String(peerInst.id),
        label: String(peerInst.label ?? ''),
        identical_params: paramDeltas.length === 0,
        param_deltas: paramDeltas,
      });
    }
  }

  return {
    ...cs,
    record_index: recordIndex,
    non_zero_params: nonZeroParams,
    shared_shader_peers: sharedShaderPeers,
  };
}

/**
 * Counts custom-surface instances, unique shader keys, and dangling shader references in `frame`.
 */
export function countCustomSurfaceInstances(frame) {
  const instances = Array.isArray(frame?.instances) ? frame.instances : [];
  let total = 0;
  let dangling = 0;
  const shaderSet = new Set();
  for (let i = 0; i < instances.length; i += 1) {
    const cs = normalizeCustomSurface(instances[i], frame);
    if (!cs) continue;
    total += 1;
    if (cs.surface_shader !== null) shaderSet.add(cs.surface_shader);
    if (cs.shader_missing) dangling += 1;
  }
  const uniqueShaders = Array.from(shaderSet).sort((a, b) => {
    const diff = BigInt(a) - BigInt(b);
    return diff < 0n ? -1 : diff > 0n ? 1 : 0;
  });
  return { total, unique_shaders: uniqueShaders, dangling };
}

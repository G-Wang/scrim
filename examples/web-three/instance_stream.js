/**
 * Pure ES module decoder for Scrim's opt-in `scrim-frame-typed-v1` binary instance stream
 * (`"SCRI"` v1, 32-byte little-endian header + fixed 128-byte per-instance records).
 *
 * Zero DOM / Three.js / bundler dependencies — shared directly between `viewer.js` and
 * the headless Node CI ABI harness.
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
 * Decodes a `scrim-frame-typed-v1` binary instance buffer and its metadata dictionaries into
 * the exact instance object array shape emitted by `scrim-frame-v1` (`wasm_frame_json`).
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
      material: {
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
      },
      cast_shadow: (flags & INSTANCE_FLAG_CAST_SHADOW) !== 0,
    };
  }
  return out;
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
  return {
    format: typedEnvelope.format,
    seed: typedEnvelope.seed,
    tick_hz: typedEnvelope.tick_hz,
    tick: typedEnvelope.tick,
    elapsed_s: typedEnvelope.elapsed_s,
    sim_hash: typedEnvelope.sim_hash,
    ir_hash: typedEnvelope.ir_hash,
    entries_count: typedEnvelope.entries_count,
    frame: {
      tick: f.tick,
      elapsed_s: f.elapsed_s,
      camera: f.camera,
      environment: f.environment,
      sun: f.sun,
      point_lights: f.point_lights,
      custom_mesh_names: f.custom_mesh_names,
      textures: f.textures,
      instances,
    },
  };
}

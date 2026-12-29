import test from 'node:test';
import assert from 'node:assert/strict';
import {
  INSTANCE_FLAG_CAST_SHADOW,
  INSTANCE_STREAM_HEADER_BYTES,
  INSTANCE_STREAM_MAGIC_BYTES,
  INSTANCE_STREAM_NONE_U32,
  INSTANCE_STREAM_RECORD_STRIDE,
  INSTANCE_STREAM_VERSION,
  REC_OFF_ALBEDO,
  REC_OFF_CHECKER_SCALE,
  REC_OFF_EMISSIVE,
  REC_OFF_ENTITY_INDEX,
  REC_OFF_FLAGS,
  REC_OFF_ID,
  REC_OFF_LABEL_IDX,
  REC_OFF_MESH_IDX,
  REC_OFF_METALLIC,
  REC_OFF_POSITION,
  REC_OFF_RESERVED,
  REC_OFF_ROTATION,
  REC_OFF_ROUGHNESS,
  REC_OFF_SCALE,
  REC_OFF_TEX_IDX,
  REC_OFF_UV_OFFSET,
  REC_OFF_UV_SCALE,
  countCustomSurfaceInstances,
  decodeInstancesBin,
  decodeTypedFrameEnvelope,
  diffSurfaceParams,
  normalizeCustomSurface,
  summarizeCustomSurfaceForInspector,
  validateMaterialExtEntry,
} from './instance_stream.js';

function packTestStream(records, meshDictLen, labelDictLen, texDictLen) {
  const bytes = new Uint8Array(
    INSTANCE_STREAM_HEADER_BYTES + records.length * INSTANCE_STREAM_RECORD_STRIDE,
  );
  for (let i = 0; i < 4; i += 1) bytes[i] = INSTANCE_STREAM_MAGIC_BYTES[i];
  const dv = new DataView(bytes.buffer);
  dv.setUint32(4, INSTANCE_STREAM_VERSION, true);
  dv.setUint32(8, records.length, true);
  dv.setUint32(12, INSTANCE_STREAM_RECORD_STRIDE, true);
  dv.setUint32(16, meshDictLen, true);
  dv.setUint32(20, labelDictLen, true);
  dv.setUint32(24, texDictLen, true);
  dv.setUint32(28, 0, true);

  for (let i = 0; i < records.length; i += 1) {
    const r = records[i];
    const base = INSTANCE_STREAM_HEADER_BYTES + i * INSTANCE_STREAM_RECORD_STRIDE;
    dv.setBigUint64(base + REC_OFF_ID, BigInt(r.id), true);
    dv.setUint32(base + REC_OFF_ENTITY_INDEX, INSTANCE_STREAM_NONE_U32, true);
    dv.setUint32(base + REC_OFF_MESH_IDX, r.meshIdx ?? 0, true);
    dv.setUint32(base + REC_OFF_LABEL_IDX, r.labelIdx ?? 0, true);
    dv.setUint32(base + REC_OFF_TEX_IDX, INSTANCE_STREAM_NONE_U32, true);
    dv.setUint32(base + REC_OFF_FLAGS, INSTANCE_FLAG_CAST_SHADOW, true);
    dv.setUint32(base + REC_OFF_RESERVED, 0, true);
    dv.setFloat32(base + REC_OFF_POSITION, r.pos?.[0] ?? 0, true);
    dv.setFloat32(base + REC_OFF_POSITION + 4, r.pos?.[1] ?? 0, true);
    dv.setFloat32(base + REC_OFF_POSITION + 8, r.pos?.[2] ?? 0, true);
    dv.setFloat32(base + REC_OFF_ROTATION + 12, 1, true);
    dv.setFloat32(base + REC_OFF_SCALE, 1, true);
    dv.setFloat32(base + REC_OFF_SCALE + 4, 1, true);
    dv.setFloat32(base + REC_OFF_SCALE + 8, 1, true);
    dv.setFloat32(base + REC_OFF_ALBEDO, 0.7, true);
    dv.setFloat32(base + REC_OFF_ALBEDO + 4, 0.7, true);
    dv.setFloat32(base + REC_OFF_ALBEDO + 8, 0.7, true);
    dv.setFloat32(base + REC_OFF_ALBEDO + 12, 1, true);
    dv.setFloat32(base + REC_OFF_METALLIC, 0.9, true);
    dv.setFloat32(base + REC_OFF_ROUGHNESS, 0.25, true);
    dv.setFloat32(base + REC_OFF_EMISSIVE, 0, true);
    dv.setFloat32(base + REC_OFF_EMISSIVE + 4, 0, true);
    dv.setFloat32(base + REC_OFF_EMISSIVE + 8, 0, true);
    dv.setFloat32(base + REC_OFF_CHECKER_SCALE, 0, true);
    dv.setFloat32(base + REC_OFF_UV_SCALE, 1, true);
    dv.setFloat32(base + REC_OFF_UV_SCALE + 4, 1, true);
    dv.setFloat32(base + REC_OFF_UV_OFFSET, 0, true);
    dv.setFloat32(base + REC_OFF_UV_OFFSET + 4, 0, true);
  }
  return bytes;
}

test('two-instance shared shader parameter delta survives typed stream and JSON inspector paths', () => {
  const highShaderKey = '18446744073709551610'; // u64::MAX - 5 (> 2^53)
  const danglingKey = '9007199254741091'; // (1 << 53) + 99
  const shaderHash = '0123456789abcdef0123456789abcdef';

  const bin = packTestStream(
    [
      { id: '77', labelIdx: 0, pos: [-1.5, 0.5, 0] }, // cold steel (repeated id=77)
      { id: '77', labelIdx: 1, pos: [1.5, 0.5, 0] }, // red-hot steel (repeated id=77)
      { id: '88', labelIdx: 2, pos: [0, 0.5, -2] }, // plain base PBR
      { id: '99', labelIdx: 3, pos: [0, 1, 2] }, // dangling shader key
      { id: '100', labelIdx: 4, pos: [2, 1, 2] }, // params-only
    ],
    1,
    5,
    0,
  );

  const typedEnvelope = {
    format: 'scrim-frame-typed-v1',
    seed: '7',
    tick_hz: 60,
    tick: 12,
    elapsed_s: 0.2,
    sim_hash: '0000000000000001',
    ir_hash: '0000000000000002',
    entries_count: 0,
    frame: {
      tick: 12,
      elapsed_s: 0.2,
      camera: { eye: [0, 2, 5], target: [0, 0, 0], up: [0, 1, 0], fov_y_deg: 45, near: 0.1, far: 100 },
      environment: {
        sky_top: [0.1, 0.2, 0.4],
        sky_horizon: [0.5, 0.6, 0.8],
        ground_color: [0.1, 0.1, 0.1],
        ambient_intensity: 0.3,
        fog_color: [0.5, 0.6, 0.8],
        fog_density: 0,
      },
      sun: { direction: [0, -1, 0], color: [1, 1, 1], intensity: 2, casts_shadow: true },
      point_lights: [],
      custom_mesh_names: [],
      textures: {},
      surface_shaders: {
        [highShaderKey]: { byte_size: 142, content_hash: shaderHash },
      },
      instance_count: 5,
      stream_version: 1,
      stream_header_bytes: 32,
      instance_stride_bytes: 128,
      mesh_dict: [{ Cube: { half_extents: [0.5, 0.5, 0.5] } }],
      label_dict: ['steel_cold', 'steel_hot', 'plain_anvil', 'dangling_prop', 'params_only'],
      texture_key_dict: [],
      material_ext: {
        0: {
          custom_surface: {
            surface_shader: highShaderKey,
            content_hash: shaderHash,
            surface_params: [
              [0, 0, 0, 0],
              [0, 0, -0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0],
            ],
          },
        },
        1: {
          custom_surface: {
            surface_shader: highShaderKey,
            content_hash: shaderHash,
            surface_params: [
              [8, 0, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, -0.5],
              [0, 1.25, 0, 0],
            ],
          },
        },
        3: {
          custom_surface: {
            surface_shader: danglingKey,
            content_hash: null,
            surface_params: [
              [0, 0, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0],
            ],
          },
        },
        4: {
          custom_surface: {
            surface_shader: null,
            content_hash: null,
            surface_params: [
              [0, 0, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 0],
              [0, 0, 0, 2.5],
            ],
          },
        },
      },
    },
  };

  const decoded = decodeTypedFrameEnvelope(typedEnvelope, bin);
  assert.equal(decoded.frame.instances.length, 5);
  assert.deepEqual(decoded.frame.surface_shaders, typedEnvelope.frame.surface_shaders);

  // Plain PBR record 2 carries no `ext`.
  assert.equal(decoded.frame.instances[2].material.ext, undefined);
  assert.equal(summarizeCustomSurfaceForInspector(decoded.frame, 2), null);

  // Canonicalized -0 -> +0 in record 0.
  assert.equal(
    Object.is(decoded.frame.instances[0].material.ext.custom_surface.surface_params[1][2], 0),
    true,
  );

  // Deep-clone isolation: mutating decoded output does not alter input envelope.
  const clonedHot = structuredClone(decoded);
  clonedHot.frame.instances[1].material.ext.custom_surface.surface_params[0][0] = 999;
  assert.equal(
    typedEnvelope.frame.material_ext[1].custom_surface.surface_params[0][0],
    8,
  );

  // Inspector summary on hot steel (record 1) flags native-only WGSL and reports exact deltas vs cold steel (record 0).
  const hotSummary = summarizeCustomSurfaceForInspector(decoded.frame, 1);
  assert.equal(hotSummary.native_only_wgsl, true);
  assert.equal(hotSummary.shader_missing, false);
  assert.equal(hotSummary.surface_shader, highShaderKey);
  assert.equal(hotSummary.content_hash, shaderHash);
  assert.deepEqual(hotSummary.non_zero_params, [
    { row: 0, col: 0, slot: 'params[0].x', value: 8 },
    { row: 2, col: 3, slot: 'params[2].w', value: -0.5 },
    { row: 3, col: 1, slot: 'params[3].y', value: 1.25 },
  ]);
  assert.equal(hotSummary.shared_shader_peers.length, 1);
  assert.equal(hotSummary.shared_shader_peers[0].record_index, 0);
  assert.equal(hotSummary.shared_shader_peers[0].id, '77');
  assert.equal(hotSummary.shared_shader_peers[0].label, 'steel_cold');
  assert.equal(hotSummary.shared_shader_peers[0].identical_params, false);
  assert.deepEqual(hotSummary.shared_shader_peers[0].param_deltas, [
    { row: 0, col: 0, slot: 'params[0].x', current: 8, peer: 0, delta: 8 },
    { row: 2, col: 3, slot: 'params[2].w', current: -0.5, peer: 0, delta: -0.5 },
    { row: 3, col: 1, slot: 'params[3].y', current: 1.25, peer: 0, delta: 1.25 },
  ]);

  // Reverse summary on cold steel (record 0) sees opposite deltas against hot steel (record 1).
  const coldSummary = summarizeCustomSurfaceForInspector(decoded.frame, 0);
  assert.equal(coldSummary.non_zero_params.length, 0);
  assert.equal(coldSummary.shared_shader_peers.length, 1);
  assert.equal(coldSummary.shared_shader_peers[0].record_index, 1);
  assert.equal(coldSummary.shared_shader_peers[0].param_deltas[0].delta, -8);

  // Dangling shader key (record 3) is explicitly flagged `shader_missing: true` with `content_hash: null`.
  const danglingSummary = summarizeCustomSurfaceForInspector(decoded.frame, 3);
  assert.equal(danglingSummary.surface_shader, danglingKey);
  assert.equal(danglingSummary.content_hash, null);
  assert.equal(danglingSummary.shader_missing, true);

  // Params-only instance (record 4) has null shader/hash and no peers.
  const paramsOnlySummary = summarizeCustomSurfaceForInspector(decoded.frame, 4);
  assert.equal(paramsOnlySummary.surface_shader, null);
  assert.equal(paramsOnlySummary.content_hash, null);
  assert.equal(paramsOnlySummary.shader_missing, false);
  assert.deepEqual(paramsOnlySummary.shared_shader_peers, []);
  assert.deepEqual(paramsOnlySummary.non_zero_params, [
    { row: 3, col: 3, slot: 'params[3].w', value: 2.5 },
  ]);

  // Frame-wide custom surface count sorts unique shader keys numerically as u64.
  assert.deepEqual(countCustomSurfaceInstances(decoded.frame), {
    total: 4,
    unique_shaders: [danglingKey, highShaderKey],
    dangling: 1,
  });
});

test('raw offline Rust Frame JSON (numeric surface_shader + omitted zero surface_params + source) normalizes cleanly', () => {
  const rawFrame = {
    surface_shaders: {
      22: { source: 'fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }' },
    },
    instances: [
      {
        id: 1,
        label: 'cold_bar',
        material: { surface_shader: 22 }, // serde skip_serializing_if omitted all-zero surface_params
      },
      {
        id: 1,
        label: 'hot_bar',
        material: {
          surface_shader: 22,
          surface_params: [
            [8, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
          ],
        },
      },
      {
        id: 2,
        label: 'plain',
        material: { albedo: [1, 1, 1, 1] },
      },
    ],
  };

  assert.equal(normalizeCustomSurface(rawFrame.instances[2], rawFrame), null);

  const cold = summarizeCustomSurfaceForInspector(rawFrame, 0);
  const hot = summarizeCustomSurfaceForInspector(rawFrame, 1);
  assert.equal(cold.surface_shader, '22');
  assert.equal(cold.shader_missing, false);
  assert.ok(cold.source_bytes > 0);
  assert.equal(hot.shared_shader_peers.length, 1);
  assert.deepEqual(hot.shared_shader_peers[0].param_deltas, [
    { row: 0, col: 0, slot: 'params[0].x', current: 8, peer: 0, delta: 8 },
  ]);
  assert.deepEqual(diffSurfaceParams(hot.surface_params, cold.surface_params), [
    { row: 0, col: 0, slot: 'params[0].x', current: 8, peer: 0, delta: 8 },
  ]);
});

test('strict validation rejects malformed material_ext, non-4x4 params, and bad surface_shaders', () => {
  const bin = packTestStream([{ id: '1', labelIdx: 0 }], 1, 1, 0);
  const baseMeta = {
    instance_count: 1,
    stream_version: 1,
    stream_header_bytes: 32,
    instance_stride_bytes: 128,
    mesh_dict: [{ Cube: { half_extents: [0.5, 0.5, 0.5] } }],
    label_dict: ['cube'],
    texture_key_dict: [],
  };
  const validHash = '0123456789abcdef0123456789abcdef';
  const zero4x4 = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];

  // Non-object material_ext
  assert.throws(() => decodeInstancesBin({ ...baseMeta, material_ext: [] }, bin));
  assert.throws(() => decodeInstancesBin({ ...baseMeta, material_ext: null }, bin));

  // Non-canonical or OOB record keys
  for (const badKey of ['01', '-1', 'foo', '1', '99']) {
    assert.throws(
      () =>
        decodeInstancesBin(
          {
            ...baseMeta,
            material_ext: {
              [badKey]: {
                custom_surface: {
                  surface_shader: '22',
                  content_hash: validHash,
                  surface_params: zero4x4,
                },
              },
            },
          },
          bin,
        ),
      `expected bad key "${badKey}" to fail`,
    );
  }

  // Empty entry / unknown fields / missing fields
  assert.throws(() => validateMaterialExtEntry({}));
  assert.throws(() => validateMaterialExtEntry({ unknown_ext: {} }));
  assert.throws(() =>
    validateMaterialExtEntry({
      custom_surface: {
        surface_shader: '22',
        content_hash: null,
        surface_params: zero4x4,
        extra: true,
      },
    }),
  );
  assert.throws(() =>
    validateMaterialExtEntry({
      custom_surface: { surface_shader: '22', surface_params: zero4x4 },
    }),
  );

  // Bad shader key / hash / hash-without-shader / null-shader-with-zero-params
  for (const badKey of ['', '022', '-1', '18446744073709551616', 22]) {
    assert.throws(() =>
      validateMaterialExtEntry({
        custom_surface: {
          surface_shader: badKey,
          content_hash: null,
          surface_params: zero4x4,
        },
      }),
    );
  }
  for (const badHash of ['deadbeef', '0123456789ABCDEF0123456789ABCDEF', 'zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz']) {
    assert.throws(() =>
      validateMaterialExtEntry({
        custom_surface: {
          surface_shader: '22',
          content_hash: badHash,
          surface_params: zero4x4,
        },
      }),
    );
  }
  assert.throws(() =>
    validateMaterialExtEntry({
      custom_surface: {
        surface_shader: null,
        content_hash: validHash,
        surface_params: [
          [1, 0, 0, 0],
          [0, 0, 0, 0],
          [0, 0, 0, 0],
          [0, 0, 0, 0],
        ],
      },
    }),
  );
  assert.throws(() =>
    validateMaterialExtEntry({
      custom_surface: {
        surface_shader: null,
        content_hash: null,
        surface_params: zero4x4,
      },
    }),
  );

  // Wrong surface_params shape (2x4 instead of 4x4) and non-finite / f32-overflow lanes
  assert.throws(() =>
    validateMaterialExtEntry({
      custom_surface: {
        surface_shader: '22',
        content_hash: null,
        surface_params: [
          [1, 0, 0, 0],
          [0, 0, 0, 0],
        ],
      },
    }),
  );
  for (const badNum of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 1e300]) {
    assert.throws(() =>
      validateMaterialExtEntry({
        custom_surface: {
          surface_shader: '22',
          content_hash: null,
          surface_params: [
            [badNum, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
          ],
        },
      }),
    );
  }

  // Bad frame.surface_shaders metadata (bad key, negative byte_size, unknown field)
  assert.throws(() =>
    decodeTypedFrameEnvelope(
      {
        format: 'scrim-frame-typed-v1',
        frame: { ...baseMeta, surface_shaders: { '01': { byte_size: 10, content_hash: validHash } } },
      },
      bin,
    ),
  );
  assert.throws(() =>
    decodeTypedFrameEnvelope(
      {
        format: 'scrim-frame-typed-v1',
        frame: { ...baseMeta, surface_shaders: { '22': { byte_size: -1, content_hash: validHash } } },
      },
      bin,
    ),
  );
  assert.throws(() =>
    decodeTypedFrameEnvelope(
      {
        format: 'scrim-frame-typed-v1',
        frame: {
          ...baseMeta,
          surface_shaders: { '22': { byte_size: 10, content_hash: validHash, extra: true } },
        },
      },
      bin,
    ),
  );

  // Content hash mismatch between material_ext and frame.surface_shaders must fail loudly
  const otherHash = 'fedcba9876543210fedcba9876543210';
  assert.throws(() =>
    decodeTypedFrameEnvelope(
      {
        format: 'scrim-frame-typed-v1',
        frame: {
          ...baseMeta,
          surface_shaders: { '22': { byte_size: 10, content_hash: otherHash } },
          material_ext: {
            0: {
              custom_surface: {
                surface_shader: '22',
                content_hash: validHash,
                surface_params: zero4x4,
              },
            },
          },
        },
      },
      bin,
    ),
  );
  assert.throws(() =>
    normalizeCustomSurface(
      {
        id: '1',
        material: {
          ext: {
            custom_surface: {
              surface_shader: '22',
              content_hash: validHash,
              surface_params: zero4x4,
            },
          },
        },
      },
      { surface_shaders: { '22': { byte_size: 10, content_hash: otherHash } } },
    ),
  );

  // Pass-2 P1-1 regression: content_hash: null when frame.surface_shaders[key] has a hash must fail loudly
  assert.throws(() =>
    decodeTypedFrameEnvelope(
      {
        format: 'scrim-frame-typed-v1',
        frame: {
          ...baseMeta,
          surface_shaders: { '22': { byte_size: 10, content_hash: validHash } },
          material_ext: {
            0: {
              custom_surface: {
                surface_shader: '22',
                content_hash: null,
                surface_params: zero4x4,
              },
            },
          },
        },
      },
      bin,
    ),
  );
  assert.throws(() =>
    normalizeCustomSurface(
      {
        id: '1',
        material: {
          ext: {
            custom_surface: {
              surface_shader: '22',
              content_hash: null,
              surface_params: zero4x4,
            },
          },
        },
      },
      { surface_shaders: { '22': { byte_size: 10, content_hash: validHash } } },
    ),
  );

  // Pass-2 P1-2 regression: non-null content_hash when shader key is absent from frame.surface_shaders
  // (either missing key or omitted surface_shaders) must fail loudly rather than hiding shader_missing
  for (const frameShadersField of [undefined, {}, { '22': { byte_size: 10, content_hash: validHash } }]) {
    const frameObj = { ...baseMeta };
    if (frameShadersField !== undefined) frameObj.surface_shaders = frameShadersField;
    assert.throws(() =>
      decodeTypedFrameEnvelope(
        {
          format: 'scrim-frame-typed-v1',
          frame: {
            ...frameObj,
            material_ext: {
              0: {
                custom_surface: {
                  surface_shader: '99',
                  content_hash: validHash,
                  surface_params: zero4x4,
                },
              },
            },
          },
        },
        bin,
      ),
    );
    assert.throws(() =>
      normalizeCustomSurface(
        {
          id: '1',
          material: {
            ext: {
              custom_surface: {
                surface_shader: '99',
                content_hash: validHash,
                surface_params: zero4x4,
              },
            },
          },
        },
        frameShadersField === undefined ? {} : { surface_shaders: frameShadersField },
      ),
    );
  }

  // Pass-3 P1-1 regression: source-only surface_shaders entry has no content_hash to verify against,
  // so non-null material.ext.custom_surface.content_hash must be rejected while null is accepted.
  const sourceOnlyFrame = {
    surface_shaders: {
      '22': {
        source: 'fn eval_surface(in: SurfaceInput) -> SurfaceOutput { return surface_output_from_input(in); }',
      },
    },
  };
  assert.throws(() =>
    normalizeCustomSurface(
      {
        id: '1',
        material: {
          ext: {
            custom_surface: {
              surface_shader: '22',
              content_hash: validHash,
              surface_params: zero4x4,
            },
          },
        },
      },
      sourceOnlyFrame,
    ),
  );
  const sourceExtNullHash = normalizeCustomSurface(
    {
      id: '1',
      material: {
        ext: {
          custom_surface: {
            surface_shader: '22',
            content_hash: null,
            surface_params: zero4x4,
          },
        },
      },
    },
    sourceOnlyFrame,
  );
  assert.equal(sourceExtNullHash.surface_shader, '22');
  assert.equal(sourceExtNullHash.content_hash, null);
  assert.equal(sourceExtNullHash.shader_missing, false);
  assert.ok(sourceExtNullHash.source_bytes > 0);

  // Standalone normalizeCustomSurface(inst, null) still accepts a valid ext entry without frame context.
  const standalone = normalizeCustomSurface(
    {
      id: '1',
      material: {
        ext: {
          custom_surface: {
            surface_shader: '22',
            content_hash: validHash,
            surface_params: zero4x4,
          },
        },
      },
    },
    null,
  );
  assert.equal(standalone.surface_shader, '22');
  assert.equal(standalone.content_hash, validHash);
  assert.equal(standalone.shader_missing, false);

  // P1-2 regression: normalizeCustomSurface must reject malformed material.ext loudly (never return null)
  for (const badExt of [null, [], {}, { custom_surface: 123 }, { custom_surface: null }, { unknown_ext: {} }]) {
    assert.throws(
      () => normalizeCustomSurface({ id: '1', material: { ext: badExt } }),
      `expected malformed material.ext (${JSON.stringify(badExt)}) to throw`,
    );
  }

  // P1-3 regression: conflicting material.ext and raw surface_shader / surface_params must fail loudly
  const goodExt = {
    custom_surface: {
      surface_shader: '22',
      content_hash: validHash,
      surface_params: zero4x4,
    },
  };
  assert.throws(() =>
    normalizeCustomSurface({
      id: '1',
      material: { ext: goodExt, surface_shader: 99 },
    }),
  );
  assert.throws(() =>
    normalizeCustomSurface({
      id: '1',
      material: { ext: goodExt, surface_params: zero4x4 },
    }),
  );
});

/**
 * Scrim Lightweight Three.js Frame Viewer (pure ES module, zero bundler).
 *
 * Consumes `scrim_render::Frame` envelopes either from:
 *   1. Raw `wasm32-unknown-unknown` `scrim_web_three_wasm.wasm` (zero host imports), or
 *   2. Offline `.frame.json` / `.frames.ndjson` files dropped/selected by the user.
 *
 * Parity notes vs. `crates/scrim-render/src/shader.wgsl`:
 *   - All Frame RGB values are linear RGB (`THREE.LinearSRGBColorSpace`).
 *   - Textures are `THREE.DataTexture` (`SRGBColorSpace`, `RepeatWrapping`, `LinearFilter`,
 *     `generateMipmaps = false`, `flipY = false` matching row 0 == V=0 in `scrim-render`).
 *   - `onBeforeCompile` applies exact `uv_scale`/`uv_offset` (under `#ifdef USE_MAP` so
 *     untextured geometries compile cleanly), world-XZ `checker_scale` (`0.76` / `1.12`),
 *     and pre-tonemap linear-HDR Euclidean `FogExp` (`1 - exp(max(-dist * d, -80))`).
 *   - Translucency and shadow-casting use the exact `renderer/texture.rs` predicate:
 *     `albedo[3] < 1.0 || Boolean(texMeta?.has_alpha)`.
 *   - Note: `shader.wgsl` uses Narkowicz ACES + softened `dist_sq + 0.25` point lights;
 *     Three.js uses ACESFilmicToneMapping; headless `scrim-render` remains the pixel authority.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  assertCustomSurfaceMatchesFrameShaders,
  countCustomSurfaceInstances,
  decodeTypedFrameEnvelope,
  summarizeCustomSurfaceForInspector,
  validateMaterialExtEntry,
  validateSurfaceParams4x4,
} from './instance_stream.js';

const WASM_URL = './scrim_web_three_wasm.wasm';
const MAX_POINT_LIGHTS = 32;
const INITIAL_POINT_LIGHT_POOL = 8;
const U64_MAX = 0xffff_ffff_ffff_ffffn;

const decoder = new TextDecoder('utf-8');
const encoder = new TextEncoder();

// ---------------------------------------------------------------------------
// Raw WASM Bridge (zero wasm-bindgen, zero host imports)
// ---------------------------------------------------------------------------

function parseU64Decimal(raw) {
  const s = String(raw ?? '').trim();
  if (!/^\d+$/.test(s)) {
    throw new Error(`Invalid u64 integer "${s}" (expected base-10 digits 0..=${U64_MAX})`);
  }
  const big = BigInt(s);
  if (big < 0n || big > U64_MAX) {
    throw new Error(`Value ${s} exceeds u64 range (0..=${U64_MAX})`);
  }
  return big;
}

function splitU64(val) {
  const big = typeof val === 'bigint' ? val : parseU64Decimal(val);
  if (big < 0n || big > U64_MAX) {
    throw new Error(`u64 out of range: ${big}`);
  }
  return [Number(big & 0xffffffffn) >>> 0, Number((big >> 32n) & 0xffffffffn) >>> 0];
}

class WasmBridge {
  constructor(instance) {
    this.exports = instance.exports;
    this.memory = instance.exports.memory;
    this.handle = 0;
  }

  static async load(url) {
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${url}`);
    }
    const bytes = await resp.arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    return new WasmBridge(instance);
  }

  writeIn(str) {
    const bytes = encoder.encode(str);
    const ptr = this.exports.wasm_in_prepare(bytes.length) >>> 0;
    if (bytes.length > 0 && ptr === 0) {
      throw new Error(this.readLastErr() || 'wasm_in_prepare failed');
    }
    if (bytes.length > 0) {
      new Uint8Array(this.memory.buffer, ptr, bytes.length).set(bytes);
    }
    return [ptr, bytes.length];
  }

  readLastErr() {
    const ptr = this.exports.wasm_last_err_ptr() >>> 0;
    const len = this.exports.wasm_last_err_len() >>> 0;
    if (!ptr || !len) return '';
    return decoder.decode(new Uint8Array(this.memory.buffer, ptr, len).slice());
  }

  readOut() {
    if (this.handle === 0) return '';
    const ptr = this.exports.wasm_out_ptr(this.handle) >>> 0;
    const len = this.exports.wasm_out_len(this.handle) >>> 0;
    if (!ptr || !len) return '';
    return decoder.decode(new Uint8Array(this.memory.buffer, ptr, len).slice());
  }

  readError(fallback) {
    return this.readOut() || this.readLastErr() || fallback;
  }

  // Atomic: create new handle BEFORE destroying the previous handle so failure
  // keeps the existing live session intact.
  create(seedBigInt, tickHz = 60) {
    const [lo, hi] = splitU64(seedBigInt);
    const h = this.exports.wasm_create(lo, hi, tickHz) >>> 0;
    if (h === 0) {
      throw new Error(this.readLastErr() || 'wasm_create failed');
    }
    const prev = this.handle;
    this.handle = h;
    if (prev !== 0) {
      this.exports.wasm_destroy(prev);
    }
  }

  createFromRecord(jsonText) {
    const [ptr, len] = this.writeIn(jsonText);
    const h = this.exports.wasm_create_from_record(ptr, len) >>> 0;
    if (h === 0) {
      throw new Error(this.readLastErr() || 'wasm_create_from_record failed');
    }
    const prev = this.handle;
    this.handle = h;
    if (prev !== 0) {
      this.exports.wasm_destroy(prev);
    }
  }

  destroy() {
    if (this.handle !== 0) {
      this.exports.wasm_destroy(this.handle);
      this.handle = 0;
    }
  }

  step(count = 1) {
    if (this.exports.wasm_step(this.handle, count) === 0) {
      throw new Error(this.readError('wasm_step failed'));
    }
  }

  seek(tick) {
    const [lo, hi] = splitU64(tick);
    if (this.exports.wasm_seek(this.handle, lo, hi) === 0) {
      throw new Error(this.readError('wasm_seek failed'));
    }
  }

  input(action, value) {
    const [ptr, len] = this.writeIn(action);
    if (this.exports.wasm_input(this.handle, ptr, len, value) === 0) {
      throw new Error(this.readError('wasm_input failed'));
    }
  }

  command(name, dataObj) {
    const dataText = JSON.stringify(dataObj ?? {});
    const nameBytes = encoder.encode(name);
    const dataBytes = encoder.encode(dataText);
    const total = nameBytes.length + dataBytes.length;
    const basePtr = this.exports.wasm_in_prepare(total) >>> 0;
    if (total > 0 && basePtr === 0) {
      throw new Error(this.readLastErr() || 'wasm_in_prepare failed');
    }
    if (total > 0) {
      const mem = new Uint8Array(this.memory.buffer, basePtr, total);
      mem.set(nameBytes, 0);
      mem.set(dataBytes, nameBytes.length);
    }
    const ok = this.exports.wasm_command(
      this.handle,
      basePtr,
      nameBytes.length,
      basePtr + nameBytes.length,
      dataBytes.length,
    );
    if (ok === 0) {
      throw new Error(this.readError('wasm_command failed'));
    }
  }

  frameEnvelope() {
    const len = this.exports.wasm_frame_json(this.handle) >>> 0;
    if (len === 0) {
      throw new Error(this.readError('wasm_frame_json failed'));
    }
    return JSON.parse(this.readOut());
  }

  supportsTypedStream() {
    return (
      typeof this.exports.wasm_frame_typed_json === 'function' &&
      typeof this.exports.wasm_instances_bin_ptr === 'function' &&
      typeof this.exports.wasm_instances_bin_len === 'function'
    );
  }

  /**
   * Opt-in typed instance path (`scrim-frame-typed-v1`): returns the compact metadata JSON
   * envelope (without per-instance JSON) alongside an immediately copied `Uint8Array` of the
   * `"SCRI"` v1 little-endian binary instance stream.
   *
   * The `.slice()` copy detaches from WASM linear memory before any subsequent WASM call
   * can grow memory and invalidate views over `this.memory.buffer`, and yields an 8-byte
   * aligned ArrayBuffer safe for `DataView` / `BigUint64Array` / `Float32Array` consumers.
   */
  frameTypedRaw() {
    const len = this.exports.wasm_frame_typed_json(this.handle) >>> 0;
    if (len === 0) {
      throw new Error(this.readError('wasm_frame_typed_json failed'));
    }
    const envelope = JSON.parse(this.readOut());
    const binPtr = this.exports.wasm_instances_bin_ptr(this.handle) >>> 0;
    const binLen = this.exports.wasm_instances_bin_len(this.handle) >>> 0;
    if (!binPtr || !binLen) {
      throw new Error('wasm_instances_bin buffer unavailable after wasm_frame_typed_json');
    }
    const binBytes = new Uint8Array(this.memory.buffer, binPtr, binLen).slice();
    return { envelope, binBytes };
  }

  frameEnvelopeTyped() {
    const { envelope, binBytes } = this.frameTypedRaw();
    return decodeTypedFrameEnvelope(envelope, binBytes);
  }

  entityJson(entityIndex) {
    const len = this.exports.wasm_entity_json(this.handle, entityIndex) >>> 0;
    if (len === 0) {
      throw new Error(this.readError('wasm_entity_json failed'));
    }
    return JSON.parse(this.readOut());
  }

  recordJson() {
    const len = this.exports.wasm_record_json(this.handle) >>> 0;
    if (len === 0) {
      throw new Error(this.readError('wasm_record_json failed'));
    }
    return this.readOut();
  }

  textureRgbaCopy(keyStr) {
    const [lo, hi] = splitU64(keyStr);
    const ptr = this.exports.wasm_texture_rgba_ptr(this.handle, lo, hi) >>> 0;
    const len = this.exports.wasm_texture_rgba_len(this.handle, lo, hi) >>> 0;
    if (!ptr || !len) return null;
    // Copy immediately: subsequent WASM calls may grow linear memory and detach views.
    return new Uint8Array(this.memory.buffer, ptr, len).slice();
  }

  customMeshData(name) {
    const [ptr, len] = this.writeIn(name);
    if (this.exports.wasm_custom_mesh_prepare(this.handle, ptr, len) === 0) {
      return null;
    }
    const vPtr = this.exports.wasm_custom_mesh_verts_ptr(this.handle) >>> 0;
    const vLen = this.exports.wasm_custom_mesh_verts_len(this.handle) >>> 0;
    const iPtr = this.exports.wasm_custom_mesh_idx_ptr(this.handle) >>> 0;
    const iLen = this.exports.wasm_custom_mesh_idx_len(this.handle) >>> 0;
    const vertBytes = new Uint8Array(this.memory.buffer, vPtr, vLen).slice();
    const idxBytes = new Uint8Array(this.memory.buffer, iPtr, iLen).slice();
    return {
      verts: new Float32Array(vertBytes.buffer),
      indices: new Uint32Array(idxBytes.buffer),
    };
  }
}

// ---------------------------------------------------------------------------
// Geometry Content Fingerprinting (prevents stale Custom:${name} cache reuse)
// ---------------------------------------------------------------------------

function fnv1a32Bytes(bytes, seed = 0x811c9dc5) {
  let h = seed >>> 0;
  for (let i = 0; i < bytes.length; i += 1) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

function hashCustomMeshBuffers(verts, indices) {
  let h = 0x811c9dc5;
  h = fnv1a32Bytes(new Uint8Array(verts.buffer, verts.byteOffset, verts.byteLength), h);
  h = fnv1a32Bytes(new Uint8Array(indices.buffer, indices.byteOffset, indices.byteLength), h);
  return `${verts.length}:${indices.length}:${h.toString(16).padStart(8, '0')}`;
}

function hashCustomMeshJson(meshJson) {
  const verts = meshJson.vertices || [];
  const indices = meshJson.indices || [];
  const f32 = new Float32Array(verts.length * 8);
  for (let i = 0; i < verts.length; i += 1) {
    const v = verts[i];
    const o = i * 8;
    f32[o] = v.position[0];
    f32[o + 1] = v.position[1];
    f32[o + 2] = v.position[2];
    f32[o + 3] = v.normal[0];
    f32[o + 4] = v.normal[1];
    f32[o + 5] = v.normal[2];
    f32[o + 6] = v.uv[0];
    f32[o + 7] = v.uv[1];
  }
  const u32 = Uint32Array.from(indices);
  return hashCustomMeshBuffers(f32, u32);
}

function flipUvY(geo) {
  const uv = geo.attributes.uv;
  if (!uv) return;
  for (let i = 0; i < uv.count; i += 1) {
    uv.setY(i, 1.0 - uv.getY(i));
  }
  uv.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// Three.js Frame Renderer
// ---------------------------------------------------------------------------

function linearColor(rgb) {
  return new THREE.Color().setRGB(rgb[0], rgb[1], rgb[2], THREE.LinearSRGBColorSpace);
}

function createSkyDome() {
  // Unit sphere scaled dynamically to `0.7 * camera.far` so arbitrary camera.far never clips it.
  const geo = new THREE.SphereGeometry(1, 24, 16);
  const uniforms = {
    uSkyTop: { value: new THREE.Vector3(0.08, 0.19, 0.42) },
    uSkyHorizon: { value: new THREE.Vector3(0.52, 0.67, 0.84) },
    uGroundColor: { value: new THREE.Vector3(0.16, 0.18, 0.21) },
    uToSun: { value: new THREE.Vector3(0.45, 0.82, 0.36).normalize() },
    uSunColor: { value: new THREE.Vector3(1.0, 0.96, 0.88) },
    uSunIntensity: { value: 2.6 },
  };
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms,
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 uSkyTop;
      uniform vec3 uSkyHorizon;
      uniform vec3 uGroundColor;
      uniform vec3 uToSun;
      uniform vec3 uSunColor;
      uniform float uSunIntensity;
      varying vec3 vDir;
      void main() {
        vec3 d = normalize(vDir);
        float y = d.y;
        vec3 col;
        if (y >= 0.0) {
          col = mix(uSkyHorizon, uSkyTop, pow(clamp(y, 0.0, 1.0), 0.6));
        } else {
          col = mix(uSkyHorizon, uGroundColor, sqrt(clamp(-y, 0.0, 1.0)));
        }
        float s = max(dot(d, normalize(uToSun)), 0.0);
        float s2 = s * s;
        float s4 = s2 * s2;
        float s8 = s4 * s4;
        float s16 = s8 * s8;
        float s32 = s16 * s16;
        float s64 = s32 * s32;
        float s128 = s64 * s64;
        float s256 = s128 * s128;
        float halo = s32 * 0.25 + s256 * 0.9;
        col += uSunColor * halo * min(max(uSunIntensity, 0.0), 3.0) * 0.35;
        gl_FragColor = vec4(col, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }
    `,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.scale.setScalar(120);
  mesh.frustumCulled = false;
  mesh.renderOrder = -1000;
  return { mesh, uniforms };
}

function buildScrimMaterial(uniformsRef) {
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    metalness: 0.0,
    roughness: 0.5,
  });
  mat.userData.scrimUniforms = uniformsRef;
  mat.customProgramCacheKey = () => 'scrim-pbr-v2';
  mat.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniformsRef);
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vScrimWorldPos;
        varying vec2 vScrimUv;`,
      )
      .replace(
        '#include <begin_vertex>',
        `#include <begin_vertex>
        #ifdef USE_MAP
          vScrimUv = uv;
        #else
          vScrimUv = vec2(0.0);
        #endif
        vScrimWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        uniform vec2 uScrimUvScale;
        uniform vec2 uScrimUvOffset;
        uniform float uScrimCheckerScale;
        uniform vec3 uScrimFogColor;
        uniform float uScrimFogDensity;
        varying vec3 vScrimWorldPos;
        varying vec2 vScrimUv;`,
      )
      .replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          vec2 scrimUv = vScrimUv * uScrimUvScale + uScrimUvOffset;
          vec4 sampledDiffuseColor = texture2D(map, scrimUv);
          diffuseColor *= sampledDiffuseColor;
        #endif
        if (uScrimCheckerScale > 0.0) {
          float cx = floor(vScrimWorldPos.x * uScrimCheckerScale);
          float cz = floor(vScrimWorldPos.z * uScrimCheckerScale);
          float parity = abs(cx + cz) - 2.0 * floor(abs(cx + cz) * 0.5);
          float factor = parity > 0.5 ? 1.12 : 0.76;
          diffuseColor.rgb = clamp(diffuseColor.rgb * factor, vec3(0.0), vec3(1.0));
        }`,
      )
      // Mix Scrim exponential distance fog in LINEAR HDR BEFORE tonemapping and sRGB encoding
      // (matching `crates/scrim-render/src/shader.wgsl:359-371`).
      .replace('#include <fog_fragment>', '')
      .replace(
        '#include <tonemapping_fragment>',
        `if (uScrimFogDensity > 0.0) {
          float scrimDist = length(cameraPosition - vScrimWorldPos);
          float fogFactor = clamp(1.0 - exp(max(-scrimDist * uScrimFogDensity, -80.0)), 0.0, 1.0);
          vec3 hdrClamped = clamp(gl_FragColor.rgb, vec3(0.0), vec3(65504.0));
          vec3 fogRgb = clamp(uScrimFogColor, vec3(0.0), vec3(65504.0));
          gl_FragColor.rgb = mix(hdrClamped, fogRgb, fogFactor);
        }
        #include <tonemapping_fragment>`,
      );
  };
  return mat;
}

class ThreeFrameView {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(46, 16 / 9, 0.1, 200);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.enabled = false;
    this.freeOrbit = false;

    this.sky = createSkyDome();
    this.scene.add(this.sky.mesh);

    this.hemiLight = new THREE.HemisphereLight(0x88aadd, 0x22262e, 0.34);
    this.scene.add(this.hemiLight);

    this.sunLight = new THREE.DirectionalLight(0xfff4e0, 2.6);
    this.sunLight.castShadow = true;
    this.sunLight.shadow.mapSize.set(1024, 1024);
    this.sunLight.shadow.bias = -0.0005;
    this.scene.add(this.sunLight);
    this.scene.add(this.sunLight.target);

    this.pointLights = [];
    for (let i = 0; i < INITIAL_POINT_LIGHT_POOL; i += 1) {
      const pl = new THREE.PointLight(0xffffff, 0, 10, 2);
      pl.visible = false;
      this.scene.add(pl);
      this.pointLights.push(pl);
    }

    this.root = new THREE.Group();
    this.scene.add(this.root);

    this.geoCache = new Map();
    this.texCache = new Map();
    this.instanceNodes = new Map(); // idStr -> { mesh, mat, uniforms, meta, geoKey }
    this.fogUniforms = {
      color: new THREE.Color(0.46, 0.59, 0.75),
      density: 0.0,
    };

    this.raycaster = new THREE.Raycaster();
    this.resize();
  }

  resize() {
    const parent = this.canvas.parentElement;
    if (!parent) return;
    const w = Math.max(1, parent.clientWidth);
    const h = Math.max(1, parent.clientHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  setFreeOrbit(enabled) {
    this.freeOrbit = enabled;
    this.controls.enabled = enabled;
  }

  clearSceneCaches() {
    for (const entry of this.instanceNodes.values()) {
      this.root.remove(entry.mesh);
      entry.mat.dispose();
    }
    this.instanceNodes.clear();
    for (const geo of this.geoCache.values()) {
      geo.dispose();
    }
    this.geoCache.clear();
    for (const cached of this.texCache.values()) {
      cached.tex.dispose();
    }
    this.texCache.clear();
  }

  getGeometry(prim, frame, bridge) {
    if (prim.Custom !== undefined) {
      const name = String(prim.Custom);
      let raw = null;
      let jsonMesh = null;
      let sig = 'fallback';
      if (bridge) {
        raw = bridge.customMeshData(name);
        if (raw) {
          sig = hashCustomMeshBuffers(raw.verts, raw.indices);
        }
      } else {
        const candidate =
          (frame.custom_meshes && frame.custom_meshes[name]) ||
          (frame.prepared_meshes && frame.prepared_meshes[name]);
        if (candidate) {
          jsonMesh = candidate;
          sig = hashCustomMeshJson(jsonMesh);
        }
      }
      const key = `Custom:${name}:${sig}`;
      if (this.geoCache.has(key)) return { key, geo: this.geoCache.get(key) };

      let geo = null;
      if (raw) {
        geo = buildCustomGeoFromBuffers(raw.verts, raw.indices);
      } else if (jsonMesh) {
        geo = buildCustomGeoFromJson(jsonMesh);
      }
      if (!geo) geo = new THREE.BoxGeometry(1, 1, 1);
      this.geoCache.set(key, geo);
      return { key, geo };
    }

    const key = JSON.stringify(prim);
    if (this.geoCache.has(key)) return { key, geo: this.geoCache.get(key) };

    let geo;
    if (prim.Cube) {
      const [hx, hy, hz] = prim.Cube.half_extents;
      geo = new THREE.BoxGeometry(hx * 2, hy * 2, hz * 2);
    } else if (prim.Sphere) {
      const { radius, segments, rings } = prim.Sphere;
      geo = new THREE.SphereGeometry(radius, segments, rings);
      flipUvY(geo);
    } else if (prim.Cylinder) {
      const { radius, half_height, segments } = prim.Cylinder;
      geo = new THREE.CylinderGeometry(radius, radius, half_height * 2, segments);
      flipUvY(geo);
    } else if (prim.Capsule) {
      const { radius, half_height, segments, rings } = prim.Capsule;
      geo = new THREE.CapsuleGeometry(radius, half_height * 2, rings, segments);
      flipUvY(geo);
    } else if (prim.Plane) {
      const [hx, hz] = prim.Plane.half_extents;
      const sub = prim.Plane.subdivisions;
      geo = new THREE.PlaneGeometry(hx * 2, hz * 2, sub, sub);
      geo.rotateX(-Math.PI / 2);
      flipUvY(geo);
    } else {
      geo = new THREE.BoxGeometry(1, 1, 1);
    }
    this.geoCache.set(key, geo);
    return { key, geo };
  }

  syncTextures(frame, bridge) {
    const texMap = frame.textures || {};
    const liveKeys = new Set(Object.keys(texMap));

    for (const [k, cached] of this.texCache.entries()) {
      if (!liveKeys.has(k)) {
        cached.tex.dispose();
        this.texCache.delete(k);
      }
    }

    for (const [keyStr, meta] of Object.entries(texMap)) {
      const sig = `${meta.width}x${meta.height}:${meta.content_hash || ''}`;
      const existing = this.texCache.get(keyStr);
      if (existing && existing.sig === sig) continue;
      if (existing) {
        existing.tex.dispose();
        this.texCache.delete(keyStr);
      }

      let bytes = null;
      if (bridge) {
        bytes = bridge.textureRgbaCopy(keyStr);
      } else if (Array.isArray(meta.rgba)) {
        bytes = new Uint8Array(meta.rgba);
      } else if (typeof meta.rgba_b64 === 'string') {
        const bin = atob(meta.rgba_b64);
        bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i += 1) bytes[i] = bin.charCodeAt(i);
      }
      if (!bytes || bytes.length !== meta.width * meta.height * 4) continue;

      const tex = new THREE.DataTexture(
        bytes,
        meta.width,
        meta.height,
        THREE.RGBAFormat,
        THREE.UnsignedByteType,
      );
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      tex.magFilter = THREE.LinearFilter;
      tex.minFilter = THREE.LinearFilter;
      tex.generateMipmaps = false;
      tex.flipY = false;
      tex.needsUpdate = true;

      let hasAlpha = Boolean(meta.has_alpha);
      if (meta.has_alpha === undefined) {
        for (let i = 3; i < bytes.length; i += 4) {
          if (bytes[i] < 255) {
            hasAlpha = true;
            break;
          }
        }
      }
      this.texCache.set(keyStr, { sig, tex, hasAlpha });
    }
  }

  applyFrame(frame, bridge, snapCamera = false) {
    this.syncTextures(frame, bridge);

    // Camera
    const cam = frame.camera;
    if (!this.freeOrbit || snapCamera) {
      this.camera.fov = cam.fov_y_deg;
      this.camera.near = cam.near;
      this.camera.far = cam.far;
      this.camera.up.set(cam.up[0], cam.up[1], cam.up[2]);
      this.camera.position.set(cam.eye[0], cam.eye[1], cam.eye[2]);
      this.camera.lookAt(cam.target[0], cam.target[1], cam.target[2]);
      this.controls.target.set(cam.target[0], cam.target[1], cam.target[2]);
      this.camera.updateProjectionMatrix();
    }

    // Environment & sky dome
    const env = frame.environment;
    this.sky.uniforms.uSkyTop.value.set(env.sky_top[0], env.sky_top[1], env.sky_top[2]);
    this.sky.uniforms.uSkyHorizon.value.set(env.sky_horizon[0], env.sky_horizon[1], env.sky_horizon[2]);
    this.sky.uniforms.uGroundColor.value.set(env.ground_color[0], env.ground_color[1], env.ground_color[2]);
    const skyRadius = Math.max(10, Math.min(this.camera.far * 0.7, 500));
    this.sky.mesh.scale.setScalar(skyRadius);
    this.sky.mesh.position.copy(this.camera.position);

    const skyAvg = [
      env.sky_horizon[0] + (env.sky_top[0] - env.sky_horizon[0]) * 0.45,
      env.sky_horizon[1] + (env.sky_top[1] - env.sky_horizon[1]) * 0.45,
      env.sky_horizon[2] + (env.sky_top[2] - env.sky_horizon[2]) * 0.45,
    ];
    this.hemiLight.color.copy(linearColor(skyAvg));
    this.hemiLight.groundColor.copy(linearColor(env.ground_color));
    this.hemiLight.intensity = env.ambient_intensity;

    this.fogUniforms.color.copy(linearColor(env.fog_color));
    this.fogUniforms.density = env.fog_density;

    // Point lights (lazily grow pool up to MAX_POINT_LIGHTS so <=8 light scenes stay lightweight)
    const pls = frame.point_lights || [];
    const targetPool = Math.min(pls.length, MAX_POINT_LIGHTS);
    while (this.pointLights.length < targetPool) {
      const pl = new THREE.PointLight(0xffffff, 0, 10, 2);
      pl.visible = false;
      this.scene.add(pl);
      this.pointLights.push(pl);
    }
    for (let i = 0; i < this.pointLights.length; i += 1) {
      const pl = this.pointLights[i];
      if (i < targetPool) {
        const src = pls[i];
        pl.visible = true;
        pl.position.set(src.position[0], src.position[1], src.position[2]);
        pl.color.copy(linearColor(src.color));
        pl.intensity = src.intensity;
        pl.distance = src.range;
      } else {
        pl.visible = false;
      }
    }

    // Instances
    const instances = frame.instances || [];
    const liveIds = new Set();
    const idCounts = new Map();
    const usedGeoKeys = new Set();
    const translucentList = [];
    const camPos = this.camera.position;
    const shadowBox = new THREE.Box3();
    const tmpPos = new THREE.Vector3();
    const tmpQuat = new THREE.Quaternion();
    let hasShadowCaster = false;

    for (let idx = 0; idx < instances.length; idx += 1) {
      const inst = instances[idx];
      const baseId = String(inst.id);
      const occ = idCounts.get(baseId) || 0;
      idCounts.set(baseId, occ + 1);
      const idStr = occ === 0 ? baseId : `${baseId}#${occ}`;
      liveIds.add(idStr);

      let entry = this.instanceNodes.get(idStr);
      const { key: geoKey, geo } = this.getGeometry(inst.mesh, frame, bridge);
      usedGeoKeys.add(geoKey);

      if (!entry) {
        const uniforms = {
          uScrimUvScale: { value: new THREE.Vector2(1, 1) },
          uScrimUvOffset: { value: new THREE.Vector2(0, 0) },
          uScrimCheckerScale: { value: 0.0 },
          uScrimFogColor: { value: new THREE.Color(0, 0, 0) },
          uScrimFogDensity: { value: 0.0 },
        };
        const mat = buildScrimMaterial(uniforms);
        const mesh = new THREE.Mesh(geo, mat);
        mesh.receiveShadow = true;
        this.root.add(mesh);
        entry = { mesh, mat, uniforms, meta: inst, geoKey };
        this.instanceNodes.set(idStr, entry);
      } else if (entry.mesh.geometry !== geo) {
        entry.mesh.geometry = geo;
        entry.geoKey = geoKey;
      }

      entry.meta = inst;
      entry.mesh.userData.scrimInstance = inst;
      entry.mesh.userData.scrimRecordIndex = idx;
      entry.mesh.userData.scrimNodeKey = idStr;
      entry.mesh.position.set(inst.position[0], inst.position[1], inst.position[2]);
      tmpQuat.set(inst.rotation[0], inst.rotation[1], inst.rotation[2], inst.rotation[3]);
      if (tmpQuat.lengthSq() > 1e-12) {
        tmpQuat.normalize();
      } else {
        tmpQuat.identity();
      }
      entry.mesh.quaternion.copy(tmpQuat);
      entry.mesh.scale.set(inst.scale[0], inst.scale[1], inst.scale[2]);

      const m = inst.material;
      const texKey = m.base_color_texture !== null && m.base_color_texture !== undefined
        ? String(m.base_color_texture)
        : null;
      const texRec = texKey ? this.texCache.get(texKey) : null;
      const nextMap = texRec ? texRec.tex : null;
      if (entry.mat.map !== nextMap) {
        entry.mat.map = nextMap;
        entry.mat.needsUpdate = true;
      }

      entry.mat.color.copy(linearColor(m.albedo));
      entry.mat.metalness = m.metallic;
      entry.mat.roughness = m.roughness;
      entry.mat.emissive.copy(linearColor(m.emissive));
      entry.mat.emissiveIntensity = 1.0;

      const uvScale = m.uv_scale || [1, 1];
      const uvOffset = m.uv_offset || [0, 0];
      entry.uniforms.uScrimUvScale.value.set(uvScale[0], uvScale[1]);
      entry.uniforms.uScrimUvOffset.value.set(uvOffset[0], uvOffset[1]);
      entry.uniforms.uScrimCheckerScale.value = m.checker_scale || 0.0;
      entry.uniforms.uScrimFogColor.value.copy(this.fogUniforms.color);
      entry.uniforms.uScrimFogDensity.value = this.fogUniforms.density;

      const isTranslucent = m.albedo[3] < 1.0 || Boolean(texRec && texRec.hasAlpha);
      entry.mat.transparent = isTranslucent;
      entry.mat.opacity = m.albedo[3];
      entry.mat.depthWrite = !isTranslucent;
      const casts = Boolean(inst.cast_shadow) && !isTranslucent;
      entry.mesh.castShadow = casts;

      if (casts) {
        tmpPos.set(inst.position[0], inst.position[1], inst.position[2]);
        const maxScale = Math.max(
          Math.abs(inst.scale[0]),
          Math.abs(inst.scale[1]),
          Math.abs(inst.scale[2]),
          1.0,
        );
        const pad = 2.0 * maxScale;
        shadowBox.expandByPoint(new THREE.Vector3(tmpPos.x - pad, tmpPos.y - pad, tmpPos.z - pad));
        shadowBox.expandByPoint(new THREE.Vector3(tmpPos.x + pad, tmpPos.y + pad, tmpPos.z + pad));
        hasShadowCaster = true;
      }

      if (isTranslucent) {
        const dx = inst.position[0] - camPos.x;
        const dy = inst.position[1] - camPos.y;
        const dz = inst.position[2] - camPos.z;
        translucentList.push({ entry, distSq: dx * dx + dy * dy + dz * dz, idx });
      } else {
        entry.mesh.renderOrder = 0;
      }
    }

    translucentList.sort((a, b) => (b.distSq - a.distSq) || (a.idx - b.idx));
    for (let rank = 0; rank < translucentList.length; rank += 1) {
      translucentList[rank].entry.mesh.renderOrder = 1000 + rank;
    }

    for (const [idStr, entry] of this.instanceNodes.entries()) {
      if (!liveIds.has(idStr)) {
        this.root.remove(entry.mesh);
        entry.mat.dispose();
        this.instanceNodes.delete(idStr);
      }
    }

    // Dispose unused geometries to prevent leaks across offline multi-frame dumps.
    for (const [geoKey, geo] of this.geoCache.entries()) {
      if (!usedGeoKeys.has(geoKey)) {
        geo.dispose();
        this.geoCache.delete(geoKey);
      }
    }

    // Sun directional light & shadow frustum fitted around live shadow casters.
    const sun = frame.sun;
    const toSun = new THREE.Vector3(-sun.direction[0], -sun.direction[1], -sun.direction[2]);
    if (toSun.lengthSq() > 1e-12) {
      toSun.normalize();
    } else {
      toSun.set(0, 1, 0);
    }
    this.sky.uniforms.uToSun.value.copy(toSun);
    this.sky.uniforms.uSunColor.value.set(sun.color[0], sun.color[1], sun.color[2]);
    this.sky.uniforms.uSunIntensity.value = sun.intensity;
    this.sunLight.color.copy(linearColor(sun.color));
    this.sunLight.intensity = sun.intensity;
    this.sunLight.castShadow = Boolean(sun.casts_shadow);

    const shadowCenter = new THREE.Vector3(0, 0, 0);
    let shadowRadius = 20.0;
    if (hasShadowCaster && !shadowBox.isEmpty()) {
      const sphere = new THREE.Sphere();
      shadowBox.getBoundingSphere(sphere);
      shadowCenter.copy(sphere.center);
      shadowRadius = Math.max(8.0, Math.min(sphere.radius + 2.0, 200.0));
    }
    this.sunLight.position.copy(shadowCenter).addScaledVector(toSun, shadowRadius * 2.0);
    this.sunLight.target.position.copy(shadowCenter);
    this.sunLight.shadow.camera.left = -shadowRadius;
    this.sunLight.shadow.camera.right = shadowRadius;
    this.sunLight.shadow.camera.top = shadowRadius;
    this.sunLight.shadow.camera.bottom = -shadowRadius;
    this.sunLight.shadow.camera.near = 0.5;
    this.sunLight.shadow.camera.far = shadowRadius * 5.0;
    this.sunLight.shadow.camera.updateProjectionMatrix();
  }

  pick(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const hits = this.raycaster.intersectObjects(this.root.children, false);
    if (hits.length === 0) return null;
    const ud = hits[0].object.userData;
    if (!ud || !ud.scrimInstance) return null;
    return {
      instance: ud.scrimInstance,
      recordIndex: ud.scrimRecordIndex,
      nodeKey: ud.scrimNodeKey,
    };
  }

  render() {
    if (this.freeOrbit) {
      this.controls.update();
      this.sky.mesh.position.copy(this.camera.position);
    }
    this.renderer.render(this.scene, this.camera);
  }
}

function buildCustomGeoFromBuffers(verts, indices) {
  const count = Math.floor(verts.length / 8);
  const pos = new Float32Array(count * 3);
  const norm = new Float32Array(count * 3);
  const uv = new Float32Array(count * 2);
  for (let i = 0; i < count; i += 1) {
    const o = i * 8;
    pos[i * 3] = verts[o];
    pos[i * 3 + 1] = verts[o + 1];
    pos[i * 3 + 2] = verts[o + 2];
    norm[i * 3] = verts[o + 3];
    norm[i * 3 + 1] = verts[o + 4];
    norm[i * 3 + 2] = verts[o + 5];
    uv[i * 2] = verts[o + 6];
    uv[i * 2 + 1] = verts[o + 7];
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  return geo;
}

function buildCustomGeoFromJson(meshJson) {
  const verts = meshJson.vertices || [];
  const pos = new Float32Array(verts.length * 3);
  const norm = new Float32Array(verts.length * 3);
  const uv = new Float32Array(verts.length * 2);
  for (let i = 0; i < verts.length; i += 1) {
    const v = verts[i];
    pos.set(v.position, i * 3);
    norm.set(v.normal, i * 3);
    uv.set(v.uv, i * 2);
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(norm, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(meshJson.indices || []);
  return geo;
}

// ---------------------------------------------------------------------------
// Strict Offline Frame Envelope Validation
// ---------------------------------------------------------------------------

function isFiniteNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function isFiniteVec(arr, len) {
  if (!Array.isArray(arr) || arr.length !== len) return false;
  for (let i = 0; i < len; i += 1) {
    if (!isFiniteNum(arr[i])) return false;
  }
  return true;
}

function validateOfflineFrameEntry(entry, frameIdx) {
  const ctx = `frame[${frameIdx}]`;
  if (!entry || typeof entry !== 'object') {
    throw new Error(`${ctx}: expected JSON object`);
  }
  const frame = entry.frame && typeof entry.frame === 'object' ? entry.frame : entry;
  const cam = frame.camera;
  if (
    !cam ||
    typeof cam !== 'object' ||
    !isFiniteVec(cam.eye, 3) ||
    !isFiniteVec(cam.target, 3) ||
    !isFiniteVec(cam.up, 3) ||
    !isFiniteNum(cam.fov_y_deg) ||
    !isFiniteNum(cam.near) ||
    !isFiniteNum(cam.far)
  ) {
    throw new Error(`${ctx}: missing valid camera (scrim inspect AABB summaries are not full Frame dumps)`);
  }
  const env = frame.environment;
  if (
    !env ||
    typeof env !== 'object' ||
    !isFiniteVec(env.sky_top, 3) ||
    !isFiniteVec(env.sky_horizon, 3) ||
    !isFiniteVec(env.ground_color, 3) ||
    !isFiniteVec(env.fog_color, 3) ||
    !isFiniteNum(env.ambient_intensity) ||
    !isFiniteNum(env.fog_density)
  ) {
    throw new Error(`${ctx}: missing valid environment`);
  }
  const sun = frame.sun;
  if (
    !sun ||
    typeof sun !== 'object' ||
    !isFiniteVec(sun.direction, 3) ||
    !isFiniteVec(sun.color, 3) ||
    !isFiniteNum(sun.intensity)
  ) {
    throw new Error(`${ctx}: missing valid sun directional light`);
  }
  if (frame.point_lights !== undefined) {
    if (!Array.isArray(frame.point_lights)) {
      throw new Error(`${ctx}: point_lights must be an array when present`);
    }
    for (let i = 0; i < frame.point_lights.length; i += 1) {
      const pl = frame.point_lights[i];
      if (
        !pl ||
        typeof pl !== 'object' ||
        !isFiniteVec(pl.position, 3) ||
        !isFiniteVec(pl.color, 3) ||
        !isFiniteNum(pl.intensity) ||
        !isFiniteNum(pl.range)
      ) {
        throw new Error(`${ctx}.point_lights[${i}]: missing required position/color/intensity/range`);
      }
    }
  }
  if (frame.surface_shaders !== undefined) {
    if (!frame.surface_shaders || typeof frame.surface_shaders !== 'object' || Array.isArray(frame.surface_shaders)) {
      throw new Error(`${ctx}: surface_shaders must be an object when present`);
    }
    for (const [key, entryVal] of Object.entries(frame.surface_shaders)) {
      if (!/^(0|[1-9]\d*)$/.test(key) || BigInt(key) > U64_MAX) {
        throw new Error(`${ctx}.surface_shaders["${key}"]: key must be a canonical base-10 u64 string`);
      }
      if (!entryVal || typeof entryVal !== 'object' || Array.isArray(entryVal)) {
        throw new Error(`${ctx}.surface_shaders["${key}"]: expected object`);
      }
      const entryKeys = Object.keys(entryVal);
      const isSourceOnly =
        entryKeys.length === 1 && entryKeys[0] === 'source' && typeof entryVal.source === 'string';
      const isMetaOnly =
        entryKeys.length === 2 &&
        Object.prototype.hasOwnProperty.call(entryVal, 'byte_size') &&
        Object.prototype.hasOwnProperty.call(entryVal, 'content_hash') &&
        typeof entryVal.byte_size === 'number' &&
        Number.isSafeInteger(entryVal.byte_size) &&
        entryVal.byte_size >= 0 &&
        typeof entryVal.content_hash === 'string' &&
        /^[0-9a-f]{32}$/.test(entryVal.content_hash);
      if (!isSourceOnly && !isMetaOnly) {
        throw new Error(
          `${ctx}.surface_shaders["${key}"]: expected exact { source } or { byte_size, content_hash }`,
        );
      }
    }
  }
  if (!Array.isArray(frame.instances)) {
    throw new Error(`${ctx}: missing instances array`);
  }
  for (let i = 0; i < frame.instances.length; i += 1) {
    const inst = frame.instances[i];
    if (
      !inst ||
      typeof inst !== 'object' ||
      inst.id === undefined ||
      inst.id === null ||
      !inst.mesh ||
      typeof inst.mesh !== 'object' ||
      !isFiniteVec(inst.position, 3) ||
      !isFiniteVec(inst.rotation, 4) ||
      !isFiniteVec(inst.scale, 3) ||
      !inst.material ||
      typeof inst.material !== 'object' ||
      !isFiniteVec(inst.material.albedo, 4) ||
      !isFiniteVec(inst.material.emissive, 3) ||
      !isFiniteNum(inst.material.metallic) ||
      !isFiniteNum(inst.material.roughness)
    ) {
      throw new Error(`${ctx}.instances[${i}]: missing required mesh/transform/material fields`);
    }
    const hasExt = inst.material.ext !== undefined;
    const hasRawSurface =
      inst.material.surface_shader !== undefined || inst.material.surface_params !== undefined;
    if (hasExt && hasRawSurface) {
      throw new Error(
        `${ctx}.instances[${i}].material: cannot specify both material.ext and raw surface_shader/surface_params`,
      );
    }
    if (hasExt) {
      const validatedExt = validateMaterialExtEntry(
        inst.material.ext,
        `${ctx}.instances[${i}].material.ext`,
      );
      assertCustomSurfaceMatchesFrameShaders(
        validatedExt.custom_surface,
        frame.surface_shaders,
        `${ctx}.instances[${i}].material.ext`,
      );
    }
    if (inst.material.surface_shader !== undefined && inst.material.surface_shader !== null) {
      const ss = inst.material.surface_shader;
      const validStr = typeof ss === 'string' && /^(0|[1-9]\d*)$/.test(ss) && BigInt(ss) <= U64_MAX;
      const validNum = typeof ss === 'number' && Number.isSafeInteger(ss) && ss >= 0;
      if (!validStr && !validNum) {
        throw new Error(
          `${ctx}.instances[${i}].material.surface_shader: expected canonical u64 string or non-negative safe integer`,
        );
      }
    }
    if (inst.material.surface_params !== undefined && inst.material.surface_params !== null) {
      validateSurfaceParams4x4(
        inst.material.surface_params,
        `${ctx}.instances[${i}].material.surface_params`,
      );
    }
  }
}

function parseOfflineFramesText(text) {
  const trimmed = text.trim();
  if (!trimmed) {
    throw new Error('File is empty');
  }
  let frames = null;
  try {
    const parsed = JSON.parse(trimmed);
    frames = Array.isArray(parsed) ? parsed : [parsed];
  } catch {
    frames = [];
    const lines = trimmed.split(/\r?\n/);
    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line) continue;
      try {
        frames.push(JSON.parse(line));
      } catch (err) {
        throw new Error(`NDJSON line ${i + 1}: ${err.message || err}`);
      }
    }
  }
  if (!frames || frames.length === 0) {
    throw new Error('No Frame objects found');
  }
  for (let i = 0; i < frames.length; i += 1) {
    validateOfflineFrameEntry(frames[i], i);
  }
  return frames;
}

// ---------------------------------------------------------------------------
// App Controller (WASM Live Mode + Offline Frame JSON/NDJSON Mode)
// ---------------------------------------------------------------------------

const dom = {
  canvas: document.getElementById('viewport'),
  banner: document.getElementById('banner'),
  modeVal: document.getElementById('mode-val'),
  tickVal: document.getElementById('tick-val'),
  timeVal: document.getElementById('time-val'),
  simHash: document.getElementById('sim-hash'),
  simHashPill: document.getElementById('sim-hash-pill'),
  irHash: document.getElementById('ir-hash'),
  expectHash: document.getElementById('expect-hash'),
  seedInput: document.getElementById('seed-input'),
  entriesVal: document.getElementById('entries-val'),
  scrubber: document.getElementById('scrubber'),
  surfaceNotice: document.getElementById('surface-notice'),
  inspector: document.getElementById('inspector'),
  replayCmd: document.getElementById('replay-cmd'),
  btnPlay: document.getElementById('btn-play'),
  btnStep1: document.getElementById('btn-step1'),
  btnStep10: document.getElementById('btn-step10'),
  btnResetSim: document.getElementById('btn-reset-sim'),
  camFollow: document.getElementById('cam-follow'),
  camOrbit: document.getElementById('cam-orbit'),
  camReset: document.getElementById('cam-reset'),
  actFwd: document.getElementById('act-fwd'),
  actLeft: document.getElementById('act-left'),
  actRight: document.getElementById('act-right'),
  actBoost: document.getElementById('act-boost'),
  cmdPulse: document.getElementById('cmd-pulse'),
  btnExportRec: document.getElementById('btn-export-rec'),
  btnImportRec: document.getElementById('btn-import-rec'),
  btnLoadFrame: document.getElementById('btn-load-frame'),
  fileRecord: document.getElementById('file-record'),
  fileFrame: document.getElementById('file-frame'),
  copySimHash: document.getElementById('copy-sim-hash'),
  copyIrHash: document.getElementById('copy-ir-hash'),
};

const view = new ThreeFrameView(dom.canvas);
window.addEventListener('resize', () => view.resize());

const state = {
  bridge: null,
  offlineFrames: null,
  offlineIdx: 0,
  playing: true,
  useTypedStream: new URLSearchParams(window.location.search).get('stream') === 'typed',
  lastEnvelope: null,
  selectedPick: null,
  lastTickMs: 0,
  accumMs: 0,
  heldKeys: new Set(),
};

function wasmModeLabel(kind) {
  const typed = state.useTypedStream && state.bridge && state.bridge.supportsTypedStream();
  return typed ? `wasm32 ${kind} (typed)` : `wasm32 ${kind}`;
}

const activeHoldReleases = [];

function showBanner(msg) {
  if (!msg) {
    dom.banner.classList.add('hidden');
  } else {
    dom.banner.textContent = msg;
    dom.banner.classList.remove('hidden');
  }
}

function updateHashMatch() {
  const expected = dom.expectHash.value.trim().toLowerCase();
  const actual = (dom.simHash.textContent || '').trim().toLowerCase();
  dom.simHashPill.classList.remove('match-ok', 'match-err');
  if (!expected || actual === '—') return;
  dom.simHashPill.classList.add(expected === actual ? 'match-ok' : 'match-err');
}

function updateHud(env) {
  state.lastEnvelope = env;
  const tick = env.tick ?? env.frame?.tick ?? 0;
  const elapsed = env.elapsed_s ?? env.frame?.elapsed_s ?? 0;
  dom.tickVal.textContent = String(tick);
  dom.timeVal.textContent = `${Number(elapsed).toFixed(3)}s`;
  dom.simHash.textContent = env.sim_hash || '—';
  dom.irHash.textContent = env.ir_hash || '—';
  dom.entriesVal.textContent = String(env.entries_count ?? 0);
  if (state.offlineFrames) {
    dom.scrubber.max = String(Math.max(0, state.offlineFrames.length - 1));
    dom.scrubber.value = String(state.offlineIdx);
  } else {
    if (tick > Number(dom.scrubber.max)) {
      dom.scrubber.max = String(tick + 120);
    }
    dom.scrubber.value = String(tick);
  }
  updateHashMatch();
  refreshInspector();
}

function currentFrameObject() {
  const env = state.lastEnvelope;
  if (!env) return null;
  return env.frame && typeof env.frame === 'object' ? env.frame : env;
}

function resolveSelectedInFrame(frame, pick) {
  if (!frame || !Array.isArray(frame.instances) || !pick) return null;
  const instances = frame.instances;
  const idCounts = new Map();
  for (let idx = 0; idx < instances.length; idx += 1) {
    const inst = instances[idx];
    const baseId = String(inst.id);
    const occ = idCounts.get(baseId) || 0;
    idCounts.set(baseId, occ + 1);
    const nodeKey = occ === 0 ? baseId : `${baseId}#${occ}`;
    if (nodeKey === pick.nodeKey) {
      return { instance: inst, recordIndex: idx, nodeKey };
    }
  }
  if (
    Number.isInteger(pick.recordIndex) &&
    pick.recordIndex >= 0 &&
    pick.recordIndex < instances.length &&
    String(instances[pick.recordIndex].id) === String(pick.id)
  ) {
    return {
      instance: instances[pick.recordIndex],
      recordIndex: pick.recordIndex,
      nodeKey: pick.nodeKey,
    };
  }
  return null;
}

function formatCustomSurfaceNotice(summary) {
  const lines = [];
  if (summary.shader_missing) {
    lines.push('NATIVE-ONLY WGSL SURFACE — MISSING SHADER KEY (WebGL shows base PBR fallback)');
  } else {
    lines.push('NATIVE-ONLY WGSL SURFACE (WebGL shows base PBR fallback)');
  }
  const keyText = summary.surface_shader !== null ? `key=${summary.surface_shader}` : 'key=none (params only)';
  const hashText =
    summary.content_hash !== null
      ? `hash=${summary.content_hash.slice(0, 12)}…`
      : summary.source_bytes !== undefined
        ? `source=${summary.source_bytes}B`
        : 'hash=null';
  lines.push(`shader: ${keyText}  ${hashText}`);
  if (summary.non_zero_params.length === 0) {
    lines.push('params: all 16 lanes = 0');
  } else {
    const shown = summary.non_zero_params
      .slice(0, 6)
      .map((p) => `${p.slot}=${p.value}`)
      .join(', ');
    const more = summary.non_zero_params.length > 6 ? ` (+${summary.non_zero_params.length - 6})` : '';
    lines.push(`params: ${shown}${more}`);
  }
  for (const peer of summary.shared_shader_peers.slice(0, 3)) {
    const tag = peer.label ? `#${peer.record_index} (${peer.label})` : `#${peer.record_index}`;
    if (peer.identical_params) {
      lines.push(`vs ${tag}: identical params`);
    } else {
      const diffs = peer.param_deltas
        .slice(0, 3)
        .map((d) => `${d.slot} ${d.delta >= 0 ? '+' : ''}${Number(d.delta.toPrecision(5))}`)
        .join(', ');
      const extra = peer.param_deltas.length > 3 ? ` (+${peer.param_deltas.length - 3})` : '';
      lines.push(`vs ${tag}: Δ ${diffs}${extra}`);
    }
  }
  if (summary.shared_shader_peers.length > 3) {
    lines.push(`…and ${summary.shared_shader_peers.length - 3} more peer(s) in JSON below`);
  }
  return lines.join('\n');
}

function updateSurfaceNotice(frame, selectedSummary) {
  const el = dom.surfaceNotice;
  if (!el) return;
  if (selectedSummary) {
    el.textContent = formatCustomSurfaceNotice(selectedSummary);
    el.classList.remove('hidden');
    el.classList.toggle('err', Boolean(selectedSummary.shader_missing));
    return;
  }
  if (frame) {
    const counts = countCustomSurfaceInstances(frame);
    if (counts.total > 0) {
      const shaderWord = counts.unique_shaders.length === 1 ? 'shader' : 'shaders';
      const danglingNote = counts.dangling > 0 ? `, ${counts.dangling} missing key` : '';
      el.textContent =
        `Frame contains ${counts.total} native-only WGSL draw(s) ` +
        `(${counts.unique_shaders.length} ${shaderWord}${danglingNote}). ` +
        `WebGL renders base PBR fallback — click an instance to inspect surface_shader & surface_params.`;
      el.classList.remove('hidden');
      el.classList.toggle('err', counts.dangling > 0);
      return;
    }
  }
  el.textContent = '';
  el.classList.add('hidden');
  el.classList.remove('err');
}

function refreshInspector() {
  const frame = currentFrameObject();
  const resolved = resolveSelectedInFrame(frame, state.selectedPick);
  if (!resolved) {
    updateSurfaceNotice(frame, null);
    if (state.selectedPick) {
      dom.inspector.textContent = 'Selected instance is not present in the current frame.';
    }
    return;
  }
  const inst = resolved.instance;
  const customSurface = summarizeCustomSurfaceForInspector(frame, resolved.recordIndex);
  updateSurfaceNotice(frame, customSurface);

  const payload = {
    record_index: resolved.recordIndex,
    instance: inst,
  };
  if (customSurface) {
    payload.custom_surface = customSurface;
  }
  if (state.bridge && !state.offlineFrames && inst.entity_index !== null && inst.entity_index !== undefined) {
    try {
      payload.sim_entity = state.bridge.entityJson(inst.entity_index);
    } catch (e) {
      payload.sim_entity_error = String(e.message || e);
    }
  }
  dom.inspector.textContent = JSON.stringify(payload, null, 2);
}

function renderCurrent(snapCamera = false) {
  if (state.offlineFrames) {
    const env = state.offlineFrames[state.offlineIdx];
    if (!env) return;
    const frame = env.frame || env;
    view.applyFrame(frame, null, snapCamera);
    updateHud(env);
  } else if (state.bridge && state.bridge.handle !== 0) {
    const env =
      state.useTypedStream && state.bridge.supportsTypedStream()
        ? state.bridge.frameEnvelopeTyped()
        : state.bridge.frameEnvelope();
    view.applyFrame(env.frame, state.bridge, snapCamera);
    updateHud(env);
  }
  view.render();
}

function applyLiveInput(action, value) {
  if (!state.bridge || state.bridge.handle === 0 || state.offlineFrames) return;
  try {
    state.bridge.input(action, value);
  } catch (e) {
    showBanner(`Input error: ${e.message || e}`);
  }
}

function bindHoldButton(btn, action, onVal, offVal = 0.0) {
  let active = false;
  const down = () => {
    if (active) return;
    active = true;
    btn.classList.add('active');
    applyLiveInput(action, onVal);
  };
  const up = () => {
    if (!active) return;
    active = false;
    btn.classList.remove('active');
    applyLiveInput(action, offVal);
  };
  btn.addEventListener('pointerdown', down);
  btn.addEventListener('pointerup', up);
  btn.addEventListener('pointerleave', up);
  btn.addEventListener('pointercancel', up);
  activeHoldReleases.push(up);
}

bindHoldButton(dom.actFwd, 'forward', 1.0, 0.0);
bindHoldButton(dom.actLeft, 'turn', 1.0, 0.0);
bindHoldButton(dom.actRight, 'turn', -1.0, 0.0);
bindHoldButton(dom.actBoost, 'boost', 1.0, 0.0);

dom.cmdPulse.addEventListener('click', () => {
  if (!state.bridge || state.bridge.handle === 0 || state.offlineFrames) return;
  try {
    state.bridge.command('pulse_cmd', { strength: 2.5 });
    renderCurrent();
  } catch (e) {
    showBanner(`Command error: ${e.message || e}`);
  }
});

function isEditableTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || Boolean(el.isContentEditable);
}

function syncKeyboardAxis(code) {
  if (code === 'KeyW' || code === 'KeyS') {
    const val = (state.heldKeys.has('KeyW') ? 1.0 : 0.0) - (state.heldKeys.has('KeyS') ? 1.0 : 0.0);
    applyLiveInput('forward', val);
  } else if (code === 'KeyA' || code === 'KeyD') {
    const val = (state.heldKeys.has('KeyA') ? 1.0 : 0.0) - (state.heldKeys.has('KeyD') ? 1.0 : 0.0);
    applyLiveInput('turn', val);
  } else if (code === 'Space') {
    applyLiveInput('boost', state.heldKeys.has('Space') ? 1.0 : 0.0);
  }
}

window.addEventListener('keydown', (ev) => {
  if (isEditableTarget(ev.target)) return;
  if (state.heldKeys.has(ev.code)) return;
  if (ev.code === 'KeyW' || ev.code === 'KeyS' || ev.code === 'KeyA' || ev.code === 'KeyD' || ev.code === 'Space') {
    if (ev.code === 'Space') ev.preventDefault();
    state.heldKeys.add(ev.code);
    syncKeyboardAxis(ev.code);
  } else if (ev.code === 'KeyP' && state.bridge && state.bridge.handle !== 0 && !state.offlineFrames) {
    state.heldKeys.add(ev.code);
    try {
      state.bridge.command('pulse_cmd', { strength: 2.5 });
      renderCurrent();
    } catch (e) {
      showBanner(`Command error: ${e.message || e}`);
    }
  }
});

window.addEventListener('keyup', (ev) => {
  if (!state.heldKeys.has(ev.code)) return;
  state.heldKeys.delete(ev.code);
  syncKeyboardAxis(ev.code);
});

window.addEventListener('blur', () => {
  const hadFwd = state.heldKeys.has('KeyW') || state.heldKeys.has('KeyS');
  const hadTurn = state.heldKeys.has('KeyA') || state.heldKeys.has('KeyD');
  const hadBoost = state.heldKeys.has('Space');
  state.heldKeys.clear();
  if (hadFwd) applyLiveInput('forward', 0.0);
  if (hadTurn) applyLiveInput('turn', 0.0);
  if (hadBoost) applyLiveInput('boost', 0.0);
  for (const release of activeHoldReleases) {
    release();
  }
});

dom.btnPlay.addEventListener('click', () => {
  state.playing = !state.playing;
  dom.btnPlay.textContent = state.playing ? 'Pause' : 'Play';
});

dom.btnStep1.addEventListener('click', () => {
  state.playing = false;
  dom.btnPlay.textContent = 'Play';
  try {
    if (state.offlineFrames) {
      state.offlineIdx = Math.min(state.offlineFrames.length - 1, state.offlineIdx + 1);
    } else if (state.bridge && state.bridge.handle !== 0) {
      state.bridge.step(1);
    }
    renderCurrent();
  } catch (e) {
    showBanner(`Step error: ${e.message || e}`);
  }
});

dom.btnStep10.addEventListener('click', () => {
  state.playing = false;
  dom.btnPlay.textContent = 'Play';
  try {
    if (state.offlineFrames) {
      state.offlineIdx = Math.min(state.offlineFrames.length - 1, state.offlineIdx + 10);
    } else if (state.bridge && state.bridge.handle !== 0) {
      state.bridge.step(10);
    }
    renderCurrent();
  } catch (e) {
    showBanner(`Step error: ${e.message || e}`);
  }
});

dom.scrubber.addEventListener('input', () => {
  const target = Number(dom.scrubber.value);
  state.playing = false;
  dom.btnPlay.textContent = 'Play';
  try {
    if (state.offlineFrames) {
      state.offlineIdx = Math.max(0, Math.min(state.offlineFrames.length - 1, target));
    } else if (state.bridge && state.bridge.handle !== 0) {
      state.bridge.seek(BigInt(Math.max(0, Math.floor(target))));
    }
    renderCurrent();
  } catch (e) {
    showBanner(`Seek error: ${e.message || e}`);
  }
});

const DEFAULT_INSPECTOR_HINT =
  'Click an instance in the viewport to inspect its Render IR fields and live reflected Sim components.';

dom.btnResetSim.addEventListener('click', () => {
  if (!state.bridge) return;
  try {
    const seed = parseU64Decimal(dom.seedInput.value);
    state.bridge.create(seed, 60);
    state.offlineFrames = null;
    state.selectedPick = null;
    dom.inspector.textContent = DEFAULT_INSPECTOR_HINT;
    state.accumMs = 0;
    dom.scrubber.max = '600';
    dom.modeVal.textContent = wasmModeLabel('live');
    view.clearSceneCaches();
    showBanner('');
    renderCurrent(true);
  } catch (e) {
    showBanner(`Seed reset error: ${e.message || e}`);
  }
});

dom.camFollow.addEventListener('click', () => {
  view.setFreeOrbit(false);
  dom.camFollow.classList.add('active');
  dom.camOrbit.classList.remove('active');
  renderCurrent(true);
});

dom.camOrbit.addEventListener('click', () => {
  view.setFreeOrbit(true);
  dom.camOrbit.classList.add('active');
  dom.camFollow.classList.remove('active');
});

dom.camReset.addEventListener('click', () => renderCurrent(true));
dom.expectHash.addEventListener('input', updateHashMatch);

dom.copySimHash.addEventListener('click', () => {
  if (navigator.clipboard) navigator.clipboard.writeText(dom.simHash.textContent || '');
});
dom.copyIrHash.addEventListener('click', () => {
  if (navigator.clipboard) navigator.clipboard.writeText(dom.irHash.textContent || '');
});

dom.canvas.addEventListener('click', (ev) => {
  const hit = view.pick(ev.clientX, ev.clientY);
  state.selectedPick = hit
    ? { recordIndex: hit.recordIndex, nodeKey: hit.nodeKey, id: hit.instance.id }
    : null;
  if (!hit) {
    updateSurfaceNotice(currentFrameObject(), null);
    dom.inspector.textContent = 'No instance hit. Click any 3D mesh to inspect it.';
    return;
  }
  refreshInspector();
});

dom.btnExportRec.addEventListener('click', () => {
  if (!state.bridge || state.bridge.handle === 0 || state.offlineFrames) {
    showBanner('InputRecord export requires an active live WASM session (exit offline mode first).');
    return;
  }
  try {
    const text = state.bridge.recordJson();
    const blob = new Blob([text], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'playtest.record.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);

    const tick = state.lastEnvelope?.tick ?? 0;
    const hz = state.lastEnvelope?.tick_hz ?? 60;
    const hash = state.lastEnvelope?.sim_hash ?? '<HASH>';
    dom.replayCmd.textContent =
      `Exported playtest.record.json (tick=${tick}, tick_hz=${hz}, sim_hash=${hash}).\n` +
      `Verify bit-exact parity natively via:\n` +
      `InputRecord::parse(...) + Sim::replay(&build_demo_app(${hz})?, &rec, Vec::new(), ${tick})`;
  } catch (e) {
    showBanner(`Export error: ${e.message || e}`);
  }
});

dom.btnImportRec.addEventListener('click', () => dom.fileRecord.click());
dom.fileRecord.addEventListener('change', async () => {
  const file = dom.fileRecord.files?.[0];
  if (!file || !state.bridge) return;
  try {
    const text = await file.text();
    // Atomic: if createFromRecord throws, previous session & offline mode remain untouched.
    state.bridge.createFromRecord(text);
    state.offlineFrames = null;
    state.selectedPick = null;
    dom.inspector.textContent = DEFAULT_INSPECTOR_HINT;
    state.accumMs = 0;
    dom.scrubber.max = '600';
    dom.modeVal.textContent = wasmModeLabel('replay');
    view.clearSceneCaches();
    showBanner(`Loaded InputRecord: ${file.name}`);
    renderCurrent(true);
  } catch (e) {
    showBanner(`Invalid InputRecord: ${e.message || e}`);
  } finally {
    dom.fileRecord.value = '';
  }
});

dom.btnLoadFrame.addEventListener('click', () => dom.fileFrame.click());
dom.fileFrame.addEventListener('change', async () => {
  const file = dom.fileFrame.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const frames = parseOfflineFramesText(text);
    const firstFrame = frames[0].frame || frames[0];
    // Validate & apply frame 0 before mutating controller state.
    view.clearSceneCaches();
    try {
      view.applyFrame(firstFrame, null, true);
    } catch (applyErr) {
      // Restore previous view on unexpected WebGL/texture failure.
      try {
        renderCurrent(true);
      } catch {
        // Ignore secondary recovery error.
      }
      throw applyErr;
    }
    state.offlineFrames = frames;
    state.offlineIdx = 0;
    state.selectedPick = null;
    dom.inspector.textContent = DEFAULT_INSPECTOR_HINT;
    state.accumMs = 0;
    state.playing = false;
    dom.btnPlay.textContent = 'Play';
    dom.modeVal.textContent = `offline (${frames.length}f)`;
    showBanner(`Loaded ${frames.length} offline Frame(s) from ${file.name}`);
    updateHud(frames[0]);
    view.render();
  } catch (e) {
    showBanner(`Frame load error: ${e.message || e}`);
  } finally {
    dom.fileFrame.value = '';
  }
});

function tickLoop(nowMs) {
  requestAnimationFrame(tickLoop);
  if (state.lastTickMs === 0) state.lastTickMs = nowMs;
  const dtMs = Math.min(100, Math.max(0, nowMs - state.lastTickMs));
  state.lastTickMs = nowMs;

  if (state.playing) {
    const tickHz = state.lastEnvelope?.tick_hz || 60;
    const stepMs = 1000 / tickHz;
    state.accumMs += dtMs;
    const steps = Math.min(4, Math.floor(state.accumMs / stepMs));
    if (steps > 0) {
      state.accumMs -= steps * stepMs;
      try {
        if (state.offlineFrames) {
          state.offlineIdx = (state.offlineIdx + steps) % state.offlineFrames.length;
        } else if (state.bridge && state.bridge.handle !== 0) {
          state.bridge.step(steps);
        }
        renderCurrent();
        return;
      } catch (e) {
        state.playing = false;
        dom.btnPlay.textContent = 'Play';
        showBanner(`Playback paused: ${e.message || e}`);
      }
    }
  }
  view.render();
}

async function boot() {
  try {
    const bridge = await WasmBridge.load(WASM_URL);
    const seed = parseU64Decimal(dom.seedInput.value || '7');
    bridge.create(seed, 60);
    state.bridge = bridge;
    dom.modeVal.textContent = wasmModeLabel('live');
    showBanner('');
    renderCurrent(true);
  } catch (e) {
    dom.modeVal.textContent = 'offline ready';
    showBanner(
      `WASM module not found (${e.message}). Build wasm via README.md, or click "Load .frame.json / .ndjson" to inspect offline Frame dumps.`,
    );
  }
  requestAnimationFrame(tickLoop);
}

boot();

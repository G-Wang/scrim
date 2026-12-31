---
name: scrim-photoskin
description: Optional, model-agnostic image-guided surface authoring and look-dev workflow for Scrim 3D assets. Renders calibrated clay/silhouette plates in headless scrim-render, enforces non-vacuous camera/silhouette alignment (IoU >= 0.60), extracts de-lit PBR maps or compact multi-state SurfaceShader + SurfaceFieldConfig representations within Render IR budgets, and verifies outputs with programmatic audits and blind order-swapped visual judging.
---

# Scrim PhotoSkin — Model-Agnostic Image-Guided Surface Authoring

Turn calibrated reference images into deterministic, budget-checked Scrim 3D materials without coupling your project to any specific image generator, DCC script, or engine modification.

This is an **optional Tier-4 / game-asset workflow skill**. It requires **zero changes to Scrim core crates**, adds **zero runtime AI or network dependencies**, and works with **any** image-to-image model, diffusion pipeline, or artist-painted / photographed reference plates ("bring your own pictures").

Read [`skills/scrim/SKILL.md`](../scrim/SKILL.md) for Scrim's full Render IR and CLI reference, and [`AGENTS.md`](../../AGENTS.md) for determinism rules before writing asset-loading code.

## Non-Negotiable Scrim Boundaries

- **Offline authoring only; deterministic runtime:** Image generation, de-lighting, normal/roughness fitting, and UV baking run offline. Runtime `Sim` remains bit-exact (`x86_64 == arm64`), and `Renderer` remains strictly stateless (`Frame -> Image`, zero hidden GPU history).
- **Dynamic states live in simulation, `surface_params`, or `frame.surface_field`:** Interactive burn, frost, wetness, rust, or wear states belong in reflected/snapshot-persisted simulation state feeding per-material `Material::surface_params` or a caller-updated linear `SurfaceFieldConfig` texture (`frame.surface_field`), never hidden inside renderer caches.
- **Respect hardware budgets:** Stay inside `wgpu::Limits::downlevel_defaults()` (`<= 16` fragment sampled textures; spliced `SurfaceShader` pipelines already use `15 / 16` slots) and Render IR caps (`Frame::texture_budget()`, `Frame::custom_mesh_budget()`, `Frame::surface_shader_budget()`).
- **Honest memory tradeoff:** Compact procedural/parametric tables save **on-disk and download bytes**, not GPU VRAM once expanded into uploaded textures. Choose baked PBR textures, triplanar `micro_detail_texture`, or procedural `SurfaceShader` + `surface_field` based on what your game actually needs.

## 1. Lock Geometry, UVs, and Calibrated Views (`scrim-render`)

Start from an existing validated Scrim mesh (`Primitive::Custom`, `PreparedMesh`, `build_loft`, or `scrim-gltf` import). Never tune surface appearance while geometry, scale, or camera framing are still drifting.

1. **Choose UV layout up front:**
   - If baking unique albedo/normal/metallic-roughness maps, give the mesh clean, non-overlapping `[0, 1]` UVs (Scrim uses a top-left `UV (0, 0)` texture origin; when testing upright images on built-in `Primitive::Cube`, flip `V` via `uv_scale = [1.0, -1.0]`, `uv_offset = [0.0, 1.0]`) with texel padding across seams.
   - If you do not have custom UVs (or want repeatable high-frequency surface texture across large props), target world-space triplanar `.with_micro_detail_texture(key, scale, strength)` and/or `SurfaceShader` (`in.local_pos`, `in.world_pos`, `in.world_normal`).
2. **Capture isolated calibrated views from one shared `Frame`:**
   - Scrim's `Camera` is perspective (`fov_y_deg` in `1.0..=179.0`, `near > 0.0`, `far > near`). For low-distortion orthographic-like material plates, use a narrow telephoto `fov_y_deg` (`8.0..=20.0`) positioned proportionally farther back, with tight `near`/`far` planes bracketing the asset AABB.
   - Use `MultiviewCapture` with an explicit `MultiviewConfig` (it does not implement `Default`):
     ```rust
     let cfg = MultiviewConfig {
         selection: InstanceSelection::Ids(vec![hero_id]),
         isolate: true,
         views, // Vec<ViewSpec> using ViewCamera::SelectionOffset or ViewCamera::Absolute
         max_ticks: 1,
         width: 512,
         height: 512,
         cols: 3,
         pad: 4,
     };
     ```
     Save `ViewMetadata::{view_name, camera, selection_world_aabb, source_ir_hash, view_ir_hash}` alongside the rendered PNGs so offline projection math reproduces the exact `Camera::view_matrix()` and `Camera::projection_matrix(aspect)`.
3. **Separate mask/clay plates from final look-dev lighting:**
   - **Clay & dense silhouette plate (SDR):** Assign flat perceptual mid-grey matte materials (`Material::matte_srgb(0.5, 0.5, 0.5, 0.85)`) or distinct flat per-part material-ID colors under soft even lighting with `frame.post_fx.hdr_pipeline = false`, `frame.post_fx.msaa_samples = 1` (for crisp binary foreground alpha), `frame.environment.fog_density = 0.0` (distance fog still shades drawn surfaces even on transparent backgrounds), and `frame.environment.transparent_background = true` so the PNG alpha channel gives an exact isolated silhouette mask (`transparent_background = true` cannot be combined with `post_fx.hdr_pipeline = true` — Scrim rejects that pairing with `E-RENDER`).
   - **Sparse cutout/visibility spot-checks (never per-pixel loops):** To verify specific pixels against main-pass `alpha_cutoff` or procedural `SurfaceShader` cutouts (including on valid `hdr_pipeline = true` frames), use `renderer.pick_visible_instance_at(&frame, &camera, width, height, px, py) -> Result<Option<PixelHit>, Error>`. Keep this strictly to sparse probes — each call with visible opaque/cutout geometry performs a synchronous `2×2`-scissor GPU submit and `1×1` readback (sweeping every pixel of a `512×512` plate would execute `262,144` blocking round-trips). Note also that `pick_visible_instance_at` evaluates the full `frame.instances` slice (if you filter `frame.instances` to match `isolate: true`, match hits by `id`/`label` since `PixelHit::instance_index` indexes the filtered slice), samples `1×` pixel centers even when `msaa_samples = 4`, excludes alpha-blended/transmissive instances, and preserves `last_render_stats()` and `Frame::ir_hash()`.
   - **Locked look-dev rig:** For final A/B comparisons, freeze `frame.camera`, `frame.sun`, `frame.environment`, `frame.point_lights`, `frame.area_lights`, `frame.local_fog_volumes`, `frame.planar_reflection`, `frame.reflection_probe`, `frame.occluded_highlight`, and `frame.post_fx` (`hdr_pipeline`, `exposure`, `tonemap`, `msaa_samples`, `tint_key`) identically between baseline and candidate frames.

## 2. Supply Aligned Reference Plates (Model-Agnostic)

Use **any** image-to-image model, editing model, diffusion control pipeline, or manual 2D paint-over / photo-matching workflow that accepts your calibrated clay plate as input.

- **Brief / prompt contract (independent of model vendor):**
  - Keep camera angle, focal length, framing, and object silhouette **strictly identical** to the input clay render.
  - Request **diffuse, overcast, shadow-free lighting** for albedo extraction plates (avoid harsh rim lights, baked specular streaks, or strong cast shadows that contaminate base color).
  - Generate **aligned state variants** from the exact same locked camera(s) when authoring dynamic materials (e.g., `new`, `worn`, `burnt`, `frosted`, `wet`/`rusted`).
  - Generate **close-up macro patches** (tileable or flat orthographic-like swatches) separately when up-close pores, grain, scratches, or weave matter.
- **Visibility- and fit-based LOD (adapted from `SceneAnything`):**
  - Check `my-sim inspect <scenario.toml>` `coverage_pct` (note: clamped screen-space **AABB** percentage, not occluded visible pixel count) before budgeting assets. Spend multi-view plates and higher texture resolutions only on hero surfaces with meaningful screen coverage; keep distant or secondary props on shared `micro_detail_texture` or compact parameterized `SurfaceShader` finishes.
  - Explicitly mark every UV island or backface region unseen by your reference views as **`inferred`** (filled by symmetry, seamless tile continuation, or procedural rules). Never treat inferred regions as measured data; audit them explicitly from novel turnaround cameras in Step 6.

## 3. Enforce a Non-Vacuous Silhouette Alignment Gate (`IoU >= 0.60`)

Never project pixels or fit material tables from a shifted, rescaled, or hallucinated image generation.

1. Build binary foreground masks (and their background complements `B = !M`) at identical `(width, height)` (`N = width * height`):
   - `M_clay`: pixels with `alpha > 0` from the isolated SDR `transparent_background = true` (`msaa_samples = 1`) clay plate (when capturing via `clip`, also assert `frames[i].rendering.transparent_background == true`).
   - `M_ref`: foreground mask of the generated/supplied reference plate (alpha channel or explicit background keying/segmentation).
2. Enforce symmetric non-vacuous preconditions **before** computing IoU:
   - Fail loudly if `|M_clay| == 0` or `|M_ref| == 0` (prevents `0 / 0 = NaN` silently bypassing `< 0.60` checks).
   - Fail loudly if `|M_clay| == N` or `|M_ref| == N` (catches forgotten `transparent_background = true` where the sky dome fills `alpha == 255`, as well as completely unsegmented opaque reference plates).
3. Compute both foreground and background Intersection-over-Union:
   - `IoU_fg = |M_clay ∩ M_ref| / |M_clay ∪ M_ref|`
   - `IoU_bg = |B_clay ∩ B_ref| / |B_clay ∪ B_ref|`
4. **Hard gate:**
   - Reject and regenerate (or re-mask/re-align) any plate where either `IoU_fg` or `IoU_bg` is non-finite or **`min(IoU_fg, IoU_bg) < 0.60`**. Checking `IoU_bg` alongside `IoU_fg` catches unsegmented or 1-pixel-bordered reference plates even when a close-up hero covers `>= 60%` of the frame.
   - For direct UV projection on rigid hero props, target **`IoU_fg >= 0.85`** (with `IoU_bg >= 0.60`) and erode the projection boundary by 1–2 pixels (followed by UV seam dilation/bleed fill) so background edge halos never bake onto silhouette borders.
   - Reject plates with strong baked directional cast shadows before de-lighting.

## 4. Choose the Scrim Surface Representation

Pick the leanest representation that achieves your visual target within Scrim's budgets:

| Asset Need | Recommended Scrim Representation | Color Space, Mip & Batching Rules |
| --- | --- | --- |
| Unique hero prop with asymmetric wear/markings | Baked PBR textures (`base_color`, `normal`, `metallic_roughness`, optional `emissive`) on `Material` | `base_color` / `emissive`: `TextureData::from_rgba_srgb` + `.with_mips(true)`; `normal` (`+X` right / `+∇U`, `+Y` up / `-∇V`) & `metallic_roughness` (`G = roughness`, `B = metallic`): `TextureData::from_rgba_linear` + `.with_mips(true)`. Note: `with_mips(true)` does not preserve alpha coverage for `alpha_cutoff` cutouts or apply Toksvig normal-mip renormalization. |
| Close-up grain, pores, brushed metal, fabric without 4K base maps | World-space triplanar `.with_micro_detail_texture(key, scale, strength)` (`R/G` slopes, `B` cavity) | `TextureData::from_rgba_linear`; keep `.with_mips(false)` (`micro_detail` is explicit-LOD `0.0` mip-0-only — Scrim automatically fades by pixel footprint and folds Toksvig roughness). |
| World-space / static-zone multi-state surface (ground burn/wetness/frost/rust zones) | Parameterized `SurfaceShaderData::new(wgsl)` + `frame.surface_field = Some(SurfaceFieldConfig::...)` | `surface_field` is a **single frame-wide world-space planar parallelogram with orthogonal projection** (`origin`, `u_axis`, `v_axis` or `world_xz`): `TextureData::from_rgba_linear`, keep `.with_mips(false)` (explicit-LOD `0.0` mip-0-only); all 4 channels (`R, G, B, A`) are linear `[0, 1]` weights (`A < 1.0` NEVER marks opaque meshes translucent or alters shadows). Moving props slide through this world-space field and vertical faces/undersides share projected texels; for per-object 3D local states, drive transitions from `in.local_pos`/`in.uv` + `Material::surface_params` (`in.params`). |
| Hero props with dynamic local weather/damage + unique base markings | Hybrid: baked base PBR maps + shared parameterized `SurfaceShader` reading `in.base_albedo`/`in.base_roughness`/`in.params` (and optionally `in.field`) | Share **one** parameterized `SurfaceShader` (Rust `Material::surface_params: [[f32; 4]; 4]` set via `.with_surface_shader(key, params)`, exposed in WGSL as `in.params`) to keep shader-module count at `1` and pipeline count at `1` per active `(target, blend, skinned, reflection_cw, sample_count)` variant (`MAX_FRAME_SURFACE_SHADERS = 16`, `MAX_SURFACE_SHADER_CACHE_PIPELINES = 64`). Note: instances coalesce into a single instanced draw call **only** within the same opaque/translucent pass when contiguous in `frame.instances` (and still adjacent after translucent back-to-front sorting) and sharing the exact same mesh, `skin_palette`, `surface_shader`, and all 6 material texture keys (`mat_key`) — distinct per-prop baked base maps draw separately unless packed into a shared atlas. |

### Practical Baking & Shader Notes

- **De-lighting before baking albedo:** Divide out low-frequency shading from your clay render (or average opposite soft-lit plates) and clamp specular peaks so baked `base_color` stays physically plausible under novel Scrim `sun`, `point_lights`, `area_lights`, and `reflection_probe` setups.
- **Multi-state `SurfaceShader` contract:**
  - Start from `var out = surface_output_from_input(in);` inside `fn eval_surface(in: SurfaceInput) -> SurfaceOutput`.
  - Keep snippets pure (`<= MAX_SURFACE_SHADER_BYTES = 16 KiB`; pure helpers, `struct`s, and module-scope `const` are allowed; module-scope `var` state, texture/sampler ops, `discard`, barriers, and shadowed WGSL built-in names are rejected at preflight).
  - Map measured multi-state color/roughness/metallic/emissive transitions using per-instance `in.params[0..4]` (and `in.field` for world-space planar zones such as `heat = in.field.r`, `wet = in.field.g`, `frost = in.field.b`, `age = in.field.a`) so one shader drives many props without multiplying shader modules.
  - `eval_surface` runs in main, planar-reflection, `Renderer::bake_reflection_probe`, and `Renderer::pick_visible_instance*` (`fs_pick`) passes; returning low `out.alpha` discards nothing in `fs_main` or `fs_pick` unless `Material::alpha_cutoff` is `Some(c)`, and shadow-map / occluded-highlight cutouts follow base `albedo[3] * base_color_texture.a` (set `cast_shadow = false` for procedural dissolves).
  - In live desktop apps (`scrim-platform`), pre-compile shaders before frame 0 via `Renderer::warm_surface_shaders(&frame)` inside `with_renderer_init`.

## 5. Run Programmatic Budget & Determinism Audits First

Before asking any human or VLM to judge aesthetics, pass all deterministic gates:

1. **Check Render IR budgets before `Frame::validate()`:**
   - `frame.texture_budget()` — verify `is_within_limits()` against `MAX_TEXTURES` (`256`), `MAX_REGISTERED_TEXTURE_BYTES` (`256 MiB`), `MAX_FRAME_TEXTURES` (`128`), `MAX_FRAME_TEXTURE_BYTES` (`128 MiB`), `MAX_TEXTURE_DIMENSION` (`4096`), and `MAX_TEXTURE_BYTES` (`64 MiB`). Remember `with_mips(true)` charges full `resident_byte_size()` (~1.33× mip-0 bytes for square POT textures, approaching ~2.0× for 1D `N×1` strips), and leave `with_mips(false)` on explicit-LOD `0.0` slots (`micro_detail`, `lightmap`, `sun.light_filter`, `surface_field`).
   - `frame.custom_mesh_budget()` — verify `is_within_limits()` against `MAX_CUSTOM_MESHES` (`1_024`) plus `skin_influence_count`/`lightmap_uv_count <= MAX_CUSTOM_MESHES`, `missing_count == 0`, `duplicate_count == 0`, and zero orphan streams; call `frame.retain_referenced_custom_meshes()` when subsetting a large catalog (note: trimming unused entries intentionally changes `Frame::ir_hash()`).
   - `frame.surface_shader_budget()` — verify registered (`<= 64`), aggregate registered bytes (`<= MAX_REGISTERED_SURFACE_SHADER_BYTES`, `512 KiB`), per-frame (`<= 16`), and empty `missing_keys`; call `frame.retain_referenced_surface_shaders()` if trimming unused catalog shaders (also updates `Frame::ir_hash()`).
2. **Verify CPU geometry & determinism:**
   ```bash
   my-sim inspect scenarios/lookdev.toml --at 0 --out .scrim-out/inspect.json
   ```
   Confirm `ir_hash` is stable, `Sim::hash()` is untouched by extraction, and target meshes have expected `on_screen` / `coverage_pct` (screen-space AABB percentage).
3. **Render locked frames/sheets & machine-check invariants:**
   ```bash
   my-sim clip scenarios/lookdev.toml \
     --at 0,30,60 --width 512 --height 512 --cols 3 --backend auto \
     --out .scrim-out/candidate.png --frames-dir .scrim-out/candidate_frames \
     --inspect-out .scrim-out/clip_inspect.json \
     --check not_blank \
     --check visible:hero_prop:5.0:unclipped \
     --check grounded:hero_prop:0.0:0.02 \
     > .scrim-out/clip.json
   ```
   (Use `--backend software` on headless Linux/Windows without a GPU, or `--backend auto` on macOS where Metal has no CPU software adapter.) Inspect `frames[i].rendering` in `clip`'s **stdout JSON** (`.scrim-out/clip.json`, *not* `--inspect-out`, which records CPU Render IR state and projected AABBs without live GPU `rendering` telemetry) for `hdr_active`, `hdr_fallback_reason`, `msaa_samples`, `surface_field_active`, and `surface_shaders` to verify the intended shading path actually ran.
4. **Quantify pixel deltas against the baseline:**
   ```bash
   my-sim img-diff .scrim-out/baseline_frames/frame_000_t000000.png \
     .scrim-out/candidate_frames/frame_000_t000000.png \
     --out .scrim-out/diff_heatmap.png --amplify 8
   ```
   Prefer diffing individual frames from `--frames-dir` (or keep `--at`/`--width`/`--height`/`--cols`/`--pad` strictly identical when comparing contact sheets so labels/borders never dominate). Verify `diff_pixels > 0` on the edited asset, and inspect `diff_heatmap.png` (and/or check for zero unexpected changed pixels outside the target asset's `screen_bbox`) — do **not** rely solely on `largest_diff_region`, which reports only the single largest 8-connected diff component and would miss smaller stray background or shadow regressions.

## 6. Run an Independent Blind Order-Swapped Visual Critic

Do not trust the authoring loop to grade its own renders. Pair every material iteration with an independent visual critic (a fresh VLM context with no authoring history, or a human reviewer):

1. **Assemble matched A/B contact sheets** (identical locked cameras, lights, `PostFxConfig`, and resolution) containing:
   - **Reference-aligned views** (evaluating fidelity to material intent and proper de-lighting),
   - **Novel lighting views** (rotated `frame.sun` azimuth/elevation to expose baked shadows or frozen specular highlights), and
   - **Novel turnaround & close-up views** explicitly covering **`inferred`** backfaces, UV seams, and high-frequency grazing angles (catching mip shimmer or stretched projections).
2. **Enforce blind order-swapping with an explicit tie option:**
   - Strip all identifying labels (`"before"`, `"after"`, `"v2"`, file paths); show only `"Image 1"` and `"Image 2"`, and always give the judge three choices: `"Image 1"`, `"Image 2"`, or `"Tie / no meaningful difference"`.
   - Query the judge **twice** per comparison: once as `(Baseline, Candidate)` and once swapped as `(Candidate, Baseline)`.
   - Count a clear win **only** if the judge picks the same render in both orders. Treat position-flipped or win+tie answers as an inconclusive tie.
3. **Run an identical-image tie control:**
   - Include a calibration pair `(Baseline, Baseline)` (or `(Candidate, Candidate)`) under the exact same three-way prompt (`Image 1` / `Image 2` / `Tie`).
   - If the judge invents a decisive preference between two identical images instead of returning `Tie`, invalidate the evaluation pass and tighten the rubric before accepting results.
4. **Score concrete failure modes separately:**
   - Silhouette & scale preservation (no unintended geometry or normal-offset inflation),
   - Novel-light material realism (albedo free of baked cast shadows; roughness/metallic response physically plausible),
   - UV seam & `inferred` backface cleanliness (no hard projection cutoffs or smeared sides),
   - Minification & close-up stability (no sparkle/shimmer across camera motion when `with_mips(true)` and `micro_detail_texture` are active).

## 7. Attribution & Clean-Room Hygiene

- Keep external generated plates, training references, and large binary textures in your **game repository** (Tier 4), never inside Scrim's core engine crates.
- Record licenses and provenance for any external photo/texture references you incorporate into your game's own third-party notices.

## Credits & Inspiration

This workflow adapts two published lines of work into a clean-room, model-agnostic Scrim guide (zero third-party code, weights, or assets copied):

- **PhotoSkin** — Ediz Ege Mercan, *"PhotoSkin: from picture to code"* (<https://lab.edizegemercan.com/posts/photoskin/>; [`EddizEge/photoskin`](https://github.com/EddizEge/photoskin), MIT License, 2026): locked-camera clay-to-photo material measurement, multi-state surface tables, close-up detail layers, and per-point state-field blending.
- **SceneAnything** — Bowen Xue, Saeed Hadadan, Fabrice Rousselle, Zahra Montazeri, Ravi Ramamoorthi, and Milos Hasan, *"SceneAnything: Agentic Reconstruction of Large-Scale Mesh Scenes from a Single Video"* ([arXiv:2611.25340](https://arxiv.org/abs/2611.25340), Nov 2026): camera-grounded construction, visibility- and fit-based LOD with explicit `inferred` tagging for unobserved regions, programmatic audits, and independent blind visual comparisons.

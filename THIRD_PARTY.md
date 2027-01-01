# Third-Party Notices

Scrim is dual-licensed under `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`).

Every vendored file, ported algorithm, or external asset added to this repository
must be recorded here with its upstream URL, copyright notice, and license before
a PR is merged.

## Algorithms Implemented from Published Descriptions

- **SplitMix64 and Xoshiro256\*\*** (`crates/scrim-math/src/rng.rs`):
  Pseudorandom number generators designed by Sebastiano Vigna and David Blackman,
  released to the public domain (`CC0-1.0`). Implemented cleanly from their published
  specification (<https://prng.di.unimi.it/>).

- **FNV-1a 64-bit hash** (`crates/scrim-math/src/hash.rs`):
  Fowler–Noll–Vo hash function (public domain; <https://www.isthe.com/chongo/tech/comp/fnv/>).

- **Nearly Divisionless Unbiased Integer Range Sampling** (`crates/scrim-math/src/rng.rs`):
  Algorithm by Daniel Lemire ("Fast Random Integer Generation in an Interval",
  *ACM TOMACS*, 2019), implemented cleanly from the published algorithm.

- **Payne–Hanek Trigonometric Range Reduction** (`crates/scrim-math/src/dmath.rs`):
  Classic multi-precision argument reduction algorithm (M. Payne and R. Hanek,
  *ACM SIGNUM Newsletter*, 1983), implemented cleanly from first principles.

- **Shepperd's Matrix-to-Quaternion Extraction** (`crates/scrim-math/src/spatial.rs`):
  Classic numerical algorithm (S. W. Shepperd, *Journal of Guidance and Control*, 1978),
  implemented cleanly from the published derivation.

- **Delta Debugging (`ddmin`)** (`crates/scrim-core/src/monkey.rs`):
  Input minimization algorithm by Andreas Zeller and Ralf Hildebrandt ("Simplifying
  and Isolating Failure-Inducing Input", *IEEE Transactions on Software Engineering*,
  2002), implemented cleanly from the published algorithm.

- **Cook–Torrance GGX Microfacet BRDF** (`crates/scrim-render/src/shader.wgsl`):
  Standard microfacet PBR formulation (B. Walter et al., *EGSR*, 2007; C. Schlick,
  *Computer Graphics Forum*, 1994; B. Karis, *Real Shading in Unreal Engine 4*, 2013),
  implemented cleanly from published equations.

- **ACES Filmic Tone Mapping Rational Fit** (`crates/scrim-render/src/shader.wgsl`, `crates/scrim-render/src/post_fx.wgsl`):
  Rational approximation curve published by Krzysztof Narkowicz (2016,
  <https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/>,
  public domain / CC0), implemented directly in WGSL.

- **Screen-Space Derivative Cotangent Frame Normal Mapping** (`crates/scrim-render/src/shader.wgsl`):
  Tangent-space normal perturbation without precomputed vertex tangents following
  Christian Schüler ("Followup: Normal Mapping Without Precomputed Tangents",
  <https://www.thetenthplanet.de/archives/1180>, 2013) and glTF 2.0 §3.9.3 tangent-space
  conventions, implemented cleanly from published equations in WGSL.

- **Reinhard & AgX Tone Mapping Curves** (`crates/scrim-render/src/post_fx.wgsl`):
  Global Reinhard tone mapping (E. Reinhard et al., *SIGGRAPH*, 2002) and the minimal
  analytical AgX sigmoid approximation based on Troy Sobotka's AgX color-management
  transform using the Rec.709 inset/outset matrices and 6th-order polynomial fit published
  by Benjamin Wrensch ("Minimal AgX Implementation",
  <https://iolite-engine.com/blog_posts/minimal_agx_implementation>,
  Copyright (c) 2023 Benjamin Wrensch / IOLITE, MIT License).

- **Pre-Integrated Skin SSS LUT, Grazing Fuzz, Screen-Space Indirect Bounce, Bokeh DoF, Edge-Aware Spatial AA, Luminance-Preserving Key Tint, and Footprint-Fading Triplanar Micro-Detail** (`crates/scrim-render/src/sss_lut.rs`, `crates/scrim-render/src/shader.wgsl`, `crates/scrim-render/src/post_fx.wgsl`):
  Clean-room Rust/WGSL ports adapted from `azakhary/humanoit`
  (<https://github.com/azakhary/humanoit>), Copyright (c) 2026 Avetis Zakharyan and
  Humanoit contributors, MIT License. Skin diffusion profile follows E. d'Eon et al.,
  "Advanced Techniques for Realistic Real-Time Skin Rendering" (*GPU Gems 3*, Ch. 14,
  2007) and E. Penner, "Pre-Integrated Skin Shading" (*SIGGRAPH*, 2011); distance
  roughness folding follows M. Toksvig (2005) and M. Olano & D. Baker (2010).

- **15-Tap Golden-Angle Depth-Buffer Contact AO, Canonical Basis-Aligned Skeleton Retargeter & Lever-Arm SDF Seating** (`crates/scrim-render/src/post_fx.wgsl`, `crates/scrim-anim/src/retarget/mod.rs`, `crates/scrim-anim/src/retarget/adapter.rs`, `crates/scrim-anim/src/retarget/fit.rs`):
  Clean-room WGSL and Rust ports adapted from `kevintngo/handcraft` (`preview/studio.js`,
  `retarget/adapter.js`, and `retarget/fit.js`, <https://github.com/kevintngo/handcraft>),
  Copyright (c) 2026 Kevin Ngo, MIT License.

- **Analytic Specular IBL `envBRDFApprox` & Deterministic TPDF Quantization Dither** (`crates/scrim-render/src/shader.wgsl`, `crates/scrim-render/src/post_fx.wgsl`):
  Clean-room WGSL ports adapted from `gokayfem/glsl-studies` (`fn-189` and `fn-282`,
  <https://github.com/gokayfem/glsl-studies>), Copyright (c) 2026 Gökay Aydoğan, MIT
  License. `envBRDFApprox` follows B. Karis, "Physically Based Shading on Mobile"
  (*SIGGRAPH Courses*, 2014).

- **Schur-Complement KKT Active-Set 4-Influence Skin Weight Compressor (`compress_best_four`) & Quantile Capsule Fitting (`fit_capsule_from_samples`)** (`crates/scrim-render-ir/src/mesh/skin.rs`, `crates/scrim-anim/src/retarget/fit.rs`):
  Clean-room deterministic Rust ports adapted from `bestFour` and quantile capsule-fitting patterns
  in `gokayfem/conceptual-smooth-rigging`
  (<https://github.com/gokayfem/conceptual-smooth-rigging>), Copyright (c) 2026 Gökay Aydoğan,
  MIT License.

- **Segment–Segment Closest Points & 3D Separating Axis Theorem (OBB/OBB)** (`crates/scrim-math/src/sdf.rs`, `crates/scrim-physics/src/geometry.rs`):
  Standard computational geometry formulations from Christer Ericson, *Real-Time Collision Detection*
  (Morgan Kaufmann, 2004, §5.1.9 and §4.4.1), implemented cleanly from published equations.

- **Sequential Impulse (Projected Gauss–Seidel) Contact Solver & Accelerated Positional Projection** (`crates/scrim-physics/src/solver.rs`):
  Iterative impulse accumulation and Baumgarte positional stabilization formulation published by
  Erin Catto ("Iterative Dynamics with Temporal Coherence", *GDC*, 2005), paired with Nesterov
  accelerated momentum (A. Beck & M. Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm
  for Linear Inverse Problems", *SIAM J. Imaging Sciences*, 2009) and gradient-scheme adaptive
  momentum restart (B. O'Donoghue & E. Candès, "Adaptive Restart for Accelerated Gradient
  Schemes", *Foundations of Computational Mathematics*, 2015), implemented cleanly from published
  equations.

- **Extended Position-Based Dynamics (XPBD) Compliance Formulation** (`crates/scrim-physics/src/constraints.rs`):
  Time-step-independent compliance (`α = compliance / h²`) and Rayleigh damping (`γ = compliance · damping / h`)
  velocity-level formulation published by Miles Macklin, Matthias Müller, and Nuttapong Chentanez
  ("XPBD: Position-Based Simulation of Compliant Constrained Dynamics", *Motion in Games*, 2016),
  implemented cleanly from published equations.

- **Point-to-Triangle Voronoi Closest Point** (`crates/scrim-nav/src/mesh.rs`):
  Standard 3D computational geometry algorithm from Christer Ericson, *Real-Time Collision Detection*
  (Morgan Kaufmann, 2004, §5.1.5), implemented cleanly from published equations.

- **A\* Graph Search & Lee–Preparata Deque Funnel String-Pulling** (`crates/scrim-nav/src/query.rs`):
  Standard shortest-path graph search (P. E. Hart, N. J. Nilsson, B. Raphael, *IEEE Trans. SSC*, 1968)
  and linear-time double-ended polygonal corridor funnel string-pulling (D. T. Lee & F. P. Preparata,
  *J. Algorithms*, 1984), implemented cleanly from first principles.

- **Exact Floating-Point Expansion Arithmetic (`TwoSum`, `Split`/`TwoProd`, `grow_expansion`, `compress`)** (`crates/scrim-nav/src/query.rs`):
  Error-free floating-point sum and product transformations from D. E. Knuth (*The Art of Computer
  Programming*, Vol. 2, 1969, Theorem B) and T. J. Dekker ("A Floating-Point Technique for Extending
  the Available Precision", *Numerische Mathematik*, 18(3):224–242, 1971), combined with exact
  non-overlapping expansion summation and compression from J. R. Shewchuk ("Adaptive Precision
  Floating-Point Arithmetic and Fast Robust Geometric Predicates", *Discrete & Computational
  Geometry*, 18(3):305–363, 1997), implemented cleanly from published equations without FMA or `unsafe`.

- **Multi-Layer Voxel Heightfield Navigation Mesh Generation & Sutherland–Hodgman Clipping** (`crates/scrim-nav/src/builder.rs`):
  Clean-room multi-layer open-span voxelization with Sutherland–Hodgman cell clipping (I. E. Sutherland
  & G. W. Hodgman, *Communications of the ACM*, 1974), radius erosion, and T-junction-free convex
  rectangle merging following published heightfield navigation mesh principles (M. Mononen, *Study:
  Navigation Mesh Generation*, 2009), implemented from scratch with zero copied code.

- **Analytical Two-Bone Inverse Kinematics & Quintic Smootherstep** (`crates/scrim-anim/src/ik.rs`, `crates/scrim-anim/src/clip.rs`):
  Standard trigonometric law-of-cosines two-bone IK with explicit pole plane and Ken Perlin's
  quintic C2 interpolation curve `6t^5 - 15t^4 + 10t^3` ("Improving Noise", *SIGGRAPH*, 2002),
  implemented cleanly from published equations.

- **ITU-R BS.1770-4 K-Weighting Filter Coefficients & Gated Loudness Measurement** (`crates/scrim-audio/src/mixer.rs`):
  Standard 48 kHz K-weighting biquad filter coefficients (Stage 1 pre-filter shelf and Stage 2
  RLB high-pass) and 400 ms sliding / 100 ms hop absolute (`-70 LUFS`) and relative (`-10 LU`)
  gating procedure from Recommendation ITU-R BS.1770-4 ("Algorithms to measure audio programme
  loudness and true-peak audio level", 2015), implemented cleanly from the published standard.

- **Multi-Contact Grasp Optimization & Ferrari–Canny Force-Closure Evaluation** (`crates/scrim-anim/src/retarget/contact.rs`, `crates/scrim-math/src/sdf.rs`):
  Clean-room deterministic Rust implementations of published formulations:
  asymmetric soft-pad seating depth & missing-contact asymmetry from P. Grady et al.,
  "ContactOpt: Optimizing Contact to Improve Grasps" (*CVPR*, 2021);
  coarse-to-fine SDF radius smoothing and leaky approach gradients from D. Turpin et al.,
  "Grasp'D: Differentiable Contact-Rich Grasp Synthesis for Multi-Fingered Hands" (*ECCV*, 2022);
  `L_2` wrench-space `ε` force-closure quality metric from C. Ferrari and J. Canny,
  "Planning Optimal Grasps" (*IEEE ICRA*, 1992); and linearly convergent Away-Step Frank–Wolfe
  minimum-norm-point feasibility from S. Lacoste-Julien and M. Jaggi, "On the Global Linear
  Convergence of Frank–Wolfe Optimization Variants" (*NeurIPS*, 2015). Zero third-party code or
  neural network weights were copied.

- **Viscoelastic Soft-Pad Contact Mechanics & 1D Hill Musculotendon Equilibrium** (`crates/scrim-anim/src/retarget/soft_pad.rs`):
  Clean-room deterministic Rust implementations of published biomechanical formulations:
  Hertz elastic contact and non-adhesive viscoelastic normal damping from K. H. Hunt and
  F. R. E. Crossley, "Coefficient of Restitution Interpreted as Damping in Vibroimpact"
  (*ASME Journal of Applied Mechanics*, 1975); soft-finger elliptic friction/spin limit surface
  from M. Ciocarlie, C. Lackner, and P. Allen, "Soft Finger Model with Adaptive Contact Geometry
  for Grasping and Manipulation Tasks" (*IEEE World Haptics*, 2007); and smooth `C^2` 1D
  Hill-type musculotendon equilibrium curves with parallel damping from M. Millard et al.,
  "Flexing Computational Muscle: Modeling and Simulation of Musculotendon Dynamics" (*ASME J.
  Biomech. Eng.*, 2013). Zero third-party code was copied.

- **Dual Quaternion Skinning & Simplified Capsule Crease Implicit Skinning** (`crates/scrim-render-ir/src/mesh/skin.rs`):
  Clean-room deterministic pure-`f64` Rust implementations of published skinning formulations:
  unit dual quaternion linear blending (DLB) with shortest-hemisphere antipodality alignment from
  L. Kavan, S. Collins, J. Žára, and C. O'Sullivan, "Geometric Skinning with Approximate Dual
  Quaternion Blending" (*ACM Transactions on Graphics*, 2008); and simplified closed-form scalar
  capsule crease clamping & rim bulge inspired by R. Vaillant et al., "Implicit Skinning: Real-Time
  Skin Deformation with Contact Modeling" (*ACM SIGGRAPH*, 2013). Zero third-party code was copied.

- **Stable Neo-Hookean Soft-Tissue FEM, Absolute Eigenvalue Filtering, L-BFGS & Lagged Smooth Coulomb Friction** (`crates/scrim-physics/src/soft_tissue.rs`):
  Clean-room deterministic pure-`f64` Rust implementations of published continuum mechanics and
  optimization formulations: rest-state Hooke-matched Stable Neo-Hookean elasticity and analytic
  9×9 Hessian eigensystems from B. Smith, F. De Goes, and T. Kim, "Stable Neo-Hookean Flesh
  Simulation" (*ACM TOG / SIGGRAPH*, 2018) and "Analytic Eigensystems for Isotropic Distortion
  Energies" (*ACM TOG*, 2019); parameter-free absolute-eigenvalue Projected Newton filtering from
  H. Chen, H.-T. D. Liu, D. I. W. Levin, C. Zheng, and A. Jacobson, "Stabler Neo-Hookean
  Simulation: Absolute Eigenvalue Filtering for Projected Newton" (*ACM SIGGRAPH*, 2024,
  <https://arxiv.org/abs/2406.05928>, CC BY 4.0); two-loop Limited-Memory BFGS from J. Nocedal,
  "Updating Quasi-Newton Matrices with Limited Storage" (*Mathematics of Computation*, 1980);
  stateless lagged regularized Coulomb friction inspired by M. Li et al., "Incremental Potential
  Contact" (*ACM TOG / SIGGRAPH*, 2020); Kuhn/Freudenthal 6-tetrahedron grid decomposition
  (H. W. Kuhn, 1960); and Voronoi point-to-triangle projection (C. Ericson, *Real-Time Collision
  Detection*, 2004, §5.1.5). Zero third-party code was copied.

- **glTF 2.0 / GLB Container, Accessor Decoding, Appendix C Cubic Splines, RFC 4648 Base64 & ITU-T T.81 JPEG Decoding** (`crates/scrim-gltf/src/`):
  Clean-room `#![forbid(unsafe_code)]`, `wasm32`-clean Rust implementation built directly from the
  published Khronos glTF 2.0 Specification (v2.0.1, §3.6.2, §3.11, §4.4, and Appendix C cubic
  Hermite spline equations, <https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html>),
  RFC 4648 Section 4 strict Base64 decoding, Shepperd's 1978 matrix-to-quaternion extraction,
  and (under the opt-in `jpeg` feature) pure-scalar integer ITU-T Recommendation T.81 / ISO/IEC
  10918-1 (1992) Huffman, Baseline/Extended Sequential (`SOF0`/`SOF1`), Progressive (`SOF2`), and
  8×8 separable fixed-point IDCT decoding with ITU-R BT.601 / ITU-T T.871 JFIF full-range YCbCr
  conversion and centered 3:1/1:3 triangle chroma upsampling. Zero third-party glTF or JPEG parser
  code was copied.

- **Per-Frame Active-Path Rendering Telemetry & 8-Connected `largest_diff_region` Metric** (`crates/scrim-render/src/renderer.rs`, `crates/scrim-render/src/image.rs`, `crates/scrim-render/src/cli.rs`):
  Clean-room pure-Rust design concepts adapted from `georgevibing/raysynapse`
  (`docs/agent-json.md` `"rendering"` block and `docs/engineering/motion-review.md`
  `worstContiguousRegion` / `--max-contiguous-pixels`,
  <https://github.com/georgevibing/raysynapse>, commit
  `c28623ab58b2402c139b2c2873ba525537c9f0d1`), Copyright (c) 2026 georgevibing and
  contributors, MIT License. Zero third-party code was copied.

- **Cubic $C^2$ Polynomial Smooth Minimum (`smin_cubic_f64`, `SdfNode::SmoothUnion`, `SdfNode::SmoothSubtract`)** (`crates/scrim-math/src/sdf.rs`):
  Clean-room deterministic `f64` implementation with analytic gradient and Hessian of
  Inigo Quilez's cubic polynomial smooth minimum (<https://iquilezles.org/articles/smin/>,
  MIT License), surfaced during architectural evaluation of `EddizEge/nobody`
  (`src/yontu/sdf.ts`, <https://github.com/EddizEge/nobody>, Copyright (c) 2026 Ediz Ege
  Mercan, MIT License). Zero third-party code or measured portrait tables were copied.

- **Jimenez 13-Tap Checkerboard Downsample (Bloom & Planar Reflection Filter Mips), 3×3 Tent Upsample & Variance-Matched Small-CoC DoF Fallback** (`crates/scrim-render/src/post_fx.wgsl`, `crates/scrim-render/src/planar_blur.wgsl`):
  Clean-room WGSL implementation of Jorge Jimenez, "Next Generation Post Processing in Call of Duty:
  Advanced Warfare" (*ACM SIGGRAPH Advances in Real-Time Rendering*, 2014), with shader structure
  and variance-matched `3×3` sub-pixel Circle-of-Confusion fallback identified during architectural
  audit of `EddizEge/nobody` (`src/cizici/parla.wgsl` and `src/cizici/odak.wgsl`,
  <https://github.com/EddizEge/nobody>), Copyright (c) 2026 EddizEge, MIT License. Zero third-party
  code or measured tables were copied.

- **Linearly Transformed Cosines (LTC) Rectangular Area Lights, Spherical-Polygon Edge Integral, Duff Orthonormal Basis & Unrolled Horizon Clipping** (`crates/scrim-render/src/ltc_lut.rs`, `crates/scrim-render/src/shader.wgsl`, `crates/scrim-render/src/renderer/area_light.rs`):
  Clean-room Rust/WGSL implementation of Eric Heitz, Jonathan Dupuy, Stephen Hill, and David Neubelt,
  "Real-Time Polygonal-Light Shading with Linearly Transformed Cosines" (*ACM SIGGRAPH*, 2016)
  and `selfshadow/ltc_code` (<https://github.com/selfshadow/ltc_code>, BSD-3-Clause License;
  full notice below), evaluating the spherical-polygon edge integral via a branchless half-angle
  cross product paired with Hill & Heitz's cubic rational fit;
  branchless orthonormal basis from T. Duff et al., "Building an Orthonormal Basis, Revisited"
  (*Journal of Computer Graphics Techniques*, 2017); and unrolled array-free 16-case horizon-clip
  structure noted during architectural audit of `EddizEge/nobody` (`src/cizici/{temel.wgsl,ltc.ts}`,
  <https://github.com/EddizEge/nobody>, Copyright (c) 2026 EddizEge, MIT License). The `64×128`
  GGX LTC lookup table is generated deterministically at startup from a clean-room 9×9 bivariate
  Chebyshev basis fitted directly to the published isotropic GGX BRDF; zero external LUT binaries
  or portrait tables were copied.

  > **BSD-3-Clause Notice (`selfshadow/ltc_code`)**:
  > Copyright (c) 2017, Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt.
  > All rights reserved.
  > Redistribution and use in source and binary forms, with or without modification, are permitted
  > provided that the following conditions are met: (1) Redistributions of source code must retain
  > the above copyright notice, this list of conditions and the following disclaimer.
  > (2) Redistributions in binary form must reproduce the above copyright notice, this list of
  > conditions and the following disclaimer in the documentation and/or other materials provided
  > with the distribution. (3) Neither the name of the copyright holder nor the names of its
  > contributors may be used to endorse or promote products derived from this software without
  > specific prior written permission.
  > THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR
  > IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND
  > FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
  > CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
  > CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
  > LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
  > LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
  > ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
  > DAMAGE.

- **Octahedral Environment Mapping, GGX Filtered Importance Sampling Prefilter & Box-Projected Parallax Correction** (`crates/scrim-render-ir/src/ir/reflection_probe.rs`, `crates/scrim-render/src/shader.wgsl`):
  Clean-room deterministic Rust and WGSL implementations from published graphics equations:
  `+Y`-up octahedral unit-vector encoding/decoding and border wrapping from Z. H. Cigolle,
  S. Donow, D. Evangelakos, M. Mara, M. McGuire, and Q. Meyer, "A Survey of Efficient
  Representations for Independent Unit Vectors" (*Journal of Computer Graphics Techniques*,
  Vol. 3, No. 2, 2014); isotropic split-sum GGX environment prefiltering with Hammersley
  filtered importance sampling from B. Karis, "Real Shading in Unreal Engine 4" (*ACM SIGGRAPH
  Courses*, 2013) and J. Křivánek & M. Colbert, "Real-time Shading with Filtered Importance
  Sampling" (*Eurographics Symposium on Rendering*, 2008); and AABB parallax-corrected
  cubemap reflection ray intersection from S. Lagarde, "Image-Based Lighting Approaches and
  Parallax-Corrected Cubemap" (*ACM SIGGRAPH Talks*, 2012). Zero third-party code or probe
  assets were copied.

## Workflow Skills Inspired by Published Techniques

- **PhotoSkin Image-Guided Multi-State Material Authoring Workflow** (`skills/scrim-photoskin/SKILL.md`):
  Model-agnostic Scrim surface-authoring workflow skill inspired by Ediz Ege Mercan,
  "PhotoSkin: from picture to code" (<https://lab.edizegemercan.com/posts/photoskin/>) and
  `EddizEge/photoskin` (<https://github.com/EddizEge/photoskin>), Copyright (c) 2026 Ediz Ege
  Mercan, MIT License. Zero third-party code, weights, or assets were copied.

- **SceneAnything Observation-Grounded Reconstruction, Visibility-Based LOD & Blind Visual Judging Protocol** (`skills/scrim-photoskin/SKILL.md`):
  Workflow protocol concepts (camera-grounded visual iteration, visibility- and fit-based LOD
  with explicit `inferred` tagging for unobserved regions, programmatic checks, and independent
  blind visual comparisons) adapted from Bowen Xue, Saeed Hadadan, Fabrice Rousselle, Zahra
  Montazeri, Ravi Ramamoorthi, and Milos Hasan, "SceneAnything: Agentic Reconstruction of
  Large-Scale Mesh Scenes from a Single Video" (arXiv:2611.25340, Nov 2026,
  <https://arxiv.org/abs/2611.25340>). Zero third-party code, prompts, or assets were copied.

## Optional Browser Example Dependencies (Not Linked into Rust Core)

- **Three.js `0.174.0`** (`examples/web-three/index.html`, `examples/web-three/fetch-three.sh`):
  Optional client-side WebGL renderer (`three.module.min.js`, `three.core.min.js`, and
  `examples/jsm/controls/OrbitControls.js`) loaded via browser ES import map (or optionally
  vendored into gitignored `examples/web-three/vendor/` with SHA-256 verification).
  Copyright © 2010–2025 three.js authors, MIT License (<https://github.com/mrdoob/three.js>).


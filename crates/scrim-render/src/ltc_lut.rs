//! Deterministic CPU generator for the GGX Linearly Transformed Cosines (LTC)
//! lookup table (`64 × 128` `Rgba16Float`, `65_536` bytes — two stacked `64 × 64` bands).
//!
//! - **Band 0 (`y in 0..64`)**: Normalized inverse LTC matrix `M^-1` entries
//!   `[m00, m02, m20, m22]` (with `m11 = 1.0`, `m01 = m10 = m12 = m21 = 0.0`).
//! - **Band 1 (`y in 64..128`)**: Directional GGX specular albedo and Schlick Fresnel
//!   weights `[norm, fresnel, 0.0, 1.0]` such that `F0 * norm + (1 - F0) * fresnel`
//!   gives the integrated GGX reflectance over the upper hemisphere.
//!
//! Uses only unfused scalar IEEE-754 polynomial arithmetic (`scrim_math::dmath`) and
//! [`crate::sss_lut::f32_to_f16_bits`] with zero libm transcendental calls so generated
//! bytes are bit-identical across `x86_64`, `arm64`, `macos`, `windows`, `wasm32`,
//! `dev`, and `release`.
//!
//! Mathematical formulation follows E. Heitz, J. Dupuy, S. Hill, and D. Neubelt,
//! *"Real-Time Polygonal-Light Shading with Linearly Transformed Cosines"*
//! (*ACM SIGGRAPH*, 2016; reference BSD-3-Clause notice in `THIRD_PARTY.md`).
//! The bivariate 9×9 Chebyshev coefficients below were fitted cleanly from first
//! principles against the published isotropic GGX microfacet BRDF (`alpha = roughness^2`)
//! with height-correlated Smith `G2` masking-shadowing.

use crate::sss_lut::f32_to_f16_bits;
use scrim_math::{dmath, hash::Fnv1a64};

/// Width of the LTC LUT (`u = clamp((roughness - 0.04) / 0.96, 0, 1)`).
pub const LTC_LUT_WIDTH: u32 = 64;
/// Height of each `64 × 64` parameter band (`v = sqrt(1 - clamp(N·V, 0, 1))`).
pub const LTC_LUT_BAND_HEIGHT: u32 = 64;
/// Total texture height (`2 × 64 = 128`: band 0 = `M^-1`, band 1 = `[norm, fresnel, 0, 1]`).
pub const LTC_LUT_HEIGHT: u32 = LTC_LUT_BAND_HEIGHT * 2;
/// Exact byte length of [`build_ltc_lut_rgba16f`] (`64 * 128 * 4 * 2 = 65_536`).
pub const LTC_LUT_BYTES: usize = (LTC_LUT_WIDTH as usize) * (LTC_LUT_HEIGHT as usize) * 8;

const CHEB_DEG: usize = 9;

// Clean-room 9x9 bivariate Chebyshev polynomial coefficients fitted against isotropic GGX
// (alpha = r^2, r in [0.04, 1.0]) with height-correlated Smith G2 masking-shadowing.
// Row index = Chebyshev order in v = sqrt(1 - N·V); column index = order in u = (r - 0.04)/0.96.
#[allow(clippy::excessive_precision)]
const CHEB_M00: [[f32; CHEB_DEG]; CHEB_DEG] = [
    [
        0.6952195_f32,
        0.2522390_f32,
        0.0830364_f32,
        -0.0109501_f32,
        -0.0179759_f32,
        -0.0042230_f32,
        0.0008507_f32,
        0.0015632_f32,
        0.0008871_f32,
    ],
    [
        -0.3638692_f32,
        0.2941956_f32,
        0.1026831_f32,
        -0.0068935_f32,
        -0.0207900_f32,
        -0.0081450_f32,
        -0.0002875_f32,
        0.0027133_f32,
        0.0014640_f32,
    ],
    [
        -0.0273820_f32,
        0.0106583_f32,
        0.0145508_f32,
        0.0099370_f32,
        -0.0012443_f32,
        -0.0061051_f32,
        -0.0019447_f32,
        0.0014746_f32,
        0.0006538_f32,
    ],
    [
        0.0355384_f32,
        -0.0356573_f32,
        -0.0041932_f32,
        0.0072279_f32,
        0.0008547_f32,
        -0.0029480_f32,
        -0.0008289_f32,
        0.0001485_f32,
        0.0000521_f32,
    ],
    [
        0.0032803_f32,
        -0.0041603_f32,
        0.0022901_f32,
        0.0015828_f32,
        -0.0015826_f32,
        -0.0010798_f32,
        0.0000919_f32,
        -0.0002892_f32,
        -0.0000306_f32,
    ],
    [
        -0.0009931_f32,
        0.0001993_f32,
        0.0021612_f32,
        0.0003628_f32,
        -0.0010730_f32,
        -0.0001662_f32,
        0.0000840_f32,
        -0.0004068_f32,
        -0.0001036_f32,
    ],
    [
        -0.0005146_f32,
        0.0000620_f32,
        0.0008805_f32,
        0.0000904_f32,
        -0.0001183_f32,
        0.0002190_f32,
        -0.0002346_f32,
        -0.0003950_f32,
        0.0000930_f32,
    ],
    [
        -0.0004257_f32,
        -0.0001641_f32,
        0.0004720_f32,
        0.0002562_f32,
        0.0001770_f32,
        0.0000129_f32,
        -0.0002925_f32,
        -0.0000564_f32,
        0.0001619_f32,
    ],
    [
        -0.0004642_f32,
        -0.0003226_f32,
        0.0004479_f32,
        0.0003865_f32,
        0.0001375_f32,
        -0.0000318_f32,
        -0.0000912_f32,
        0.0000234_f32,
        -0.0000776_f32,
    ],
];

// Factored by v = sqrt(1 - N·V) so m02 == 0.0 identically at normal incidence (N·V == 1).
#[allow(clippy::excessive_precision)]
const CHEB_M02: [[f32; CHEB_DEG]; CHEB_DEG] = [
    [
        0.6291243_f32,
        -0.3809724_f32,
        -0.2093887_f32,
        -0.0430386_f32,
        0.0232925_f32,
        0.0025028_f32,
        -0.0030903_f32,
        0.0066399_f32,
        0.0021999_f32,
    ],
    [
        -0.4558683_f32,
        0.3877701_f32,
        0.1045599_f32,
        -0.0163910_f32,
        -0.0363770_f32,
        -0.0166389_f32,
        0.0081733_f32,
        0.0101270_f32,
        -0.0027833_f32,
    ],
    [
        -0.0739618_f32,
        0.0849311_f32,
        0.0377482_f32,
        0.0003118_f32,
        -0.0013567_f32,
        -0.0061858_f32,
        0.0043474_f32,
        0.0035709_f32,
        -0.0029028_f32,
    ],
    [
        0.0138337_f32,
        -0.0192473_f32,
        -0.0150491_f32,
        0.0080155_f32,
        -0.0012075_f32,
        -0.0022342_f32,
        0.0001686_f32,
        -0.0032033_f32,
        0.0009319_f32,
    ],
    [
        0.0110216_f32,
        0.0067220_f32,
        0.0183923_f32,
        0.0005820_f32,
        -0.0002670_f32,
        -0.0003025_f32,
        0.0034386_f32,
        -0.0008067_f32,
        -0.0015476_f32,
    ],
    [
        -0.0013273_f32,
        -0.0020833_f32,
        -0.0067935_f32,
        0.0008906_f32,
        -0.0020299_f32,
        0.0017001_f32,
        -0.0009295_f32,
        -0.0044772_f32,
        0.0016972_f32,
    ],
    [
        0.0055755_f32,
        0.0067156_f32,
        0.0130023_f32,
        -0.0016927_f32,
        -0.0001164_f32,
        0.0002772_f32,
        0.0017791_f32,
        0.0009722_f32,
        -0.0004737_f32,
    ],
    [
        -0.0005983_f32,
        -0.0009105_f32,
        -0.0041263_f32,
        0.0002194_f32,
        0.0001260_f32,
        0.0004097_f32,
        -0.0017712_f32,
        -0.0013594_f32,
        0.0020156_f32,
    ],
    [
        0.0022508_f32,
        0.0028079_f32,
        0.0060918_f32,
        -0.0003486_f32,
        0.0003469_f32,
        -0.0003156_f32,
        0.0004455_f32,
        0.0008608_f32,
        -0.0002890_f32,
    ],
];

// Factored by v = sqrt(1 - N·V) so m20 == 0.0 identically at normal incidence (N·V == 1).
#[allow(clippy::excessive_precision)]
const CHEB_M20: [[f32; CHEB_DEG]; CHEB_DEG] = [
    [
        -0.1212686_f32,
        -0.0284913_f32,
        0.1306359_f32,
        0.0044344_f32,
        -0.0390600_f32,
        0.0108362_f32,
        0.0152592_f32,
        -0.0079267_f32,
        -0.0093868_f32,
    ],
    [
        0.0866233_f32,
        0.0014061_f32,
        -0.1204987_f32,
        0.0022031_f32,
        0.0508308_f32,
        0.0069782_f32,
        -0.0167543_f32,
        -0.0051359_f32,
        0.0116721_f32,
    ],
    [
        -0.0101178_f32,
        -0.0324198_f32,
        -0.0208508_f32,
        0.0024039_f32,
        -0.0038826_f32,
        -0.0109298_f32,
        0.0017650_f32,
        0.0074913_f32,
        -0.0027724_f32,
    ],
    [
        -0.0035632_f32,
        0.0046022_f32,
        0.0112754_f32,
        -0.0001015_f32,
        -0.0010424_f32,
        0.0072152_f32,
        0.0043563_f32,
        -0.0033316_f32,
        -0.0021980_f32,
    ],
    [
        -0.0115105_f32,
        -0.0216608_f32,
        -0.0155242_f32,
        -0.0041507_f32,
        0.0013614_f32,
        -0.0022268_f32,
        -0.0033775_f32,
        0.0008845_f32,
        0.0016288_f32,
    ],
    [
        0.0006447_f32,
        0.0030999_f32,
        0.0042310_f32,
        0.0005330_f32,
        -0.0000016_f32,
        0.0027827_f32,
        0.0033789_f32,
        0.0015036_f32,
        -0.0009797_f32,
    ],
    [
        -0.0071084_f32,
        -0.0141223_f32,
        -0.0111884_f32,
        -0.0021573_f32,
        0.0020907_f32,
        -0.0011967_f32,
        -0.0037255_f32,
        -0.0016314_f32,
        0.0015643_f32,
    ],
    [
        -0.0001684_f32,
        0.0017202_f32,
        0.0038537_f32,
        0.0000450_f32,
        -0.0014266_f32,
        0.0016122_f32,
        0.0032443_f32,
        0.0005787_f32,
        -0.0023111_f32,
    ],
    [
        -0.0027911_f32,
        -0.0060753_f32,
        -0.0053926_f32,
        -0.0013862_f32,
        0.0006489_f32,
        -0.0007915_f32,
        -0.0015870_f32,
        -0.0002221_f32,
        0.0008567_f32,
    ],
];

#[allow(clippy::excessive_precision)]
const CHEB_M22: [[f32; CHEB_DEG]; CHEB_DEG] = [
    [
        0.5132957_f32,
        0.6613350_f32,
        0.1174480_f32,
        -0.0531118_f32,
        -0.0186540_f32,
        0.0093980_f32,
        0.0022061_f32,
        -0.0057125_f32,
        0.0012968_f32,
    ],
    [
        -0.0295644_f32,
        0.0596940_f32,
        0.1232451_f32,
        0.0230192_f32,
        -0.0164805_f32,
        0.0011920_f32,
        -0.0015611_f32,
        -0.0053358_f32,
        0.0038654_f32,
    ],
    [
        0.0115336_f32,
        0.0312014_f32,
        0.0335532_f32,
        0.0182412_f32,
        0.0006008_f32,
        -0.0064736_f32,
        -0.0037246_f32,
        0.0015116_f32,
        0.0029361_f32,
    ],
    [
        0.0118503_f32,
        0.0144187_f32,
        0.0098714_f32,
        0.0110956_f32,
        0.0010286_f32,
        -0.0057828_f32,
        -0.0011736_f32,
        0.0025329_f32,
        0.0004699_f32,
    ],
    [
        0.0032600_f32,
        0.0073444_f32,
        0.0086714_f32,
        0.0054345_f32,
        -0.0005386_f32,
        -0.0023355_f32,
        0.0000097_f32,
        0.0010786_f32,
        -0.0001028_f32,
    ],
    [
        0.0013119_f32,
        0.0032823_f32,
        0.0038981_f32,
        0.0027140_f32,
        0.0005380_f32,
        -0.0006330_f32,
        -0.0003321_f32,
        0.0002559_f32,
        0.0001661_f32,
    ],
    [
        0.0002600_f32,
        0.0011193_f32,
        0.0018280_f32,
        0.0014844_f32,
        0.0006123_f32,
        0.0000769_f32,
        -0.0001634_f32,
        -0.0002924_f32,
        -0.0001049_f32,
    ],
    [
        -0.0003753_f32,
        0.0000901_f32,
        0.0011582_f32,
        0.0008471_f32,
        0.0002421_f32,
        0.0002124_f32,
        0.0001093_f32,
        -0.0003296_f32,
        -0.0003060_f32,
    ],
    [
        -0.0004830_f32,
        -0.0004227_f32,
        0.0004342_f32,
        0.0005720_f32,
        0.0002637_f32,
        0.0000634_f32,
        -0.0000251_f32,
        -0.0001235_f32,
        -0.0001062_f32,
    ],
];

#[allow(clippy::excessive_precision)]
const CHEB_NORM: [[f32; CHEB_DEG]; CHEB_DEG] = [
    [
        0.7990229_f32,
        -0.2705980_f32,
        -0.0736269_f32,
        0.0066792_f32,
        0.0097157_f32,
        0.0015410_f32,
        -0.0021416_f32,
        0.0000056_f32,
        0.0003481_f32,
    ],
    [
        0.0702917_f32,
        0.1405596_f32,
        0.0655370_f32,
        -0.0117112_f32,
        -0.0128448_f32,
        0.0022595_f32,
        0.0000196_f32,
        0.0008479_f32,
        -0.0001586_f32,
    ],
    [
        0.0415172_f32,
        0.0752995_f32,
        0.0197123_f32,
        -0.0113865_f32,
        0.0002975_f32,
        0.0039308_f32,
        -0.0021689_f32,
        0.0000658_f32,
        0.0003512_f32,
    ],
    [
        0.0213689_f32,
        0.0337511_f32,
        -0.0005574_f32,
        -0.0038643_f32,
        0.0043998_f32,
        0.0008254_f32,
        -0.0020251_f32,
        0.0006062_f32,
        0.0001787_f32,
    ],
    [
        0.0110417_f32,
        0.0152422_f32,
        -0.0032961_f32,
        0.0024993_f32,
        0.0027120_f32,
        -0.0023639_f32,
        -0.0002486_f32,
        0.0012285_f32,
        -0.0006635_f32,
    ],
    [
        0.0056198_f32,
        0.0063162_f32,
        -0.0031443_f32,
        0.0051362_f32,
        0.0002411_f32,
        -0.0028288_f32,
        0.0012035_f32,
        0.0007093_f32,
        -0.0007690_f32,
    ],
    [
        0.0028310_f32,
        0.0022061_f32,
        -0.0024123_f32,
        0.0053197_f32,
        -0.0012561_f32,
        -0.0020094_f32,
        0.0017266_f32,
        -0.0001897_f32,
        -0.0004355_f32,
    ],
    [
        0.0013183_f32,
        0.0004288_f32,
        -0.0017060_f32,
        0.0041300_f32,
        -0.0015616_f32,
        -0.0009289_f32,
        0.0013821_f32,
        -0.0007415_f32,
        0.0000452_f32,
    ],
    [
        0.0005947_f32,
        -0.0003631_f32,
        -0.0013499_f32,
        0.0031110_f32,
        -0.0015859_f32,
        -0.0000766_f32,
        0.0010204_f32,
        -0.0011253_f32,
        0.0003639_f32,
    ],
];

#[allow(clippy::excessive_precision)]
const CHEB_FRES: [[f32; CHEB_DEG]; CHEB_DEG] = [
    [
        0.0693748_f32,
        -0.0848073_f32,
        0.0254867_f32,
        0.0009721_f32,
        -0.0049713_f32,
        0.0026808_f32,
        -0.0007976_f32,
        0.0000692_f32,
        0.0001257_f32,
    ],
    [
        0.1234891_f32,
        -0.1526502_f32,
        0.0480311_f32,
        0.0005028_f32,
        -0.0088343_f32,
        0.0050346_f32,
        -0.0015636_f32,
        0.0001629_f32,
        0.0002061_f32,
    ],
    [
        0.0873085_f32,
        -0.1112470_f32,
        0.0400479_f32,
        -0.0030260_f32,
        -0.0060186_f32,
        0.0044611_f32,
        -0.0018130_f32,
        0.0003890_f32,
        0.0001347_f32,
    ],
    [
        0.0478770_f32,
        -0.0630989_f32,
        0.0277628_f32,
        -0.0058969_f32,
        -0.0021751_f32,
        0.0030153_f32,
        -0.0017418_f32,
        0.0006051_f32,
        -0.0000359_f32,
    ],
    [
        0.0192980_f32,
        -0.0260793_f32,
        0.0154663_f32,
        -0.0065341_f32,
        0.0009578_f32,
        0.0013506_f32,
        -0.0014699_f32,
        0.0008026_f32,
        -0.0002260_f32,
    ],
    [
        0.0041835_f32,
        -0.0051490_f32,
        0.0060412_f32,
        -0.0049541_f32,
        0.0025304_f32,
        -0.0002758_f32,
        -0.0007423_f32,
        0.0007347_f32,
        -0.0004047_f32,
    ],
    [
        -0.0011563_f32,
        0.0026651_f32,
        0.0008703_f32,
        -0.0026599_f32,
        0.0024941_f32,
        -0.0011599_f32,
        0.0000011_f32,
        0.0004549_f32,
        -0.0004516_f32,
    ],
    [
        -0.0018424_f32,
        0.0036365_f32,
        -0.0009922_f32,
        -0.0008793_f32,
        0.0016492_f32,
        -0.0012453_f32,
        0.0004419_f32,
        0.0001281_f32,
        -0.0003551_f32,
    ],
    [
        -0.0013939_f32,
        0.0028780_f32,
        -0.0014376_f32,
        0.0001610_f32,
        0.0008250_f32,
        -0.0010464_f32,
        0.0006834_f32,
        -0.0001759_f32,
        -0.0002004_f32,
    ],
];

fn cheb_basis(x: f32) -> [f32; CHEB_DEG] {
    let mut t = [0.0_f32; CHEB_DEG];
    t[0] = 1.0;
    t[1] = x;
    let two_x = 2.0 * x;
    let mut k = 2;
    while k < CHEB_DEG {
        t[k] = two_x * t[k - 1] - t[k - 2];
        k += 1;
    }
    t
}

fn eval_cheb_2d(
    coeffs: &[[f32; CHEB_DEG]; CHEB_DEG],
    tx: &[f32; CHEB_DEG],
    ty: &[f32; CHEB_DEG],
) -> f32 {
    let mut sum = 0.0_f32;
    for (ky, row) in coeffs.iter().enumerate() {
        let mut row_sum = 0.0_f32;
        for (kx, &c) in row.iter().enumerate() {
            row_sum += c * tx[kx];
        }
        sum += row_sum * ty[ky];
    }
    sum
}

/// Evaluates normalized `M^-1 = [m00, m02, m20, m22]` (`m11 = 1.0`) and `[norm, fresnel]`
/// directly at LUT coordinates `(u, v) in [0, 1]^2`:
/// - `u = clamp((roughness - 0.04) / 0.96, 0.0, 1.0)`
/// - `v = sqrt(clamp(1.0 - n_dot_v, 0.0, 1.0))`
///
/// Enforces physical invariants across the entire domain:
/// - `m00 >= 1e-4`, `m22 >= 1e-4`, `m02 >= 0.0`, `m20 <= 0.0` (so `det(M^-1) = m00*m22 - m02*m20 > 0`)
/// - `m02 == 0.0` and `m20 == 0.0` at `v == 0.0` (exact azimuthal symmetry at normal incidence)
/// - `0.0 <= fresnel <= norm <= 1.0` (strict GGX energy conservation)
#[must_use]
pub fn eval_ltc_uv(u: f32, v: f32) -> ([f32; 4], [f32; 2]) {
    let uc = dmath::clamp(u, 0.0, 1.0);
    let vc = dmath::clamp(v, 0.0, 1.0);
    let tx = cheb_basis(2.0 * uc - 1.0);
    let ty = cheb_basis(2.0 * vc - 1.0);

    let m00 = dmath::max(eval_cheb_2d(&CHEB_M00, &tx, &ty), 1e-4);
    let m02_raw = eval_cheb_2d(&CHEB_M02, &tx, &ty) * vc;
    let m20_raw = eval_cheb_2d(&CHEB_M20, &tx, &ty) * vc;
    let m02 = dmath::max(m02_raw, 0.0);
    let m20 = dmath::min(m20_raw, 0.0);
    let m22 = dmath::max(eval_cheb_2d(&CHEB_M22, &tx, &ty), 1e-4);

    let norm = dmath::clamp(eval_cheb_2d(&CHEB_NORM, &tx, &ty), 0.0, 1.0);
    let fresnel = dmath::clamp(eval_cheb_2d(&CHEB_FRES, &tx, &ty), 0.0, norm);

    // Canonicalize signed zero so encoded f16 bits are strictly +0.0.
    let canon = |x: f32| if x == 0.0 { 0.0 } else { x };
    (
        [canon(m00), canon(m02), canon(m20), canon(m22)],
        [canon(norm), canon(fresnel)],
    )
}

/// Evaluates normalized `M^-1` and `[norm, fresnel]` for a given perceptual `roughness`
/// (`[0.04, 1.0]`) and cosine viewing angle `n_dot_v` (`[0.0, 1.0]`).
#[must_use]
pub fn eval_ltc_params(roughness: f32, n_dot_v: f32) -> ([f32; 4], [f32; 2]) {
    let u = dmath::clamp((roughness - 0.04) / 0.96, 0.0, 1.0);
    let one_minus_ndv = dmath::clamp(1.0 - dmath::clamp(n_dot_v, 0.0, 1.0), 0.0, 1.0);
    let v = one_minus_ndv.sqrt();
    eval_ltc_uv(u, v)
}

/// Builds the full `64 × 128` `Rgba16Float` GGX LTC LUT (`65_536` bytes, little-endian).
///
/// - Rows `0..64` (band 0): `[m00, m02, m20, m22]`
/// - Rows `64..128` (band 1): `[norm, fresnel, 0.0, 1.0]`
#[must_use]
pub fn build_ltc_lut_rgba16f() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(LTC_LUT_BYTES);
    let denom = (LTC_LUT_WIDTH - 1) as f32;
    let one_f16 = f32_to_f16_bits(1.0).to_le_bytes();
    let zero_f16 = 0u16.to_le_bytes();

    // Band 0 (rows 0..64): normalized M^-1 [m00, m02, m20, m22]
    for y in 0..LTC_LUT_BAND_HEIGHT {
        let v = (y as f32) / denom;
        for x in 0..LTC_LUT_WIDTH {
            let u = (x as f32) / denom;
            let ([m00, m02, m20, m22], _) = eval_ltc_uv(u, v);
            bytes.extend_from_slice(&f32_to_f16_bits(m00).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16_bits(m02).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16_bits(m20).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16_bits(m22).to_le_bytes());
        }
    }

    // Band 1 (rows 64..128): [norm, fresnel, 0.0, 1.0]
    for y in 0..LTC_LUT_BAND_HEIGHT {
        let v = (y as f32) / denom;
        for x in 0..LTC_LUT_WIDTH {
            let u = (x as f32) / denom;
            let (_, [norm, fresnel]) = eval_ltc_uv(u, v);
            bytes.extend_from_slice(&f32_to_f16_bits(norm).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16_bits(fresnel).to_le_bytes());
            bytes.extend_from_slice(&zero_f16);
            bytes.extend_from_slice(&one_f16);
        }
    }

    debug_assert_eq!(bytes.len(), LTC_LUT_BYTES);
    bytes
}

/// Canonical 64-bit FNV-1a hex digest of [`build_ltc_lut_rgba16f`] for cross-architecture parity checks.
#[must_use]
pub fn ltc_lut_hash() -> String {
    let bytes = build_ltc_lut_rgba16f();
    let mut h = Fnv1a64::new();
    h.write_str("scrim-ltc-lut-v1");
    h.write_bytes(&bytes);
    format!("{:016x}", h.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ltc_lut_invariants_determinism_and_physical_bounds() {
        let denom = (LTC_LUT_WIDTH - 1) as f32;
        for y in 0..LTC_LUT_BAND_HEIGHT {
            let v = (y as f32) / denom;
            for x in 0..LTC_LUT_WIDTH {
                let u = (x as f32) / denom;
                let ([m00, m02, m20, m22], [norm, fres]) = eval_ltc_uv(u, v);
                assert!(
                    m00.is_finite() && m00 >= 1e-4,
                    "bad m00 at ({x},{y}): {m00}"
                );
                assert!(
                    m22.is_finite() && m22 >= 1e-4,
                    "bad m22 at ({x},{y}): {m22}"
                );
                assert!(m02.is_finite() && m02 >= 0.0, "bad m02 at ({x},{y}): {m02}");
                assert!(m20.is_finite() && m20 <= 0.0, "bad m20 at ({x},{y}): {m20}");
                let det = f64::from(m00) * f64::from(m22) - f64::from(m02) * f64::from(m20);
                assert!(det > 0.0, "non-positive det(M^-1)={det} at ({x},{y})");
                if y == 0 {
                    assert_eq!(m02, 0.0, "normal incidence must have m02 == 0");
                    assert_eq!(m20, 0.0, "normal incidence must have m20 == 0");
                }
                assert!(
                    norm.is_finite() && (0.0..=1.0).contains(&norm),
                    "bad norm at ({x},{y}): {norm}"
                );
                assert!(
                    fres.is_finite() && (0.0..=norm).contains(&fres),
                    "bad fresnel at ({x},{y}): fres={fres} norm={norm}"
                );
            }
        }

        // Physical anchor checks: mirror normal incidence norm ~= 1, rough normal incidence ~= 1 - ln(2) ~= 0.307,
        // and grazing Fresnel strongly lifts toward norm.
        let ([m00_mirror, _, _, m22_mirror], [norm_mirror, fres_mirror]) =
            eval_ltc_params(0.04, 1.0);
        assert!(norm_mirror > 0.98, "mirror norm={norm_mirror}");
        assert!(fres_mirror < 0.02, "normal incidence fresnel={fres_mirror}");
        assert!(
            m00_mirror > 0.9 && m22_mirror < 0.05,
            "mirror M^-1 must compress Z relative to X/Y: m00={m00_mirror} m22={m22_mirror}"
        );

        let ([_, _, _, m22_rough], [norm_rough, _]) = eval_ltc_params(1.0, 1.0);
        assert!(
            (norm_rough - 0.307).abs() < 0.025,
            "rough GGX normal albedo must match 1 - ln(2) ~= 0.307, got {norm_rough}"
        );
        assert!(
            m22_rough > 0.9,
            "rough M^-1 must approach isotropic: m22={m22_rough}"
        );

        let (_, [norm_graze, fres_graze]) = eval_ltc_params(0.2, 0.05);
        assert!(
            fres_graze > 0.45 && fres_graze <= norm_graze,
            "grazing Fresnel must rise sharply: norm={norm_graze} fres={fres_graze}"
        );

        // Byte layout and bit-exact cross-architecture canonical digest pin.
        let bytes = build_ltc_lut_rgba16f();
        assert_eq!(bytes.len(), LTC_LUT_BYTES);
        assert_eq!(bytes.len(), 65_536);
        assert_eq!(ltc_lut_hash(), "a64d4bb61a14df8a");
    }
}

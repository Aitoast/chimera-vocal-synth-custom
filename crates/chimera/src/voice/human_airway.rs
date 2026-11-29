//! Human airway: lungs → trachea → glottis → pharynx ─┬─ oral → lips
//!                                                    └─ velum port → nasal (+maxillary sinus) → nostrils
//! plus piriform fossae (closed side branch above the epilarynx).
//! Applies HumanArtic configurations (geometry → area function → tube targets) and manages
//! the turbulence noise sources at constrictions and the teeth.

use crate::airway::network::{AirwayNetwork, Area, NoiseSpec, PortSpec, Tube, TubeSpec};
use crate::anatomy::human::{HumanArtic, HumanBody, HumanFrame, HumanVocalTract};
use crate::math::{PI, cbrt, clamp, exp, js_max, js_min, js_round, smoothstep as smooth, sqrt};
use crate::physics::{C_SOUND, CM_H2O, RHO, WALL_NASAL, WALL_SOFT, WALL_TRACHEA, WallParams};
use serde::{Deserialize, Serialize};

/// The teeth source's band tops out at f = St·u/δ, the jet's speed and eddy size where it meets the
/// teeth. St is of order 1 for a near-circular jet such as /s/ or /ʃ/ (Krane 2005, JASA 118, eq. 13),
/// and 1.0 is that, with no fitted factor. The real speakers' /s/ and /ʃ/ (TSP) start to fall at 0.8-1.0
/// of this model's v/D (hill-climb log, experiments 21, 30 and 32).
const TEETH_STROUHAL: f64 = 1.0;
/// Lower-airway resistance, male (cmH₂O per L/s): what air flowing out of the lungs loses below the
/// modelled trachea. Plethysmography gives 1.3-1.5 from the mouth to the alveoli (DuBois 1956, Fisher
/// 1968), 1.40 in eight young men (Juntendo 1980); about 1/3-1/2 of it is above the mid-trachea (Ferris
/// 1964 and others), in what the tract already models, and the rest is linear up to 2 L/s (Ferris
/// 1964). A woman's 1.87 in the same study is 1.34 times his, about 1/k³ (0.9 → 1.37): Poiseuille's
/// ℓ/r⁴, as resistance goes with 1/lung volume (hill-climb log, experiment 30).
const LOWER_AIRWAY_R: f64 = 0.8;
/// The gas's inertance in the bronchial tree below the trachea, male (g/cm⁴): ρ·Σℓ/A over Weibel's model
/// A is about 4.6 /cm. Body scale k: 1/k, as ℓ/A.
const LOWER_AIRWAY_L: f64 = 5.2e-3;
/// A turbulent mixing layer grows about as δ ≈ 0.17·x (textbook range, Pope 2000, ch. 5), so δ
/// reaches the jet's diameter about 6 D downstream, where a round jet's core ends.
const JET_SPREAD: f64 = 0.17;
/// The band the teeth source's Re² gain was levelled on (Hz).
const TEETH_LEVEL_HZ: f64 = 5000.0;
const TEETH_HIGHPASS_HZ: f64 = 1200.0;

#[derive(Clone, Copy, Debug)]
pub struct NoiseGains {
    pub glottis: f64,
    pub constriction: f64,
    pub teeth: f64,
}

/// Speaker-specific bilateral piriform fossae configuration (Dang & Honda 1997).
/// Lengths and cross-sectional areas are physical CGS dimensions (cm, cm²).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PiriformConfig {
    /// Left piriform fossa length (cm), physiological range 0.6..2.6.
    pub left_len_cm: f64,
    /// Right piriform fossa length (cm), physiological range 0.6..2.6.
    pub right_len_cm: f64,
    /// Left piriform fossa cross-sectional area (cm²), physiological range 0.08..1.20.
    pub left_area_cm2: f64,
    /// Right piriform fossa cross-sectional area (cm²), physiological range 0.08..1.20.
    pub right_area_cm2: f64,
    /// Attachment height above the glottis along the pharynx (cm), physiological range 1.5..3.5.
    pub tap_cm: f64,
    /// Mucosal damping multiplier on wall resistance and boundary-layer viscosity (0.5..6.0).
    pub damping: f64,
}

impl PiriformConfig {
    /// Body-scaled defaults matching the baseline single fossa's total area (0.9·k²) and length (2.0·k).
    pub fn for_body(body: HumanBody) -> Self {
        let k = body.scale;
        PiriformConfig {
            left_len_cm: 2.0 * k,
            right_len_cm: 2.0 * k,
            left_area_cm2: 0.45 * k * k,
            right_area_cm2: 0.45 * k * k,
            tap_cm: 2.6 * k,
            damping: 1.0,
        }
    }

    /// Clamp all fields to safe physiological bounds.
    pub fn clamped(self) -> Self {
        PiriformConfig {
            left_len_cm: clamp(self.left_len_cm, 0.6, 2.6),
            right_len_cm: clamp(self.right_len_cm, 0.6, 2.6),
            left_area_cm2: clamp(self.left_area_cm2, 0.08, 1.20),
            right_area_cm2: clamp(self.right_area_cm2, 0.08, 1.20),
            tap_cm: clamp(self.tap_cm, 1.5, 3.5),
            damping: clamp(self.damping, 0.5, 6.0),
        }
    }
}

/// Speaker-specific laryngeal ventricle (sinus of Morgagni), epiglottic vallecula, and
/// epilaryngeal tube geometry (Takemoto et al. 2006, 2013; Story 2005).
/// Lengths, areas, and volumes are physical CGS dimensions (cm, cm², cm³).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LarynxExtConfig {
    /// Epilarynx length multiplier (0.55..1.35, default 1.0). Shorter tubes raise the 3-4.5 kHz ring cluster.
    pub epilarynx_len_scale: f64,
    /// Epilarynx baseline cross-sectional area multiplier (0.40..1.60, default 1.0).
    pub epilarynx_area_scale: f64,
    /// Laryngeal ventricle Helmholtz cavity volume (cm³), 0.0..1.5 (0.0 disables attachment).
    pub ventricle_vol_cm3: f64,
    /// Laryngeal ventricle neck area (cm²), 0.05..0.60 (default 0.20).
    pub ventricle_neck_area_cm2: f64,
    /// Laryngeal ventricle neck length (cm), 0.15..0.80 (default 0.35).
    pub ventricle_neck_len_cm: f64,
    /// Epiglottic vallecula side-branch length (cm), 0.0..1.6 (0.0 disables attachment).
    pub vallecula_len_cm: f64,
    /// Epiglottic vallecula cross-sectional area (cm²), 0.08..0.90 (default 0.30).
    pub vallecula_area_cm2: f64,
    /// Vallecula attachment height above glottis along pharynx (cm), 2.5..5.0 (default 3.6·k).
    pub vallecula_tap_cm: f64,
    /// Vallecula mucosal damping multiplier on wall resistance & viscosity (0.5..5.0, default 1.8).
    pub vallecula_damping: f64,
}

impl LarynxExtConfig {
    /// Neutral defaults: baseline epilarynx geometry, ventricle & vallecula unattached (0.0).
    pub fn for_body(body: HumanBody) -> Self {
        let k = body.scale;
        LarynxExtConfig {
            epilarynx_len_scale: 1.0,
            epilarynx_area_scale: 1.0,
            ventricle_vol_cm3: 0.0,
            ventricle_neck_area_cm2: 0.20,
            ventricle_neck_len_cm: 0.35,
            vallecula_len_cm: 0.0,
            vallecula_area_cm2: 0.30,
            vallecula_tap_cm: 3.6 * k,
            vallecula_damping: 1.8,
        }
    }

    /// Clamp all fields to safe physiological bounds.
    pub fn clamped(self) -> Self {
        LarynxExtConfig {
            epilarynx_len_scale: clamp(self.epilarynx_len_scale, 0.55, 1.35),
            epilarynx_area_scale: clamp(self.epilarynx_area_scale, 0.40, 1.60),
            ventricle_vol_cm3: clamp(self.ventricle_vol_cm3, 0.0, 1.5),
            ventricle_neck_area_cm2: clamp(self.ventricle_neck_area_cm2, 0.05, 0.60),
            ventricle_neck_len_cm: clamp(self.ventricle_neck_len_cm, 0.15, 0.80),
            vallecula_len_cm: clamp(self.vallecula_len_cm, 0.0, 1.6),
            vallecula_area_cm2: clamp(self.vallecula_area_cm2, 0.08, 0.90),
            vallecula_tap_cm: clamp(self.vallecula_tap_cm, 2.5, 5.0),
            vallecula_damping: clamp(self.vallecula_damping, 0.5, 5.0),
        }
    }
}

/// Speaker-specific oral/palatal arch anatomy, tongue/jaw resting articulation habits,
/// Sundberg (1975) high-F0 jaw-tongue formant tuning, and oral vestibule side-cavity
/// (Story 2005; Birkholz 2013; Maeda 1990; Stevens 1998; Sundberg 1975).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct OralAnatomyConfig {
    /// Independent oral cavity length multiplier (0.72..1.25, default 1.0 = legacy 0.86 compression).
    pub oral_len_scale: f64,
    /// Hard-palate arch apex height offset (physical cm, -0.55..0.55, default 0.0).
    pub palate_height_cm: f64,
    /// Multiplier on oral & anterior dental-arch AreaLaw α (0.60..1.50, default 1.0).
    pub oral_area_scale: f64,
    /// Multiplier on pharyngeal AreaLaw α (0.60..1.50, default 1.0).
    pub pharynx_area_scale: f64,
    /// Speaker baseline tongue body/tip fronting (+) / backing (−) bias (cm, -0.85..0.85, default 0.0).
    pub tongue_x_bias: f64,
    /// Speaker baseline tongue body elevation (+) / lowering (−) bias (cm, -0.65..0.65, default 0.0).
    pub tongue_y_bias: f64,
    /// Speaker baseline jaw opening bias (cm, -0.45..0.85, default 0.0).
    pub jaw_bias: f64,
    /// Vowel articulation space scaling about NEUTRAL (0.65..1.35, default 1.0).
    pub vowel_space_scale: f64,
    /// Sundberg (1975) high-F0 (>330 Hz) jaw-opening & tongue-fronting formant tuning (0.0..1.0, default 0.0).
    pub f0_jaw_tuning: f64,
    /// Cheek-teeth oral vestibule Helmholtz side-cavity volume (cm³, 0.0..2.5; < 0.02 disables).
    pub vestibule_vol_cm3: f64,
}

impl Default for OralAnatomyConfig {
    fn default() -> Self {
        OralAnatomyConfig {
            oral_len_scale: 1.0,
            palate_height_cm: 0.0,
            oral_area_scale: 1.0,
            pharynx_area_scale: 1.0,
            tongue_x_bias: 0.0,
            tongue_y_bias: 0.0,
            jaw_bias: 0.0,
            vowel_space_scale: 1.0,
            f0_jaw_tuning: 0.0,
            vestibule_vol_cm3: 0.0,
        }
    }
}

impl OralAnatomyConfig {
    pub fn clamped(self) -> Self {
        OralAnatomyConfig {
            oral_len_scale: clamp(self.oral_len_scale, 0.72, 1.25),
            palate_height_cm: clamp(self.palate_height_cm, -0.55, 0.55),
            oral_area_scale: clamp(self.oral_area_scale, 0.60, 1.50),
            pharynx_area_scale: clamp(self.pharynx_area_scale, 0.60, 1.50),
            tongue_x_bias: clamp(self.tongue_x_bias, -0.85, 0.85),
            tongue_y_bias: clamp(self.tongue_y_bias, -0.65, 0.65),
            jaw_bias: clamp(self.jaw_bias, -0.45, 0.85),
            vowel_space_scale: clamp(self.vowel_space_scale, 0.65, 1.35),
            f0_jaw_tuning: clamp(self.f0_jaw_tuning, 0.0, 1.0),
            vestibule_vol_cm3: clamp(self.vestibule_vol_cm3, 0.0, 2.5),
        }
    }
}

/// Regional vocal-tract yielding wall impedance, neck/cheek skin radiation, and mucosal
/// boundary-layer viscous-thermal damping (Ishizaka, French & Flanagan 1975; Wakita & Fant 1978;
/// Birkholz 2013).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct WallExtConfig {
    /// Pharynx soft-tissue wall mass multiplier (0.40..2.50, default 1.0).
    pub pharynx_mass_scale: f64,
    /// Pharynx soft-tissue wall resistance multiplier (0.35..3.50, default 1.0).
    pub pharynx_res_scale: f64,
    /// Pharynx soft-tissue wall stiffness multiplier (0.35..3.00, default 1.0).
    pub pharynx_stiff_scale: f64,
    /// Oral cavity wall mass multiplier (0.40..2.50, default 1.0).
    pub oral_mass_scale: f64,
    /// Oral cavity wall resistance multiplier (0.35..3.50, default 1.0).
    pub oral_res_scale: f64,
    /// Oral cavity wall stiffness multiplier (0.40..6.00, default 1.0; reflects hard-palate bone).
    pub oral_stiff_scale: f64,
    /// Pharynx/neck skin radiation weight (0.00..0.80, default 0.25).
    pub pharynx_skin_rad: f64,
    /// Oral/cheek skin radiation weight (0.00..0.80, default 0.25).
    pub oral_skin_rad: f64,
    /// Global vocal-tract boundary-layer viscous-thermal loss multiplier (0.40..3.00, default 1.0).
    pub viscous_scale: f64,
    /// Reference frequency (Hz) for boundary-layer viscous-thermal loss (300.0..3200.0, default 700.0).
    pub viscous_omega_hz: f64,
}

impl Default for WallExtConfig {
    fn default() -> Self {
        WallExtConfig {
            pharynx_mass_scale: 1.0,
            pharynx_res_scale: 1.0,
            pharynx_stiff_scale: 1.0,
            oral_mass_scale: 1.0,
            oral_res_scale: 1.0,
            oral_stiff_scale: 1.0,
            pharynx_skin_rad: 0.25,
            oral_skin_rad: 0.25,
            viscous_scale: 1.0,
            viscous_omega_hz: 700.0,
        }
    }
}

impl WallExtConfig {
    pub fn clamped(self) -> Self {
        WallExtConfig {
            pharynx_mass_scale: clamp(self.pharynx_mass_scale, 0.40, 2.50),
            pharynx_res_scale: clamp(self.pharynx_res_scale, 0.35, 3.50),
            pharynx_stiff_scale: clamp(self.pharynx_stiff_scale, 0.35, 3.00),
            oral_mass_scale: clamp(self.oral_mass_scale, 0.40, 2.50),
            oral_res_scale: clamp(self.oral_res_scale, 0.35, 3.50),
            oral_stiff_scale: clamp(self.oral_stiff_scale, 0.40, 6.00),
            pharynx_skin_rad: clamp(self.pharynx_skin_rad, 0.0, 0.80),
            oral_skin_rad: clamp(self.oral_skin_rad, 0.0, 0.80),
            viscous_scale: clamp(self.viscous_scale, 0.40, 3.00),
            viscous_omega_hz: clamp(self.viscous_omega_hz, 300.0, 3200.0),
        }
    }
}

/// Head baffle spherical diffraction, lip radiation impedance scaling, and lip-nostril dual
/// radiation path-length delay & directivity (Morse & Ingard 1968; Flanagan 1972;
/// Chalker & Mackerras 1985; Arnela et al. 2013).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RadiationExtConfig {
    /// Lip radiation inertance multiplier (0.55..1.60, default 1.0 = infinite baffle 8ρ/(3π√(πA))).
    /// Controls acoustic end-correction ΔL and high formant (F2–F5) frequencies.
    #[serde(alias = "lip_inertance_scale")]
    pub lip_inertance_scale: f64,
    /// Lip radiation resistance multiplier (0.50..2.00, default 1.0 = 128ρc/(9π²A)).
    /// Controls high-frequency radiation damping (B3–B5) and mouth radiation efficiency.
    #[serde(alias = "lip_resistance_scale")]
    pub lip_resistance_scale: f64,
    /// Spherical head baffle radius (cm, 5.5..12.0, default 8.5 cm).
    /// Diffraction corner f_h = c / (2π R_head) ≈ 460..1010 Hz.
    #[serde(alias = "head_radius_cm")]
    pub head_radius_cm: f64,
    /// Spherical head baffle front-axis diffraction strength (0.0..1.0, default 0.0 = off / monopole).
    /// 1.0 = full rigid-sphere +6.02 dB (2×) high-frequency diffraction gain above ka >> 1.
    #[serde(alias = "baffle_strength")]
    pub baffle_strength: f64,
    /// Acoustic path-length difference from lips to nostrils (cm, 0.0..4.5, default 0.0).
    #[serde(alias = "nostril_delay_cm")]
    pub nostril_delay_cm: f64,
    /// Nostril-to-lip front-axis radiation directivity ratio (0.20..2.00, default 1.0).
    #[serde(alias = "nostril_gain")]
    pub nostril_gain: f64,
}

impl Default for RadiationExtConfig {
    fn default() -> Self {
        RadiationExtConfig {
            lip_inertance_scale: 1.0,
            lip_resistance_scale: 1.0,
            head_radius_cm: 8.5,
            baffle_strength: 0.0,
            nostril_delay_cm: 0.0,
            nostril_gain: 1.0,
        }
    }
}

impl RadiationExtConfig {
    pub fn clamped(self) -> Self {
        RadiationExtConfig {
            lip_inertance_scale: clamp(self.lip_inertance_scale, 0.55, 1.60),
            lip_resistance_scale: clamp(self.lip_resistance_scale, 0.50, 2.00),
            head_radius_cm: clamp(self.head_radius_cm, 5.5, 12.0),
            baffle_strength: clamp(self.baffle_strength, 0.0, 1.0),
            nostril_delay_cm: clamp(self.nostril_delay_cm, 0.0, 4.5),
            nostril_gain: clamp(self.nostril_gain, 0.20, 2.00),
        }
    }
}

/// Speaker-specific nasal passage geometry and multi-paranasal sinus cavities
/// (Maxillary + Sphenoid + Frontal; Dang, Honda & Suzuki 1994; Maeda 1982; Feng & Castelli 1996).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct NasalExtConfig {
    /// Nasal tract length multiplier (0.75..1.25, default 1.0 = 11.4·k cm).
    #[serde(alias = "nasal_len_scale")]
    pub nasal_len_scale: f64,
    /// Nasal tract cross-sectional area multiplier (0.50..1.80, default 1.0).
    #[serde(alias = "nasal_area_scale")]
    pub nasal_area_scale: f64,
    /// Nasal mucosal damping multiplier on WALL_NASAL resistance & viscosity (0.50..3.00, default 1.0).
    #[serde(alias = "nasal_damping")]
    pub nasal_damping: f64,
    /// Maxillary sinus volume multiplier relative to body default 14.0·k³ cm³ (0.25..2.20, default 1.0).
    #[serde(alias = "maxillary_vol_scale")]
    pub maxillary_vol_scale: f64,
    /// Maxillary sinus ostium neck area multiplier relative to 0.12·k² cm² (0.30..2.50, default 1.0).
    #[serde(alias = "maxillary_neck_scale")]
    pub maxillary_neck_scale: f64,
    /// Sphenoid sinus cavity volume (cm³, 0.0..10.0, default 0.0 = unattached; typical adult 3.0–7.0 cm³).
    #[serde(alias = "sphenoid_vol_cm3")]
    pub sphenoid_vol_cm3: f64,
    /// Sphenoid sinus ostium neck area (cm², 0.04..0.35, default 0.12).
    #[serde(alias = "sphenoid_neck_area_cm2")]
    pub sphenoid_neck_area_cm2: f64,
    /// Frontal sinus cavity volume (cm³, 0.0..12.0, default 0.0 = unattached; typical adult 2.0–8.0 cm³).
    #[serde(alias = "frontal_vol_cm3")]
    pub frontal_vol_cm3: f64,
    /// Frontal sinus ostium neck area (cm², 0.03..0.30, default 0.10).
    #[serde(alias = "frontal_neck_area_cm2")]
    pub frontal_neck_area_cm2: f64,
}

impl Default for NasalExtConfig {
    fn default() -> Self {
        NasalExtConfig {
            nasal_len_scale: 1.0,
            nasal_area_scale: 1.0,
            nasal_damping: 1.0,
            maxillary_vol_scale: 1.0,
            maxillary_neck_scale: 1.0,
            sphenoid_vol_cm3: 0.0,
            sphenoid_neck_area_cm2: 0.12,
            frontal_vol_cm3: 0.0,
            frontal_neck_area_cm2: 0.10,
        }
    }
}

impl NasalExtConfig {
    pub fn clamped(self) -> Self {
        NasalExtConfig {
            nasal_len_scale: clamp(self.nasal_len_scale, 0.75, 1.25),
            nasal_area_scale: clamp(self.nasal_area_scale, 0.50, 1.80),
            nasal_damping: clamp(self.nasal_damping, 0.50, 3.00),
            maxillary_vol_scale: clamp(self.maxillary_vol_scale, 0.25, 2.20),
            maxillary_neck_scale: clamp(self.maxillary_neck_scale, 0.30, 2.50),
            sphenoid_vol_cm3: clamp(self.sphenoid_vol_cm3, 0.0, 10.0),
            sphenoid_neck_area_cm2: clamp(self.sphenoid_neck_area_cm2, 0.04, 0.35),
            frontal_vol_cm3: clamp(self.frontal_vol_cm3, 0.0, 12.0),
            frontal_neck_area_cm2: clamp(self.frontal_neck_area_cm2, 0.03, 0.30),
        }
    }
}

/// Deformable muscular-hydrostat tongue anatomy, 3D cross-sectional area-law exponents
/// (tongue grooving / sulcus), and sublingual cavity side-branch
/// (Maeda 1990; Stevens 1998; Espy-Wilson et al. 2000; Birkholz 2013).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct TongueExtConfig {
    /// Horizontal semi-axis multiplier of the tongue body ellipsoid (0.75..1.30, default 1.0 = rigid circle).
    #[serde(alias = "aspect_x")]
    pub aspect_x: f64,
    /// Vertical semi-axis multiplier of the tongue body ellipsoid (0.75..1.30, default 1.0 = rigid circle).
    #[serde(alias = "aspect_y")]
    pub aspect_y: f64,
    /// Independent posterior/velar dorsum hump radial offset at ~145° (cm, -0.55..0.55, default 0.0).
    #[serde(alias = "back_bulge_cm")]
    pub back_bulge_cm: f64,
    /// Independent anterior/palatal dorsum hump radial offset at ~82° (cm, -0.55..0.55, default 0.0).
    #[serde(alias = "front_bulge_cm")]
    pub front_bulge_cm: f64,
    /// Tongue blade arch / lift offset on the blade Bezier control point (cm, -0.45..0.55, default 0.0).
    #[serde(alias = "blade_lift_cm")]
    pub blade_lift_cm: f64,
    /// Speaker resting tongue-root advance (+) / retraction (−) bias (cm, -0.60..0.60, default 0.0).
    #[serde(alias = "root_bias_cm")]
    pub root_bias_cm: f64,
    /// 3D oral/front cross-section power-law exponent β in A = α·d^β (1.05..1.85, default 1.40).
    /// Reflects tongue central groove (sulcus) and cheek-palate width profile.
    #[serde(alias = "oral_area_beta")]
    pub oral_area_beta: f64,
    /// 3D pharyngeal cross-section power-law exponent β in A = α·d^β (1.05..1.85, default 1.40).
    #[serde(alias = "pharynx_area_beta")]
    pub pharynx_area_beta: f64,
    /// Sublingual cavity (pocket beneath raised tongue blade behind lower incisors) volume (cm³, 0.0..2.5; < 0.02 disables).
    #[serde(alias = "sublingual_vol_cm3")]
    pub sublingual_vol_cm3: f64,
    /// Sublingual cavity neck coupling area (cm², 0.08..0.80, default 0.30).
    #[serde(alias = "sublingual_neck_area_cm2")]
    pub sublingual_neck_area_cm2: f64,
}

impl Default for TongueExtConfig {
    fn default() -> Self {
        TongueExtConfig {
            aspect_x: 1.0,
            aspect_y: 1.0,
            back_bulge_cm: 0.0,
            front_bulge_cm: 0.0,
            blade_lift_cm: 0.0,
            root_bias_cm: 0.0,
            oral_area_beta: 1.40,
            pharynx_area_beta: 1.40,
            sublingual_vol_cm3: 0.0,
            sublingual_neck_area_cm2: 0.30,
        }
    }
}

impl TongueExtConfig {
    pub fn clamped(self) -> Self {
        TongueExtConfig {
            aspect_x: clamp(self.aspect_x, 0.75, 1.30),
            aspect_y: clamp(self.aspect_y, 0.75, 1.30),
            back_bulge_cm: clamp(self.back_bulge_cm, -0.55, 0.55),
            front_bulge_cm: clamp(self.front_bulge_cm, -0.55, 0.55),
            blade_lift_cm: clamp(self.blade_lift_cm, -0.45, 0.55),
            root_bias_cm: clamp(self.root_bias_cm, -0.60, 0.60),
            oral_area_beta: clamp(self.oral_area_beta, 1.05, 1.85),
            pharynx_area_beta: clamp(self.pharynx_area_beta, 1.05, 1.85),
            sublingual_vol_cm3: clamp(self.sublingual_vol_cm3, 0.0, 2.5),
            sublingual_neck_area_cm2: clamp(self.sublingual_neck_area_cm2, 0.08, 0.80),
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.aspect_x != 1.0
            || self.aspect_y != 1.0
            || self.back_bulge_cm != 0.0
            || self.front_bulge_cm != 0.0
            || self.blade_lift_cm != 0.0
            || self.root_bias_cm != 0.0
            || self.oral_area_beta != 1.40
            || self.pharynx_area_beta != 1.40
            || self.sublingual_vol_cm3 >= 0.02
    }
}

/// Frequency-dependent boundary-layer viscous-thermal damping (Foster-1 passive RL network),
/// speaker epilarynx horn/flare geometry, and Ishizaka-Flanagan / Pelorson glottal channel
/// aerodynamics (Flanagan 1972; Pelorson et al. 1994; Takemoto et al. 2006; Birkholz 2013; Round 16).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AeroLossConfig {
    /// High-frequency boundary-layer viscous-thermal damping gain multiplier (0.0..4.0, default 0.0 = legacy bit-exact).
    /// Implements passive Foster-1 parallel RL high-shelf resistance R_hf(s) = (hf_visc_gain * R_dc) * s / (s + omega_hf).
    #[serde(alias = "hf_visc_gain")]
    pub hf_visc_gain: f64,
    /// Corner frequency of the Foster-1 high-frequency viscous-thermal branch (Hz, 800.0..5500.0, default 2200.0).
    #[serde(alias = "hf_visc_hz")]
    pub hf_visc_hz: f64,
    /// Epilarynx supraglottic inlet area multiplier for u < 0.3 (0.45..2.00, default 1.0 = legacy 1.3).
    #[serde(alias = "epi_inlet_scale")]
    pub epi_inlet_scale: f64,
    /// Upper epilarynx linear flare (+) / convergence (−) taper over u in [0.5, 1.0] (-0.60..0.80, default 0.0).
    #[serde(alias = "epi_taper")]
    pub epi_taper: f64,
    /// Epilarynx-to-pharynx transition flare fraction of epilarynx length (0.05..0.45, default 0.10 = legacy).
    #[serde(alias = "epi_flare_frac")]
    pub epi_flare_frac: f64,
    /// Vertical glottal duct thickness multiplier (0.35..2.50, default 1.0 = 0.3·k cm).
    /// Controls glottal inertance L_g = rho * d_g / A_g and natural aerodynamic pulse skewing.
    #[serde(alias = "glottis_thickness_scale")]
    pub glottis_thickness_scale: f64,
    /// Glottal entrance vena-contracta kinetic loss coefficient k_entrance (0.08..1.20, default 0.37).
    #[serde(alias = "glottis_kin")]
    pub glottis_kin: f64,
    /// Glottal exit jet pressure-recovery kinetic loss coefficient k_exit (0.40..1.50, default 1.00).
    #[serde(alias = "glottis_kex")]
    pub glottis_kex: f64,
    /// Glottal viscous slit length multiplier (0.45..2.00, default 1.0 = 1.4·k cm).
    #[serde(alias = "glottis_slit_scale")]
    pub glottis_slit_scale: f64,
}

impl Default for AeroLossConfig {
    fn default() -> Self {
        AeroLossConfig {
            hf_visc_gain: 0.0,
            hf_visc_hz: 2200.0,
            epi_inlet_scale: 1.0,
            epi_taper: 0.0,
            epi_flare_frac: 0.10,
            glottis_thickness_scale: 1.0,
            glottis_kin: 0.37,
            glottis_kex: 1.00,
            glottis_slit_scale: 1.0,
        }
    }
}

impl AeroLossConfig {
    pub fn clamped(self) -> Self {
        AeroLossConfig {
            hf_visc_gain: clamp(self.hf_visc_gain, 0.0, 4.0),
            hf_visc_hz: clamp(self.hf_visc_hz, 800.0, 5500.0),
            epi_inlet_scale: clamp(self.epi_inlet_scale, 0.45, 2.00),
            epi_taper: clamp(self.epi_taper, -0.60, 0.80),
            epi_flare_frac: clamp(self.epi_flare_frac, 0.05, 0.45),
            glottis_thickness_scale: clamp(self.glottis_thickness_scale, 0.35, 2.50),
            glottis_kin: clamp(self.glottis_kin, 0.08, 1.20),
            glottis_kex: clamp(self.glottis_kex, 0.40, 1.50),
            glottis_slit_scale: clamp(self.glottis_slit_scale, 0.45, 2.00),
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.hf_visc_gain > 0.0
            || self.epi_inlet_scale != 1.0
            || self.epi_taper != 0.0
            || self.epi_flare_frac != 0.10
            || self.glottis_thickness_scale != 1.0
            || self.glottis_kin != 0.37
            || self.glottis_kex != 1.00
            || self.glottis_slit_scale != 1.0
    }
}

/// Speaker-specific 3D vocal-tract anatomical cross-sectional area profile along centerline s
/// using Story (2005) / Schroeder-Mermelstein (1967) orthogonal spatial log-area basis modes.
/// Multiplies open vocal-tract area A(s) smoothly by exp(clamp(sum, -0.80, 0.80)) while leaving
/// zero-area consonant closures (A == 0) strictly sealed (Round 18).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct TractProfileConfig {
    /// Cosine spatial modes c1..c8: cos(m * pi * u) for m = 1..=8 along normalized centerline u in [0, 1].
    /// Each clamped to [-0.40, 0.40], default 0.0 (legacy bit-exact).
    #[serde(alias = "c1")]
    pub c1: f64,
    #[serde(alias = "c2")]
    pub c2: f64,
    #[serde(alias = "c3")]
    pub c3: f64,
    #[serde(alias = "c4")]
    pub c4: f64,
    #[serde(alias = "c5")]
    pub c5: f64,
    #[serde(alias = "c6")]
    pub c6: f64,
    #[serde(alias = "c7")]
    pub c7: f64,
    #[serde(alias = "c8")]
    pub c8: f64,
    /// Sine spatial modes s1, s2: sin(m * pi * u) for m = 1, 2 (mid-tract bulge/pinch, [-0.40, 0.40], default 0.0).
    #[serde(alias = "s1")]
    pub s1: f64,
    #[serde(alias = "s2")]
    pub s2: f64,
    /// Independent lateral lip-slit cross-sectional area scale in region 3 (0.50..1.80, default 1.0).
    /// Multiplies open lip area smoothly without affecting bilabial closure (0.0 * scale == 0.0).
    #[serde(alias = "lip_area_scale")]
    pub lip_area_scale: f64,
}

impl Default for TractProfileConfig {
    fn default() -> Self {
        TractProfileConfig {
            c1: 0.0,
            c2: 0.0,
            c3: 0.0,
            c4: 0.0,
            c5: 0.0,
            c6: 0.0,
            c7: 0.0,
            c8: 0.0,
            s1: 0.0,
            s2: 0.0,
            lip_area_scale: 1.0,
        }
    }
}

impl TractProfileConfig {
    pub fn clamped(self) -> Self {
        TractProfileConfig {
            c1: clamp(self.c1, -0.40, 0.40),
            c2: clamp(self.c2, -0.40, 0.40),
            c3: clamp(self.c3, -0.40, 0.40),
            c4: clamp(self.c4, -0.40, 0.40),
            c5: clamp(self.c5, -0.40, 0.40),
            c6: clamp(self.c6, -0.40, 0.40),
            c7: clamp(self.c7, -0.40, 0.40),
            c8: clamp(self.c8, -0.40, 0.40),
            s1: clamp(self.s1, -0.40, 0.40),
            s2: clamp(self.s2, -0.40, 0.40),
            lip_area_scale: clamp(self.lip_area_scale, 0.50, 1.80),
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.c1 != 0.0
            || self.c2 != 0.0
            || self.c3 != 0.0
            || self.c4 != 0.0
            || self.c5 != 0.0
            || self.c6 != 0.0
            || self.c7 != 0.0
            || self.c8 != 0.0
            || self.s1 != 0.0
            || self.s2 != 0.0
            || self.lip_area_scale != 1.0
    }
}

/// Bundle of optional speaker-specific physical airway extensions.
/// All `None` preserves the baseline engine bit-for-bit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AirwayExtensions {
    pub piriform: Option<PiriformConfig>,
    pub larynx_ext: Option<LarynxExtConfig>,
    pub oral_anatomy: Option<OralAnatomyConfig>,
    pub wall_ext: Option<WallExtConfig>,
    pub radiation_ext: Option<RadiationExtConfig>,
    pub nasal_ext: Option<NasalExtConfig>,
    pub tongue_ext: Option<TongueExtConfig>,
    pub aero_loss: Option<AeroLossConfig>,
    pub tract_profile: Option<TractProfileConfig>,
}

#[derive(Clone, Debug)]
pub struct HumanAirway {
    pub net: AirwayNetwork,
    pub tract: HumanVocalTract,
    pub body: HumanBody,
    pub trachea: Tube,
    pub pharynx: Tube,
    pub oral: Tube,
    pub nasal: Tube,
    /// Single (baseline) or left (paired asymmetric) piriform fossa side-branch.
    pub fossa: Tube,
    /// Right piriform fossa side-branch when bilateral asymmetric piriform fossae are enabled.
    pub fossa_right: Option<Tube>,
    /// Active bilateral piriform configuration, if any.
    pub piriform: Option<PiriformConfig>,
    /// Laryngeal ventricle Helmholtz side-cavity node, if enabled.
    pub ventricle: Option<usize>,
    /// Epiglottic vallecula side-branch tube, if enabled.
    pub vallecula: Option<Tube>,
    /// Active laryngeal extension configuration, if any.
    pub larynx_ext: Option<LarynxExtConfig>,
    /// Oral vestibule Helmholtz side-cavity node, if enabled.
    pub vestibule: Option<usize>,
    /// Active oral anatomy configuration, if any.
    pub oral_anatomy: Option<OralAnatomyConfig>,
    /// Active regional wall impedance & viscous-thermal damping configuration, if any.
    pub wall_ext: Option<WallExtConfig>,
    /// Active head baffle diffraction & lip-nostril dual radiation configuration, if any.
    pub radiation_ext: Option<RadiationExtConfig>,
    /// Optional sphenoid sinus Helmholtz side-cavity node, if attached.
    pub sphenoid_sinus: Option<usize>,
    /// Optional frontal sinus Helmholtz side-cavity node, if attached.
    pub frontal_sinus: Option<usize>,
    /// Active nasal tract & multi-paranasal sinus configuration, if any.
    pub nasal_ext: Option<NasalExtConfig>,
    /// Optional sublingual cavity Helmholtz side-cavity node, if attached.
    pub sublingual: Option<usize>,
    /// Active deformable hydrostat tongue & 3D area-law configuration, if any.
    pub tongue_ext: Option<TongueExtConfig>,
    /// Active Foster-1 HF viscous damping, epilarynx flare & glottal aerodynamics config, if any.
    pub aero_loss: Option<AeroLossConfig>,
    /// Active Story/Schroeder-Mermelstein 3D vocal-tract spatial area profile config, if any.
    pub tract_profile: Option<TractProfileConfig>,
    pub lungs: usize,
    pub lung_port: usize,
    /// what the lung port's resistance has over the lower airways' (dyn·s/cm⁵)
    pub lung_port_excess: f64,
    /// one-pole coefficient per internal sample at the corner where the lower airways' inertance
    /// reaches that excess: below it the lungs see the lower airways' resistance, above it the
    /// port's acoustic termination
    pub lung_port_coef: f64,
    pub glottis_port: usize,
    pub velum_port: usize,
    pub rad_lips: usize,
    pub rad_nose: usize,
    pub n_ph: usize,
    pub n_or: usize,
    pub ph_areas: Vec<f64>,
    pub or_areas: Vec<f64>,
    pub ph_min: Vec<f64>,
    pub or_min: Vec<f64>,
    /// the frame of the last `apply` (None before the first)
    pub frame: Option<HumanFrame>,
    pub ph_len: f64,
    pub or_len: f64,
    /// shortest section (cm) the airway's time step allows, at Courant number 0.97: a pharynx or
    /// oral tube is never shorter than its node count times this. (The node counts are sized for
    /// 0.93; the beatbox's raised larynx already reaches 0.954, stably, and stays as it was.)
    pub dx_stable: f64,
    /// noise gains (tunable)
    pub noise_gain: NoiseGains,
    /// low-pass cutoff (Hz) for glottal jet turbulence (default 3500.0 Hz)
    pub glottis_noise_lp_hz: f64,
    /// high-pass cutoff (Hz) for glottal jet turbulence (default 300.0 Hz; higher for dipole jet air)
    pub glottis_noise_hp_hz: f64,
    /// enable per-sample pitch-synchronous modulation of glottal jet turbulence
    pub glottis_noise_phase_mod: bool,
    /// max area change rate (cm²/s, body-scaled): a physiological guard against geometric jumps
    pub max_area_rate: f64,
    /// additional rate per cm² of current area (1/s)
    pub area_rate_gain: f64,
    /// The last part of a closure is slower than a release: contact spreads over the palate as
    /// tissue compresses, while a release is ballistic. Sealing at the opening rate drove the air
    /// the articulator displaces through a slit that shut within ~1 ms (an audible click). Below
    /// sealHi cm² the closing rate eases from maxAreaRate down to sealRate, and below sealEase it
    /// slows further (∝ √A) so the seal itself is reached smoothly.
    pub seal_rate: f64,
    pub seal_lo: f64,
    pub seal_hi: f64,
    /// below this area (cm²) the closing rate slows with √A, so the seal is reached smoothly
    pub seal_ease: f64,
    /// Lips part from a point, so their gap and width grow together and the area starts slowly
    /// (cm²/s at contact, reaching maxAreaRate by twice sealLo). Opened at the full rate from the
    /// first sample, the flow's slope stepped up, the release's counterpart of the seal's click: a
    /// /p/ read 6-10 dB over the speakers' below 500 Hz, its first millisecond the loudest.
    pub lip_open_rate: f64,
    /// areas committed at the start of the current control step (slew-limit baseline)
    base: Option<[Vec<f64>; 4]>,
    base_dt: f64,
    noise_list: Vec<NoiseSpec>,
    scratch_frame: HumanFrame,
}

impl HumanAirway {
    /// `fs`: internal sample rate (Hz). Uses the baseline single-tube piriform fossa topology.
    pub fn new(fs: f64, body: HumanBody) -> Self {
        Self::new_with_extensions(fs, body, None, None)
    }

    /// `fs`: internal sample rate (Hz). When `piriform` is `Some(cfg)`, builds paired asymmetric
    /// left/right piriform fossae (Dang & Honda 1997); `None` preserves the baseline single fossa.
    pub fn new_with_piriform(fs: f64, body: HumanBody, piriform: Option<PiriformConfig>) -> Self {
        Self::new_with_extensions(fs, body, piriform, None)
    }

    /// `fs`: internal sample rate (Hz) with optional bilateral piriform fossae and laryngeal
    /// extensions (epilarynx geometry, laryngeal ventricle Helmholtz cavity, vallecula branch).
    pub fn new_with_extensions(fs: f64, body: HumanBody, piriform: Option<PiriformConfig>, larynx_ext: Option<LarynxExtConfig>) -> Self {
        Self::new_with_anatomy(fs, body, piriform, larynx_ext, None)
    }

    /// `fs`: internal sample rate (Hz) with optional bilateral piriform fossae, laryngeal
    /// extensions, and speaker oral/palatal arch/vestibule anatomy.
    pub fn new_with_anatomy(
        fs: f64,
        body: HumanBody,
        piriform: Option<PiriformConfig>,
        larynx_ext: Option<LarynxExtConfig>,
        oral_anatomy: Option<OralAnatomyConfig>,
    ) -> Self {
        Self::new_with_config(
            fs,
            body,
            AirwayExtensions { piriform, larynx_ext, oral_anatomy, ..Default::default() },
        )
    }

    /// `fs`: internal sample rate (Hz) with full optional speaker anatomical & wall extensions.
    pub fn new_with_config(fs: f64, body: HumanBody, ext: AirwayExtensions) -> Self {
        let k = body.scale;
        let piriform = ext.piriform;
        let larynx_ext = ext.larynx_ext.map(LarynxExtConfig::clamped);
        let oral_anatomy = ext.oral_anatomy.map(OralAnatomyConfig::clamped);
        let wall_ext = ext.wall_ext.map(WallExtConfig::clamped);
        let radiation_ext = ext.radiation_ext.map(RadiationExtConfig::clamped);
        let nasal_ext = ext.nasal_ext.map(NasalExtConfig::clamped);
        let tongue_ext = ext.tongue_ext.map(TongueExtConfig::clamped);
        let aero_loss = ext.aero_loss.map(AeroLossConfig::clamped);
        let tract_profile = ext.tract_profile.map(TractProfileConfig::clamped);
        let mut tract = if let Some(oa) = oral_anatomy {
            HumanVocalTract::new_with_oral(body, oa.oral_len_scale, oa.palate_height_cm, oa.oral_area_scale, oa.pharynx_area_scale)
        } else {
            HumanVocalTract::new(body)
        };
        if let Some(lex) = larynx_ext {
            tract.epilarynx_len_scale = lex.epilarynx_len_scale;
            tract.epilarynx_area_scale = lex.epilarynx_area_scale;
        }
        if let Some(al) = aero_loss {
            tract.epi_inlet_scale = al.epi_inlet_scale;
            tract.epi_taper = al.epi_taper;
            tract.epi_flare_frac = al.epi_flare_frac;
        }
        if let Some(tp) = tract_profile
            && tp.is_active()
        {
            tract.tract_profile_cos = [tp.c1, tp.c2, tp.c3, tp.c4, tp.c5, tp.c6, tp.c7, tp.c8];
            tract.tract_profile_sin = [tp.s1, tp.s2];
            tract.tract_profile_lip_scale = tp.lip_area_scale;
            tract.tract_profile_active = true;
        }
        if let Some(tx) = tongue_ext {
            tract.tongue_aspect_x = tx.aspect_x;
            tract.tongue_aspect_y = tx.aspect_y;
            tract.tongue_back_bulge = tx.back_bulge_cm;
            tract.tongue_front_bulge = tx.front_bulge_cm;
            tract.tongue_blade_lift = tx.blade_lift_cm;
            tract.tongue_root_bias = tx.root_bias_cm;
            if tx.oral_area_beta != 1.40 {
                tract.area_law.oral.1 = tx.oral_area_beta;
                tract.area_law.ahead.1 = tx.oral_area_beta;
                tract.area_law.front.1 = tx.oral_area_beta;
            }
            if tx.pharynx_area_beta != 1.40 {
                tract.area_law.pharynx.1 = tx.pharynx_area_beta;
            }
        }
        let mut net = AirwayNetwork::new(fs);
        if let Some(wx) = wall_ext {
            if wx.viscous_scale != 1.0 {
                net.viscous_scale = wx.viscous_scale;
            }
            if wx.viscous_omega_hz != 700.0 {
                net.viscous_omega = 2.0 * PI * wx.viscous_omega_hz;
            }
        }
        if let Some(al) = aero_loss
            && al.hf_visc_gain > 0.0
        {
            net.hf_visc_gain = al.hf_visc_gain;
            net.hf_visc_hz = al.hf_visc_hz;
        }
        let dx_min = (C_SOUND / fs) / 0.93;
        let dx_stable = (C_SOUND / fs) / 0.97;
        // node counts from the shortest expected lengths (larynx raised, lips retracted)
        let ph_min_len = 8.7 * k * (0.55 + 0.45 * body.pharynx) - 1.6 * k;
        let or_len_scale = oral_anatomy.map_or(1.0, |oa| oa.oral_len_scale);
        let or_min_len = if or_len_scale == 1.0 { 8.3 * k - 1.0 * k } else { (8.3 * or_len_scale - 1.0) * k };
        let n_ph = (8.0f64).max((ph_min_len / dx_min).floor()) as usize;
        let n_or = (8.0f64).max((or_min_len / dx_min).floor()) as usize;

        let (wall_ph, rad_ph, wall_or, rad_or) = if let Some(wx) = wall_ext {
            let wp = WallParams {
                mass: WALL_SOFT.mass * wx.pharynx_mass_scale,
                resistance: WALL_SOFT.resistance * wx.pharynx_res_scale,
                stiffness: WALL_SOFT.stiffness * wx.pharynx_stiff_scale,
            };
            let wo = WallParams {
                mass: WALL_SOFT.mass * wx.oral_mass_scale,
                resistance: WALL_SOFT.resistance * wx.oral_res_scale,
                stiffness: WALL_SOFT.stiffness * wx.oral_stiff_scale,
            };
            (wp, wx.pharynx_skin_rad, wo, wx.oral_skin_rad)
        } else {
            (WALL_SOFT, 0.25, WALL_SOFT, 0.25)
        };

        let tr_len = 12.0 * k;
        let trachea = net.add_tube(TubeSpec::new("trachea", js_max(6.0, (tr_len / js_max(dx_min, 0.9 * k)).floor()) as usize, tr_len, Area::Uniform(2.5 * k * k)).wall(Some(WALL_TRACHEA)));
        let pharynx = net.add_tube(TubeSpec::new("pharynx", n_ph, 8.8 * k, Area::Uniform(3.0 * k * k)).wall(Some(wall_ph)).radiating(rad_ph).perimeter(1.25));
        let or_init_len = if or_len_scale == 1.0 { 8.3 * k } else { js_max(8.3 * k * or_len_scale, n_or as f64 * dx_stable) };
        let oral = net.add_tube(TubeSpec::new("oral", n_or, or_init_len, Area::Uniform(3.0 * k * k)).wall(Some(wall_or)).radiating(rad_or).perimeter(1.5));
        let (n_na, nasal, wall_na_eff) = if let Some(nx) = nasal_ext {
            let na_len = 11.4 * k * nx.nasal_len_scale;
            let n_na = js_max(8.0, (na_len / js_max(dx_min, 0.5 * k)).floor()) as usize;
            let na_len_safe = js_max(na_len, n_na as f64 * dx_stable);
            let na_areas: Vec<f64> = (0..n_na)
                .map(|i| {
                    let u = (i as f64 + 0.5) / n_na as f64;
                    let a = if u < 0.18 {
                        2.6
                    } else if u < 0.75 {
                        2.0 - 0.6 * (u - 0.18)
                    } else if u < 0.9 {
                        1.4
                    } else {
                        1.0
                    };
                    a * k * k * nx.nasal_area_scale
                })
                .collect();
            let wall_na = WallParams { resistance: WALL_NASAL.resistance * nx.nasal_damping, ..WALL_NASAL };
            let nasal = net.add_tube(
                TubeSpec::new("nasal", n_na, na_len_safe, Area::Profile(na_areas))
                    .wall(Some(wall_na))
                    .perimeter(3.2)
                    .viscous(2.5 * nx.nasal_damping),
            );
            (n_na, nasal, wall_na)
        } else {
            let na_len = 11.4 * k;
            let n_na = js_max(8.0, (na_len / js_max(dx_min, 0.5 * k)).floor()) as usize;
            let na_areas: Vec<f64> = (0..n_na)
                .map(|i| {
                    let u = (i as f64 + 0.5) / n_na as f64;
                    let a = if u < 0.18 {
                        2.6
                    } else if u < 0.75 {
                        2.0 - 0.6 * (u - 0.18)
                    } else if u < 0.9 {
                        1.4
                    } else {
                        1.0
                    };
                    a * k * k
                })
                .collect();
            let nasal = net.add_tube(TubeSpec::new("nasal", n_na, na_len, Area::Profile(na_areas)).wall(Some(WALL_NASAL)).perimeter(3.2).viscous(2.5));
            (n_na, nasal, WALL_NASAL)
        };
        let piriform = piriform.map(PiriformConfig::clamped);
        let (fossa, fossa_right) = if let Some(cfg) = piriform {
            let mut wall_fo = WALL_SOFT;
            wall_fo.resistance *= cfg.damping;
            let add_fossa = |net: &mut AirwayNetwork, name: &str, len_cm: f64, area_cm2: f64| -> Tube {
                let n_fo = js_max(1.0, js_min(4.0, (len_cm / dx_min).floor())) as usize;
                // Keep Courant number <= 0.97 even at low internal sample rates and short lengths.
                // If a 1-section fossa must stretch to dx_stable, preserve cavity volume V = A*L.
                let sim_len = js_max(len_cm, n_fo as f64 * dx_stable);
                let sim_area = if sim_len > len_cm { area_cm2 * (len_cm / sim_len) } else { area_cm2 };
                net.add_tube(
                    TubeSpec::new(name, n_fo, sim_len, Area::Uniform(sim_area))
                        .wall(Some(wall_fo))
                        .perimeter(1.3)
                        .viscous(cfg.damping),
                )
            };
            let fl = add_fossa(&mut net, "piriform_left", cfg.left_len_cm, cfg.left_area_cm2);
            let fr = add_fossa(&mut net, "piriform_right", cfg.right_len_cm, cfg.right_area_cm2);
            (fl, Some(fr))
        } else {
            // three sections where they fit the time step: a child's 1.5 cm fossa in a 64 kHz airway
            // (a 16 or 32 kHz device) had 0.49 cm sections, Courant number 1.09, and the voice rang 3x loud
            let n_fo = js_max(1.0, js_min(3.0, (2.0 * k / dx_min).floor())) as usize;
            let fossa = net.add_tube(TubeSpec::new("piriform", n_fo, 2.0 * k, Area::Uniform(0.9 * k * k)).wall(Some(WALL_SOFT)).perimeter(1.3));
            (fossa, None)
        };

        let lungs = net.add_pressure_node("lungs");
        let tr_a = 2.5 * k * k;
        // half the trachea's characteristic impedance terminates its sound. That's a value for waves,
        // not for the steady flow: at /ʃ/'s 0.5 L/s it took 4 of the lungs' 8 cmH₂O
        let r_ac = (0.5 * RHO * C_SOUND) / tr_a;
        let lung_port = net.add_port(lungs, trachea.first_node(), PortSpec::new(tr_a, 1.0).kinetic(0.0, 0.0).resistance(r_ac));
        let lung_port_excess = r_ac - LOWER_AIRWAY_R * (CM_H2O / 1000.0) / (k * k * k);
        let lung_port_coef = 1.0 - exp((-lung_port_excess * k / LOWER_AIRWAY_L) / fs);
        let glottis_spec = if let Some(al) = aero_loss
            && (al.glottis_thickness_scale != 1.0
                || al.glottis_kin != 0.37
                || al.glottis_kex != 1.0
                || al.glottis_slit_scale != 1.0)
        {
            PortSpec::new(0.0, 0.3 * k * al.glottis_thickness_scale)
                .kinetic(al.glottis_kin, al.glottis_kex)
                .slit(1.4 * k * al.glottis_slit_scale)
        } else {
            PortSpec::new(0.0, 0.3 * k).kinetic(0.37, 1.0).slit(1.4 * k)
        };
        let glottis_port = net.add_port(trachea.last_node(), pharynx.first_node(), glottis_spec);
        net.glottis_branch = Some(glottis_port);
        net.connect(pharynx.last_node(), oral.first_node());
        let velum_port = net.add_port(pharynx.last_node(), nasal.first_node(), PortSpec::new(0.0, 1.0 * k).kinetic(0.3, 0.8));
        if let (Some(cfg), Some(fr)) = (piriform, fossa_right) {
            let ph_ref = 8.8 * k * (0.55 + 0.45 * body.pharynx);
            let max_idx = (n_ph.saturating_sub(2)).max(1) as f64;
            let tap_idx = clamp(js_round((cfg.tap_cm / ph_ref) * n_ph as f64), 1.0, max_idx) as usize;
            let fossa_node = pharynx.node(tap_idx);
            net.connect(fossa_node, fossa.first_node());
            net.connect(fossa_node, fr.first_node());
        } else {
            // piriform fossae branch off ≈2.6 cm above the glottis
            let fossa_node = pharynx.node(((n_ph - 1) as f64).min(js_round((2.6 / 8.8) * n_ph as f64)) as usize);
            net.connect(fossa_node, fossa.first_node());
        }
        // Optional laryngeal extensions: laryngeal ventricle (sinus of Morgagni) & epiglottic vallecula
        let (ventricle, vallecula) = if let Some(lex) = larynx_ext {
            let vent_node = if lex.ventricle_vol_cm3 >= 0.01 {
                let vol = lex.ventricle_vol_cm3;
                // Keep 1-node cavity dx >= dx_stable for CFL safety while preserving exact volume V = A*L
                let cav_len = js_max(cbrt(vol), dx_stable);
                let cav_area = vol / cav_len;
                let vent_tube = net.add_tube(TubeSpec::new("ventricle", 1, cav_len, Area::Uniform(cav_area)).wall(Some(WALL_SOFT)).perimeter(1.2));
                // Helmholtz leapfrog stability guard: T^2 * omega_H^2 <= 1.44 (f_H <= 0.19 * fs)
                let l_min_stable = (C_SOUND * C_SOUND * lex.ventricle_neck_area_cm2) / (1.44 * fs * fs * vol);
                let neck_len_eff = js_max(lex.ventricle_neck_len_cm, l_min_stable);
                net.add_port(
                    pharynx.node(0),
                    vent_tube.first_node(),
                    PortSpec::new(lex.ventricle_neck_area_cm2, neck_len_eff).kinetic(0.0, 0.0).no_half_sections(),
                );
                Some(vent_tube.first_node())
            } else {
                None
            };
            let val_tube = if lex.vallecula_len_cm >= 0.05 {
                let len_cm = lex.vallecula_len_cm;
                let n_va = js_max(1.0, js_min(4.0, (len_cm / dx_min).floor())) as usize;
                let sim_len = js_max(len_cm, n_va as f64 * dx_stable);
                let sim_area = if sim_len > len_cm { lex.vallecula_area_cm2 * (len_cm / sim_len) } else { lex.vallecula_area_cm2 };
                let mut wall_va = WALL_SOFT;
                wall_va.resistance *= lex.vallecula_damping;
                let vt = net.add_tube(
                    TubeSpec::new("vallecula", n_va, sim_len, Area::Uniform(sim_area))
                        .wall(Some(wall_va))
                        .perimeter(1.3)
                        .viscous(lex.vallecula_damping),
                );
                let ph_ref = 8.8 * k * (0.55 + 0.45 * body.pharynx);
                let max_idx = (n_ph.saturating_sub(2)).max(1) as f64;
                let tap_idx = clamp(js_round((lex.vallecula_tap_cm / ph_ref) * n_ph as f64), 1.0, max_idx) as usize;
                net.connect(pharynx.node(tap_idx), vt.first_node());
                Some(vt)
            } else {
                None
            };
            (vent_node, val_tube)
        } else {
            (None, None)
        };
        // Optional oral vestibule Helmholtz side-cavity (cheek-teeth pocket, Stevens 1998)
        let vestibule = if let Some(oa) = oral_anatomy {
            if oa.vestibule_vol_cm3 >= 0.02 {
                let vol = oa.vestibule_vol_cm3;
                // Volume-preserving 1-node cavity with dx >= dx_stable for CFL safety
                let cav_len = js_max(cbrt(vol), dx_stable);
                let cav_area = vol / cav_len;
                let vest_tube = net.add_tube(TubeSpec::new("vestibule", 1, cav_len, Area::Uniform(cav_area)).wall(Some(WALL_SOFT)).perimeter(1.3));
                let neck_area = 0.35 * k * k;
                let neck_len = 0.40 * k;
                // Helmholtz leapfrog stability guard: T^2 * omega_H^2 <= 1.44 (f_H <= 0.19 * fs)
                let l_min_stable = (C_SOUND * C_SOUND * neck_area) / (1.44 * fs * fs * vol);
                let neck_len_eff = js_max(neck_len, l_min_stable);
                net.add_port(
                    oral.node(n_or.saturating_sub(2)),
                    vest_tube.first_node(),
                    PortSpec::new(neck_area, neck_len_eff).kinetic(0.0, 0.0).no_half_sections(),
                );
                Some(vest_tube.first_node())
            } else {
                None
            }
        } else {
            None
        };
        // Optional sublingual cavity Helmholtz side-branch (beneath tongue blade behind lower incisors)
        let sublingual = if let Some(tx) = tongue_ext {
            if tx.sublingual_vol_cm3 >= 0.02 {
                let vol = tx.sublingual_vol_cm3;
                let cav_len = js_max(cbrt(vol), dx_stable);
                let cav_area = vol / cav_len;
                let sub_tube = net.add_tube(TubeSpec::new("sublingual", 1, cav_len, Area::Uniform(cav_area)).wall(Some(wall_or)).perimeter(1.3));
                let neck_area = tx.sublingual_neck_area_cm2 * k * k;
                let neck_len = 0.35 * k;
                let l_min_stable = (C_SOUND * C_SOUND * neck_area) / (1.44 * fs * fs * vol);
                let neck_len_eff = js_max(neck_len, l_min_stable);
                net.add_port(
                    oral.node(n_or.saturating_sub(3)),
                    sub_tube.first_node(),
                    PortSpec::new(neck_area, neck_len_eff).kinetic(0.0, 0.0).no_half_sections(),
                );
                Some(sub_tube.first_node())
            } else {
                None
            }
        } else {
            None
        };
        // Paranasal sinuses (Helmholtz side-cavities) on the nasal passage
        let (sphenoid_sinus, frontal_sinus) = if let Some(nx) = nasal_ext {
            // 1) Maxillary sinus (always present, body-scaled & speaker-adjustable)
            let max_vol = 14.0 * k * k * k * nx.maxillary_vol_scale;
            let max_cav_len = js_max(cbrt(max_vol), dx_stable);
            let max_cav_area = max_vol / max_cav_len;
            let sinus = net.add_tube(TubeSpec::new("sinus", 1, max_cav_len, Area::Uniform(max_cav_area)).wall(None).perimeter(1.2)).first_node();
            let max_neck_a = 0.12 * k * k * nx.maxillary_neck_scale;
            let max_neck_l = 0.5 * k;
            let max_l_min = (C_SOUND * C_SOUND * max_neck_a) / (1.44 * fs * fs * max_vol);
            let max_neck_l_eff = js_max(max_neck_l, max_l_min);
            net.add_port(
                nasal.node(js_round(n_na as f64 * 0.45) as usize),
                sinus,
                PortSpec::new(max_neck_a, max_neck_l_eff).kinetic(0.0, 0.0).no_half_sections(),
            );

            let max_tap = n_na.saturating_sub(2).max(1);
            // 2) Sphenoid sinus (posterior nasal branch, ~1.0-2.2 kHz pole-zero pair)
            let sph_node = if nx.sphenoid_vol_cm3 >= 0.05 {
                let vol = nx.sphenoid_vol_cm3;
                let cav_len = js_max(cbrt(vol), dx_stable);
                let cav_area = vol / cav_len;
                let sph_tube = net.add_tube(TubeSpec::new("sphenoid_sinus", 1, cav_len, Area::Uniform(cav_area)).wall(Some(wall_na_eff)).perimeter(1.2));
                let neck_a = nx.sphenoid_neck_area_cm2;
                let neck_l = 0.45 * k;
                let l_min_stable = (C_SOUND * C_SOUND * neck_a) / (1.44 * fs * fs * vol);
                let neck_l_eff = js_max(neck_l, l_min_stable);
                let tap_idx = (js_round(n_na as f64 * 0.18) as usize).clamp(1, max_tap);
                net.add_port(
                    nasal.node(tap_idx),
                    sph_tube.first_node(),
                    PortSpec::new(neck_a, neck_l_eff).kinetic(0.0, 0.0).no_half_sections(),
                );
                Some(sph_tube.first_node())
            } else {
                None
            };

            // 3) Frontal sinus (anterosuperior nasal branch via nasofrontal duct, ~1.2-2.8 kHz)
            let fr_node = if nx.frontal_vol_cm3 >= 0.05 {
                let vol = nx.frontal_vol_cm3;
                let cav_len = js_max(cbrt(vol), dx_stable);
                let cav_area = vol / cav_len;
                let fr_tube = net.add_tube(TubeSpec::new("frontal_sinus", 1, cav_len, Area::Uniform(cav_area)).wall(Some(wall_na_eff)).perimeter(1.2));
                let neck_a = nx.frontal_neck_area_cm2;
                let neck_l = 0.60 * k;
                let l_min_stable = (C_SOUND * C_SOUND * neck_a) / (1.44 * fs * fs * vol);
                let neck_l_eff = js_max(neck_l, l_min_stable);
                let tap_idx = (js_round(n_na as f64 * 0.62) as usize).clamp(1, max_tap);
                net.add_port(
                    nasal.node(tap_idx),
                    fr_tube.first_node(),
                    PortSpec::new(neck_a, neck_l_eff).kinetic(0.0, 0.0).no_half_sections(),
                );
                Some(fr_tube.first_node())
            } else {
                None
            };

            (sph_node, fr_node)
        } else {
            // maxillary sinus (Helmholtz) on the nasal cavity
            let sinus = net.add_cavity("sinus", 14.0 * k * k * k, None);
            net.add_port(nasal.node(js_round(n_na as f64 * 0.45) as usize), sinus, PortSpec::new(0.12 * k * k, 0.5 * k).kinetic(0.0, 0.0).no_half_sections());
            (None, None)
        };
        let rad_lips = net.add_radiation(oral.last_node());
        let rad_nose = net.add_radiation(nasal.last_node());
        net.finalize();
        if let Some(rx) = radiation_ext {
            if rx.lip_inertance_scale != 1.0 || rx.lip_resistance_scale != 1.0 {
                net.set_radiation_scale(rad_lips, rx.lip_inertance_scale, rx.lip_resistance_scale);
            }
            if rx.baffle_strength > 0.0 || rx.nostril_delay_cm > 0.0 || rx.nostril_gain != 1.0 {
                net.set_head_radiation(rad_lips, rad_nose, rx.head_radius_cm, rx.baffle_strength, rx.nostril_delay_cm, rx.nostril_gain);
            }
        }
        HumanAirway {
            net,
            tract,
            body,
            trachea,
            pharynx,
            oral,
            nasal,
            fossa,
            fossa_right,
            piriform,
            ventricle,
            vallecula,
            larynx_ext,
            vestibule,
            oral_anatomy,
            wall_ext,
            radiation_ext,
            sphenoid_sinus,
            frontal_sinus,
            nasal_ext,
            sublingual,
            tongue_ext,
            aero_loss,
            tract_profile,
            lungs,
            lung_port,
            lung_port_excess,
            lung_port_coef,
            glottis_port,
            velum_port,
            rad_lips,
            rad_nose,
            n_ph,
            n_or,
            ph_areas: vec![0.0; n_ph],
            or_areas: vec![0.0; n_or],
            ph_min: vec![0.0; n_ph],
            or_min: vec![0.0; n_or],
            frame: None,
            ph_len: 8.8,
            or_len: 8.3,
            dx_stable,
            noise_gain: NoiseGains { glottis: 3.2e-6, constriction: 1.364e-6, teeth: 3.0e-6 },
            glottis_noise_lp_hz: 3500.0,
            glottis_noise_hp_hz: 300.0,
            glottis_noise_phase_mod: false,
            max_area_rate: 45.0,
            area_rate_gain: 40.0,
            seal_rate: 5.0,
            seal_lo: 0.03,
            seal_hi: 0.4,
            seal_ease: 0.03,
            lip_open_rate: 7.0,
            base: None,
            base_dt: 0.0,
            noise_list: Vec::with_capacity(8),
            scratch_frame: HumanFrame::with_capacity(),
        }
    }

    /// Internal branch index helpers
    #[inline]
    pub fn branch_of(&self, t: Tube, i: isize) -> usize {
        t.branch(i.clamp(0, t.n as isize - 2) as usize)
    }

    /// Geometry → targets for the next block. `dt > 0` enables slew limiting.
    pub fn apply(&mut self, a: &HumanArtic, dt: f64) -> &HumanFrame {
        if dt > 0.0 {
            let base = self.base.get_or_insert_with(|| [vec![0.0; self.n_ph], vec![0.0; self.n_or], vec![0.0; self.n_ph], vec![0.0; self.n_or]]);
            base[0].copy_from_slice(&self.ph_areas);
            base[1].copy_from_slice(&self.or_areas);
            base[2].copy_from_slice(&self.ph_min);
            base[3].copy_from_slice(&self.or_min);
        }
        self.base_dt = dt;
        self.commit(a, dt)
    }

    /// Recompute the geometry within the same control step (after a contact correction moved an
    /// articulator), still slew-limited against the areas the step started from: re-applying
    /// without the limit let closures appear within one block, a pressure and output spike.
    pub fn reapply(&mut self, a: &HumanArtic) -> &HumanFrame {
        self.commit(a, self.base_dt)
    }

    fn commit(&mut self, a: &HumanArtic, dt: f64) -> &HumanFrame {
        // compute into the frame kept from last time (its buffers are reused)
        let mut f = self.frame.take().unwrap_or_else(|| core::mem::take(&mut self.scratch_frame));
        self.tract.compute(a, &mut f);
        let (ph_len, or_len) = self.tract.resample(a, &f, &mut self.ph_areas, &mut self.or_areas, Some(&mut self.ph_min), Some(&mut self.or_min));
        if dt > 0.0
            && let Some(base) = &self.base
        {
            // both section areas and sub-section minima are rate-limited: the minima set the jet
            // (Borda–Carnot) losses ∝ 1/A², so a fast drop chokes the flow within a block
            // rate limit grows with cross-section: wide cavities reshape fast, narrow constrictions
            // (lateral extent ~1–2 cm) open and close at physiological rates (sets burst sharpness)
            let k2 = self.body.scale * self.body.scale;
            let open_r = self.max_area_rate * k2;
            let gain = self.area_rate_gain;
            let seal_r = self.seal_rate * k2;
            let lo = self.seal_lo * k2;
            let hi = self.seal_hi * k2;
            let ease = self.seal_ease * k2;
            // closing rate at area A: the release rate eased down to the seal rate near contact,
            // and in the last part slowing with √A, so the area (and the jet through it, ∝ A) comes
            // to rest at the seal instead of stopping dead: at a constant rate the flow's slope
            // dropped to zero at once, a step in the radiated pressure (an audible click)
            let close_r = |area: f64| -> f64 {
                if area < ease {
                    return seal_r * sqrt(js_max(0.0, area) / ease);
                }
                let u = if area <= lo {
                    0.0
                } else if area >= hi {
                    1.0
                } else {
                    (area - lo) / (hi - lo)
                };
                seal_r + (open_r - seal_r) * u * u * (3.0 - 2.0 * u)
            };
            let lip_r = self.lip_open_rate * k2;
            // opening rate of section i at area A: the sections ahead of the teeth are the lips'
            let open_rate = |i: usize, lips_from: usize, area: f64| -> f64 { if i < lips_from { open_r } else { lip_r + (open_r - lip_r) * smooth(lo, 2.0 * lo, area) } };
            let clamp_arr = |cur: &mut [f64], old: &[f64], mins: &mut [f64], old_mins: &[f64], lips_from: usize| {
                for i in 0..cur.len() {
                    let d = cur[i] - old[i];
                    if d > 0.0 {
                        let lim = (open_rate(i, lips_from, old[i]) + gain * cur[i]) * dt;
                        if d > lim {
                            cur[i] = old[i] + lim;
                        }
                    } else {
                        let lim = (close_r(old[i]) + gain * old[i]) * dt;
                        if d < -lim {
                            cur[i] = old[i] - lim;
                        }
                    }
                    let dm = mins[i] - old_mins[i];
                    if dm > 0.0 {
                        let lim_m = (open_rate(i, lips_from, old_mins[i]) + gain * mins[i]) * dt;
                        if dm > lim_m {
                            mins[i] = old_mins[i] + lim_m;
                        }
                    } else {
                        let lim_m = (close_r(old_mins[i]) + gain * old_mins[i]) * dt;
                        if dm < -lim_m {
                            mins[i] = old_mins[i] - lim_m;
                        }
                    }
                    if mins[i] > cur[i] {
                        mins[i] = cur[i];
                    }
                    if mins[i] < 0.0 {
                        mins[i] = 0.0;
                    }
                }
            };
            clamp_arr(&mut self.ph_areas, &base[0], &mut self.ph_min, &base[2], usize::MAX);
            let lips_from = (self.or_areas.len() as f64 * (1.0 - (f.lip_s - f.teeth_s) / or_len)) as usize;
            clamp_arr(&mut self.or_areas, &base[1], &mut self.or_min, &base[3], lips_from);
        }
        // A pose past the expected extremes (the tongue pressed into the floor of the mouth moves
        // the pharynx/oral split forward: issue #50, a 5.3 cm oral tube) made sections shorter than
        // one time step allows: Courant number 1.24, a self-oscillating airway that squealed at the
        // limiter with the voice off. Such a tube is stretched instead; poses in range are unchanged.
        // Only the network gets the stretch: ph_len/or_len stay anatomical, since the noise sources
        // (against the teeth) and the UI's overlays map sections to places in the head with them.
        self.ph_len = ph_len;
        self.or_len = or_len;
        let ph_sim = js_max(ph_len, self.n_ph as f64 * self.dx_stable);
        let or_sim = js_max(or_len, self.n_or as f64 * self.dx_stable);
        self.net.set_tube_targets(self.pharynx, &self.ph_areas, Some(ph_sim), Some(&self.ph_min));
        self.net.set_tube_targets(self.oral, &self.or_areas, Some(or_sim), Some(&self.or_min));
        self.net.set_port_target(self.velum_port, f.velum_port);
        self.update_noise(&f);
        self.frame = Some(f);
        self.frame.as_ref().unwrap()
    }

    /// Register turbulence sources: glottis, narrowest supraglottal constriction, teeth obstacle.
    fn update_noise(&mut self, f: &HumanFrame) {
        let g = self.noise_gain;
        let mut list = core::mem::take(&mut self.noise_list);
        list.clear();
        // aspiration: jet from the glottis hits the epilarynx/ventricular region
        list.push(
            NoiseSpec::new(self.glottis_port, self.branch_of(self.pharynx, 1), self.branch_of(self.trachea, self.trachea.n as isize - 2), g.glottis)
                .band(self.glottis_noise_lp_hz, self.glottis_noise_hp_hz)
                .phase_modulated(self.glottis_noise_phase_mod),
        );
        // narrowest open point in pharynx+oral (global position index p over concatenated tubes)
        let (n_ph, n_or) = (self.n_ph, self.n_or);
        let mut min_a = f64::INFINITY;
        let mut min_i: isize = -1;
        for i in 0..n_ph + n_or {
            let area = if i < n_ph { self.ph_min[i] } else { self.or_min[i - n_ph] };
            if area > 0.0 && area < min_a {
                min_a = area;
                min_i = i as isize;
            }
        }
        // narrowest open point: its jet makes frication noise. Every weight below is a smooth function
        // of geometry so sources fade in/out instead of toggling (toggling = audible noise bursts).
        let k2 = self.body.scale * self.body.scale;
        let w_area = if min_i >= 0 { 1.0 - smooth(0.35 * k2, 0.9 * k2, min_a) } else { 0.0 };
        if w_area > 0.0 {
            let n_ph_i = n_ph as isize;
            let n_tot = (n_ph + n_or) as isize;
            let dx_ph = self.ph_len / n_ph as f64;
            let dx_or = self.or_len / n_or as f64;
            let to_branch = |gi: isize| -> isize {
                if gi < n_ph_i {
                    self.branch_of(self.pharynx, gi) as isize
                } else if gi == n_ph_i {
                    -1
                } else {
                    self.branch_of(self.oral, gi - n_ph_i) as isize
                }
            };
            let dx = if min_i < n_ph_i { dx_ph } else { dx_or };
            let off = js_max(1.0, js_round((0.9 * self.body.scale) / dx)) as isize;
            let src = to_branch(min_i.min(n_tot - 2));
            let fwd = to_branch((n_tot - 2).min(min_i + off));
            let bwd = to_branch(0.max(min_i - off));
            if src >= 0 && fwd >= 0 && bwd >= 0 {
                list.push(NoiseSpec::new(src as usize, fwd as usize, bwd as usize, g.constriction * w_area).band(2600.0, 350.0));
                // obstacle source: a narrow anterior jet impinging on the incisors (sibilants)
                let s_min = if min_i < n_ph_i { (min_i as f64 + 0.5) * dx_ph } else { self.ph_len + ((min_i - n_ph_i) as f64 + 0.5) * dx_or };
                let behind = (f.teeth_s - s_min) / self.body.scale;
                // a jet that leaves its channel at the teeth doesn't strike them: /θ/'s narrowest section
                // sits 0.7-0.9 cm behind them, /s/'s 1.8-1.9 (hill-climb log, experiment 30)
                let w_dist = smooth(1.0, 1.5, behind) * (1.0 - smooth(2.6, 4.0, behind));
                let w_jet = 1.0 - smooth(0.2 * k2, 0.5 * k2, min_a);
                let wt = w_dist * w_jet;
                if wt > 1e-3 {
                    let teeth_i = n_ph_i + js_min((n_or - 2) as f64, js_max(0.0, js_round((f.teeth_s - self.ph_len) / dx_or))) as isize;
                    let tb = to_branch(teeth_i);
                    if tb >= 0 {
                        // the band follows the jet as it reaches the teeth: within its core the jet's
                        // own speed and diameter; past it a wider eddy, slowed as v·D/δ. So /s/ reaches
                        // higher than /ʃ/, and a stop's narrow first opening is no brighter than the
                        // channel it opens into. The Re² law sets the source's power, so a wider band
                        // spreads it thinner.
                        let a_jet = js_max(self.net.branch_area[src as usize], 1e-6);
                        let v_jet = self.net.u[src as usize].abs() / a_jet;
                        let d_jet = 2.0 * sqrt(a_jet / PI);
                        let eddy = js_max(d_jet, JET_SPREAD * (f.teeth_s - s_min));
                        let top = TEETH_STROUHAL * (v_jet * d_jet / (eddy * eddy));
                        let spread = sqrt(TEETH_LEVEL_HZ / js_max(top, TEETH_HIGHPASS_HZ));
                        list.push(NoiseSpec::new(src as usize, tb as usize, bwd as usize, g.teeth * wt * spread).band(top, TEETH_HIGHPASS_HZ));
                    }
                }
            }
        }
        self.net.set_noise_sources(&list);
        self.noise_list = list;
    }
}

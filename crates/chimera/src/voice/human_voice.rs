//! Real-time human voice: lungs → parametric glottis → articulated airway, rendered at an
//! oversampled internal rate and decimated. The same code renders in real time (the browser's
//! AudioWorklet, a DAW's audio thread) and offline, sample for sample.

use super::human_airway::{AirwayExtensions, HumanAirway, LarynxExtConfig, OralAnatomyConfig, PiriformConfig};
use crate::airway::decimator::Decimator;
use crate::anatomy::geom::Vec2;
use crate::anatomy::human::{ArticKey, ArticPatch, BODY_MALE, HumanBody, N_ARTIC, NEUTRAL};
use crate::control::articulators::ArticulatorBank;
use crate::control::score::{Blended, ControlKey, Gesture, GestureScore, Label, N_CONTROL};
use crate::math::{PI, clamp, exp, js_max, js_min, js_sign, js_trunc_i32, pow, smoothstep, sqrt, tanh};
use crate::physics::CM_H2O;
use crate::sources::glottis::{GlottisExtConfig, MucosalWaveConfig, RegisterExtConfig, register_blend};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceSource {
    /// target fundamental frequency (Hz)
    pub f0: f64,
    /// pitch glide time constant (s)
    pub glide: f64,
    /// lung pressure while breathing out (cmH2O); negative = ingressive
    pub pressure: f64,
    /// 0..1 breathy (abducted, chink)
    pub breathiness: f64,
    /// 0 lax … 1 pressed
    pub tension: f64,
    /// vocal fry 0..1
    pub fry: f64,
    /// jitter / shimmer / period doubling 0..1
    pub roughness: f64,
    pub vibrato_depth: f64,
    pub vibrato_rate: f64,
    /// random pitch drift (cents)
    pub drift: f64,
    /// false → whisper (no fold vibration)
    pub voiced: bool,
    /// 0 dark … 1 bright: how abruptly the folds close, at any tension. The default (0.25) leaves
    /// it to tension; it sits low because a spoken or sung voice already closes nearly as softly as
    /// the model can, so there is little room to darken and a lot to brighten.
    #[serde(default = "default_brightness")]
    pub brightness: f64,
}

fn default_brightness() -> f64 {
    DEFAULT_SOURCE.brightness
}

/// `pressure` 7.2 holds what the folds read in vowels, 7.1-7.2 cmH₂O, once the lungs' port stopped taking
/// its 0.8 (hill-climb log, experiment 30).
pub const DEFAULT_SOURCE: VoiceSource = VoiceSource { f0: 110.0, glide: 0.06, pressure: 7.2, breathiness: 0.15, tension: 0.5, fry: 0.0, roughness: 0.1, vibrato_depth: 0.0, vibrato_rate: 6.0, drift: 5.0, voiced: true, brightness: 0.25 };

/// Vocal effort from the lung pressure (cmH₂O). The folds read 0.8 less than the lungs while the
/// lungs' port took its share, so `(lungs − 3)/10` was this law on the same folds' pressure. The port's fix
/// moves neither the folds' pressure nor their effort (hill-climb log, experiment 32).
fn effort_at(pressure: f64) -> f64 {
    clamp((pressure.abs() - 2.2) / 10.0, 0.0, 1.0)
}

/// `Partial<VoiceSource>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SourcePatch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub f0: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glide: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pressure: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub breathiness: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tension: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fry: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub roughness: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vibrato_depth: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vibrato_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voiced: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub brightness: Option<f64>,
}

impl SourcePatch {
    pub fn f0(f0: f64) -> Self {
        SourcePatch { f0: Some(f0), ..Default::default() }
    }
    /// `Object.assign(source, patch)`
    pub fn apply(&self, s: &mut VoiceSource) {
        macro_rules! set {
            ($($f:ident),*) => { $( if let Some(x) = self.$f { s.$f = x; } )* };
        }
        set!(f0, glide, pressure, breathiness, tension, fry, roughness, vibrato_depth, vibrato_rate, drift, voiced, brightness);
    }
    pub fn merge(&mut self, o: &SourcePatch) {
        macro_rules! set {
            ($($f:ident),*) => { $( if o.$f.is_some() { self.$f = o.$f; } )* };
        }
        set!(f0, glide, pressure, breathiness, tension, fry, roughness, vibrato_depth, vibrato_rate, drift, voiced, brightness);
    }
    pub fn from_source(s: &VoiceSource) -> Self {
        SourcePatch {
            f0: Some(s.f0),
            glide: Some(s.glide),
            pressure: Some(s.pressure),
            breathiness: Some(s.breathiness),
            tension: Some(s.tension),
            fry: Some(s.fry),
            roughness: Some(s.roughness),
            vibrato_depth: Some(s.vibrato_depth),
            vibrato_rate: Some(s.vibrato_rate),
            drift: Some(s.drift),
            voiced: Some(s.voiced),
            brightness: Some(s.brightness),
        }
    }
}

/// Speaker-level vocal-tract resonance offsets persisted across sung/spoken gestures (Stage 2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ResonanceBias {
    /// baseline velopharyngeal port opening (cm², 0..0.45) for nasal resonance
    pub velum: f64,
    /// larynx height offset (cm, -1.2..1.2; + brighter/shorter pharynx, - darker/deeper)
    pub larynx: f64,
    /// epilaryngeal narrowing offset (0..0.85; singer's formant / mask ring at 2.5-3.5 kHz)
    pub epilarynx: f64,
    /// ventricular-fold narrowing offset (0..0.6; throat depth/edge)
    pub ventricular: f64,
    /// lip spreading bias (-0.35..0.35; + smiling/bright, - rounded/dark)
    pub lip_width: f64,
}

/// Direct physical overrides on the parametric vocal-fold model (Stage 3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct GlottisOverride {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open_quotient: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skew: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub closure_sharpness: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jitter: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shimmer: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drift: Option<f64>,
}

/// Expressive singing dynamics: smooth breath attack/release, natural pitch portamento,
/// and continuous time-varying F0 / subglottal pressure control curves (Round 13).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ExpressionConfig {
    /// Breath gate attack time constant (s, 0.008..0.18, default 0.025 = legacy).
    #[serde(alias = "breath_attack_s")]
    pub breath_attack_s: f64,
    /// Score-driven breath release time constant (s, 0.015..0.28, default 0.020 = legacy).
    #[serde(alias = "breath_release_s")]
    pub breath_release_s: f64,
    /// Score pitch portamento/glide time constant (s, 0.005..0.18, default 0.030 = legacy).
    #[serde(alias = "pitch_glide_s")]
    pub pitch_glide_s: f64,
    /// Short rest bridging threshold in `render notes` (s, 0.0..0.40, default 0.0 = legacy).
    /// Rests <= legato_gap_s extend the preceding note smoothly on one continuous breath.
    #[serde(alias = "legato_gap_s")]
    pub legato_gap_s: f64,
}

impl Default for ExpressionConfig {
    fn default() -> Self {
        ExpressionConfig {
            breath_attack_s: 0.025,
            breath_release_s: 0.020,
            pitch_glide_s: 0.030,
            legato_gap_s: 0.0,
        }
    }
}

impl ExpressionConfig {
    pub fn clamped(self) -> Self {
        ExpressionConfig {
            breath_attack_s: clamp(self.breath_attack_s, 0.008, 0.18),
            breath_release_s: clamp(self.breath_release_s, 0.015, 0.28),
            pitch_glide_s: clamp(self.pitch_glide_s, 0.005, 0.18),
            legato_gap_s: clamp(self.legato_gap_s, 0.0, 0.40),
        }
    }
}

/// Speaker-specific biomechanical articulatory space calibration, Maeda (1990) cross-axis
/// muscle synergies, and generalized Sundberg (1987) high-F0 vowel modification (copertura; Round 15).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ArticCalConfig {
    /// Independent tongue-body horizontal excursion scale about NEUTRAL (0.40..1.80, default 1.0).
    #[serde(alias = "tb_x_scale")]
    pub tb_x_scale: f64,
    /// Independent tongue-body vertical excursion scale about NEUTRAL (0.40..1.80, default 1.0).
    #[serde(alias = "tb_y_scale")]
    pub tb_y_scale: f64,
    /// Independent jaw opening excursion scale about NEUTRAL (0.40..1.80, default 1.0).
    #[serde(alias = "jaw_scale")]
    pub jaw_scale: f64,
    /// Independent lip aperture excursion scale about NEUTRAL (0.35..1.85, default 1.0).
    #[serde(alias = "lip_ap_scale")]
    pub lip_ap_scale: f64,
    /// Speaker resting lip-aperture offset on open vowels (cm, -0.65..0.85, default 0.0).
    /// Smoothly gated by open aperture so bilabial stops/nasals still seal cleanly.
    #[serde(alias = "lip_ap_bias")]
    pub lip_ap_bias: f64,
    /// Independent lip protrusion/rounding excursion scale about NEUTRAL (0.00..2.00, default 1.0).
    #[serde(alias = "lip_prot_scale")]
    pub lip_prot_scale: f64,
    /// Speaker resting lip-protrusion offset (cm, -0.30..0.85, default 0.0).
    #[serde(alias = "lip_prot_bias")]
    pub lip_prot_bias: f64,
    /// Mandible-to-tongue-body horizontal biomechanical synergy (Maeda 1990; -0.80..0.80, default 0.0).
    /// Adds `jaw_to_tb_x * (jaw - NEUTRAL.jaw)` to `tb_x`.
    #[serde(alias = "jaw_to_tb_x")]
    pub jaw_to_tb_x: f64,
    /// Vowel-quadrilateral front/back-to-height tilt synergy (-0.80..0.80, default 0.0).
    /// Adds `back_to_tb_y * (tb_x - NEUTRAL.tb_x)` to `tb_y`.
    #[serde(alias = "back_to_tb_y")]
    pub back_to_tb_y: f64,
    /// Back-vowel lip-protrusion rounding synergy (-0.80..0.80, default 0.0).
    /// Adds `back_to_lip_prot * max(0, NEUTRAL.tb_x - tb_x)` to `lip_prot`.
    #[serde(alias = "back_to_lip_prot")]
    pub back_to_lip_prot: f64,
    /// Back-vowel lip-aperture narrowing/widening synergy (-0.80..0.80, default 0.0).
    /// Adds `back_to_lip_ap * max(0, NEUTRAL.tb_x - tb_x)` to `lip_ap` (gated on open lips).
    #[serde(alias = "back_to_lip_ap")]
    pub back_to_lip_ap: f64,
    /// Open-vowel aryepiglottic twang coupling (-0.55..0.55, default 0.0).
    /// Adds `open_to_epilarynx * (jaw - NEUTRAL.jaw)` to `epilarynx`.
    #[serde(alias = "open_to_epilarynx")]
    pub open_to_epilarynx: f64,
    /// High-F0 vowel modification (copertura) onset frequency (Hz, 240.0..480.0, default 330.0).
    #[serde(alias = "f0_tune_start_hz")]
    pub f0_tune_start_hz: f64,
    /// High-F0 tongue-body vertical shift above `f0_tune_start_hz` (cm, -0.80..0.80, default 0.0).
    #[serde(alias = "f0_tune_tb_y")]
    pub f0_tune_tb_y: f64,
    /// High-F0 lip protrusion modification above `f0_tune_start_hz` (cm, -0.60..0.80, default 0.0).
    #[serde(alias = "f0_tune_lip_prot")]
    pub f0_tune_lip_prot: f64,
    /// High-F0 lip aperture modification above `f0_tune_start_hz` (cm, -0.60..0.80, default 0.0; gated on open lips).
    #[serde(alias = "f0_tune_lip_ap")]
    pub f0_tune_lip_ap: f64,
    /// High-F0 smooth larynx height shift above `f0_tune_start_hz` (cm, -0.80..0.80, default 0.0).
    #[serde(alias = "f0_tune_larynx")]
    pub f0_tune_larynx: f64,
}

impl Default for ArticCalConfig {
    fn default() -> Self {
        ArticCalConfig {
            tb_x_scale: 1.0,
            tb_y_scale: 1.0,
            jaw_scale: 1.0,
            lip_ap_scale: 1.0,
            lip_ap_bias: 0.0,
            lip_prot_scale: 1.0,
            lip_prot_bias: 0.0,
            jaw_to_tb_x: 0.0,
            back_to_tb_y: 0.0,
            back_to_lip_prot: 0.0,
            back_to_lip_ap: 0.0,
            open_to_epilarynx: 0.0,
            f0_tune_start_hz: 330.0,
            f0_tune_tb_y: 0.0,
            f0_tune_lip_prot: 0.0,
            f0_tune_lip_ap: 0.0,
            f0_tune_larynx: 0.0,
        }
    }
}

impl ArticCalConfig {
    pub fn clamped(self) -> Self {
        ArticCalConfig {
            tb_x_scale: clamp(self.tb_x_scale, 0.40, 1.80),
            tb_y_scale: clamp(self.tb_y_scale, 0.40, 1.80),
            jaw_scale: clamp(self.jaw_scale, 0.40, 1.80),
            lip_ap_scale: clamp(self.lip_ap_scale, 0.35, 1.85),
            lip_ap_bias: clamp(self.lip_ap_bias, -0.65, 0.85),
            lip_prot_scale: clamp(self.lip_prot_scale, 0.00, 2.00),
            lip_prot_bias: clamp(self.lip_prot_bias, -0.30, 0.85),
            jaw_to_tb_x: clamp(self.jaw_to_tb_x, -0.80, 0.80),
            back_to_tb_y: clamp(self.back_to_tb_y, -0.80, 0.80),
            back_to_lip_prot: clamp(self.back_to_lip_prot, -0.80, 0.80),
            back_to_lip_ap: clamp(self.back_to_lip_ap, -0.80, 0.80),
            open_to_epilarynx: clamp(self.open_to_epilarynx, -0.55, 0.55),
            f0_tune_start_hz: clamp(self.f0_tune_start_hz, 240.0, 480.0),
            f0_tune_tb_y: clamp(self.f0_tune_tb_y, -0.80, 0.80),
            f0_tune_lip_prot: clamp(self.f0_tune_lip_prot, -0.60, 0.80),
            f0_tune_lip_ap: clamp(self.f0_tune_lip_ap, -0.60, 0.80),
            f0_tune_larynx: clamp(self.f0_tune_larynx, -0.80, 0.80),
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.tb_x_scale != 1.0
            || self.tb_y_scale != 1.0
            || self.jaw_scale != 1.0
            || self.lip_ap_scale != 1.0
            || self.lip_ap_bias != 0.0
            || self.lip_prot_scale != 1.0
            || self.lip_prot_bias != 0.0
            || self.jaw_to_tb_x != 0.0
            || self.back_to_tb_y != 0.0
            || self.back_to_lip_prot != 0.0
            || self.back_to_lip_ap != 0.0
            || self.open_to_epilarynx != 0.0
            || self.f0_tune_tb_y != 0.0
            || self.f0_tune_lip_prot != 0.0
            || self.f0_tune_lip_ap != 0.0
            || self.f0_tune_larynx != 0.0
    }
}

pub const SCOPE_POINTS: usize = 256;
const SCOPE_LEN: usize = 4096;

/// Fixed-size telemetry snapshot (~60 Hz) for visuals. Buffers are reused between snapshots.
#[derive(Clone, Debug, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceTelemetry {
    pub artic: Vec<f32>,
    pub ph_areas: Vec<f32>,
    pub or_areas: Vec<f32>,
    pub ph_len: f64,
    pub or_len: f64,
    pub pressure_rms: Vec<f32>,
    pub flow: Vec<f32>,
    pub velum_port: f64,
    pub glottal_area: Vec<f32>,
    pub glottal_flow: Vec<f32>,
    pub f0: f64,
    pub voicing: f64,
    pub p_lung: f64,
    pub out_rms: f64,
    pub noise_level: f64,
    pub noise_node: i32,
    pub gate: f64,
    /// voice clock (s) for score playheads
    pub clock: f64,
    /// labels of gestures active now (at most 4)
    pub active: Vec<Label>,
}

#[derive(Clone, Debug)]
pub struct HumanVoice {
    pub fs_out: f64,
    pub m: usize,
    pub fs: f64,
    pub airway: HumanAirway,
    pub glottis: crate::sources::glottis::ParametricGlottis,
    pub artic: ArticulatorBank,
    pub source: VoiceSource,
    dec: Decimator,
    /// internal samples per control step
    ctrl_every: usize,
    ctrl_counter: i64,
    /// breath gate 0..1 (note on/off)
    pub gate: f64,
    gate_target: f64,
    /// time left (s) during which a release of the gate follows the score's own breath ramp
    score_breath_hold: f64,
    p_lung: f64,
    /// lung pressure applied this sample, ramped toward `p_lung` across the control block
    p_lung_now: f64,
    p_lung_step: f64,
    /// the lung port's flow below its corner (cm³/s)
    lung_flow: f64,
    f0: f64,
    pub output_gain: f64,
    dc_x: f64,
    dc_y: f64,
    dc_coef: f64,
    // telemetry accumulators
    rms_acc: Vec<f64>,
    rms_count: u32,
    flow_sm: Vec<f64>,
    scope_area: Vec<f32>,
    scope_flow: Vec<f32>,
    scope_pos: usize,
    cycle_starts: [usize; 8],
    cycle_idx: usize,
    last_phase: f64,
    out_acc: f64,
    out_count: u32,
    sub: u32,
    /// gestural score and voice clock (s)
    pub score: GestureScore,
    pub clock: f64,
    blend: [Blended; N_CONTROL],
    base_abduction: f64,
    base_closure: f64,
    score_f0: Option<f64>,
    lim_env: f64,
    lim_hold: i64,
    lim_hold_n: i64,
    lim_release: f64,
    /// tissue may compress this far (cm) before the palate stops the articulator
    pub max_penetration: f64,
    /// speaker-level vocal-tract resonance offsets (Stage 2)
    pub resonance_bias: ResonanceBias,
    /// direct physical glottis overrides (Stage 3)
    pub glottis_override: GlottisOverride,
    /// speaker-specific vocal-fold dynamics, chink, asymmetry, coupling & jet noise (Round 04)
    pub glottis_ext: GlottisExtConfig,
    /// speaker-specific oral/palatal anatomy, tongue/jaw habits & F0-jaw tuning (Round 06)
    pub oral_anatomy: Option<OralAnatomyConfig>,
    /// F0-coupled vocal register biomechanics (M1<->M2) & LF return phase Ta (Round 11)
    pub register_ext: Option<RegisterExtConfig>,
    /// Phase-locked 2-margin vertical mucosal-wave glottis & C1 LF return knee (Round 19)
    pub mucosal_wave: Option<MucosalWaveConfig>,
    /// Speaker-specific articulatory space calibration, Maeda synergies & high-F0 copertura (Round 15)
    pub artic_cal: Option<ArticCalConfig>,
    /// Expressive singing dynamics: breath attack/release, pitch portamento, legato gap (Round 13)
    pub expression: ExpressionConfig,
    /// Optional continuous time-varying F0 curve `(t_sec, f0_hz)` sorted by time (zero-alloc render)
    f0_curve: Vec<(f64, f64)>,
    f0_cursor: usize,
    /// Optional continuous subglottal pressure envelope `(t_sec, pressure_scale)` sorted by time
    pressure_curve: Vec<(f64, f64)>,
    pressure_cursor: usize,
}

/// How many times the airway is oversampled at this output rate: the smallest factor that puts
/// the simulation above 60 kHz (2× at 44.1 and 48 kHz, 1× at 88.2 and 96 kHz). The tubes keep a
/// minimum section count, so a lower simulation rate makes the sections shorter than one step of
/// sound and the airway blows up: at 2× a 16 kHz output (a Bluetooth headset's) went NaN within a
/// second, and 24 kHz ran at the limiter ceiling (issue #33).
pub fn oversample_for(fs_out: f64) -> usize {
    js_max(1.0, (60000.0 / fs_out).floor() + 1.0) as usize
}

impl HumanVoice {
    /// A voice rendering at `fs_out`, simulating at `fs_out · oversample`.
    pub fn new(fs_out: f64, body: HumanBody, oversample: usize) -> Self {
        Self::new_with_extensions(fs_out, body, oversample, None, None)
    }

    /// A voice rendering at `fs_out` with optional bilateral asymmetric piriform fossae.
    pub fn new_with_piriform(fs_out: f64, body: HumanBody, oversample: usize, piriform: Option<PiriformConfig>) -> Self {
        Self::new_with_extensions(fs_out, body, oversample, piriform, None)
    }

    /// A voice rendering at `fs_out` with optional bilateral piriform fossae and laryngeal
    /// extensions (epilarynx length/area, laryngeal ventricle, epiglottic vallecula).
    pub fn new_with_extensions(
        fs_out: f64,
        body: HumanBody,
        oversample: usize,
        piriform: Option<PiriformConfig>,
        larynx_ext: Option<LarynxExtConfig>,
    ) -> Self {
        Self::new_with_anatomy(fs_out, body, oversample, piriform, larynx_ext, None)
    }

    /// A voice rendering at `fs_out` with optional bilateral piriform fossae, laryngeal
    /// extensions, and speaker oral/tongue/palatal arch anatomy.
    pub fn new_with_anatomy(
        fs_out: f64,
        body: HumanBody,
        oversample: usize,
        piriform: Option<PiriformConfig>,
        larynx_ext: Option<LarynxExtConfig>,
        oral_anatomy: Option<OralAnatomyConfig>,
    ) -> Self {
        Self::new_with_config(
            fs_out,
            body,
            oversample,
            AirwayExtensions { piriform, larynx_ext, oral_anatomy, ..Default::default() },
        )
    }

    /// A voice rendering at `fs_out` with full optional speaker airway/wall extensions.
    pub fn new_with_config(fs_out: f64, body: HumanBody, oversample: usize, ext: AirwayExtensions) -> Self {
        let m = oversample;
        let fs = fs_out * m as f64;
        let oral_anatomy = ext.oral_anatomy.map(OralAnatomyConfig::clamped);
        let airway = HumanAirway::new_with_config(fs, body, ext);
        let n_tract = airway.n_ph + airway.n_or;
        let mut v = HumanVoice {
            fs_out,
            m,
            fs,
            airway,
            glottis: crate::sources::glottis::ParametricGlottis::new(fs),
            artic: ArticulatorBank::new(),
            source: DEFAULT_SOURCE,
            dec: Decimator::new(m),
            ctrl_every: 64 * m,
            ctrl_counter: 0,
            gate: 0.0,
            gate_target: 0.0,
            score_breath_hold: 0.0,
            p_lung: 0.0,
            p_lung_now: 0.0,
            p_lung_step: 0.0,
            lung_flow: 0.0,
            f0: DEFAULT_SOURCE.f0,
            output_gain: 5.5e-7,
            dc_x: 0.0,
            dc_y: 0.0,
            dc_coef: exp((-2.0 * PI * 25.0) / fs_out),
            rms_acc: vec![0.0; n_tract],
            rms_count: 0,
            flow_sm: vec![0.0; n_tract],
            scope_area: vec![0.0; SCOPE_LEN],
            scope_flow: vec![0.0; SCOPE_LEN],
            scope_pos: 0,
            cycle_starts: [0; 8],
            cycle_idx: 0,
            last_phase: 0.0,
            out_acc: 0.0,
            out_count: 0,
            sub: 0,
            score: GestureScore::new(),
            clock: 0.0,
            blend: [Blended::default(); N_CONTROL],
            base_abduction: 0.0,
            base_closure: 0.0,
            score_f0: None,
            lim_env: 0.0,
            lim_hold: 0,
            lim_hold_n: crate::math::js_round(0.025 * fs_out) as i64,
            lim_release: exp(-1.0 / (0.2 * fs_out)),
            max_penetration: 0.1,
            resonance_bias: ResonanceBias::default(),
            glottis_override: GlottisOverride::default(),
            glottis_ext: GlottisExtConfig::default(),
            oral_anatomy,
            register_ext: None,
            mucosal_wave: None,
            artic_cal: None,
            expression: ExpressionConfig::default(),
            f0_curve: Vec::new(),
            f0_cursor: 0,
            pressure_curve: Vec::new(),
            pressure_cursor: 0,
        };
        let x = v.artic.x;
        v.airway.apply(&x, 0.0);
        v.airway.net.snap_to_targets();
        // a level match: at their higher f0 smaller bodies radiate more for the same flow, since the
        // output is the flow's derivative (a ramp from the adult female's scale up to the adult
        // male's, so blended bodies have no step)
        let sc = v.airway.body.scale;
        v.output_gain *= if sc >= 1.0 {
            1.0
        } else if sc <= 0.9 {
            0.875
        } else {
            0.875 + 0.125 * (sc - 0.9) / 0.1
        };
        v.apply_source();
        v
    }

    /// The defaults the browser uses: male body, oversampled by [`oversample_for`].
    pub fn with_defaults(fs_out: f64) -> Self {
        Self::new(fs_out, BODY_MALE, oversample_for(fs_out))
    }

    pub fn set_articulation(&mut self, values: &ArticPatch, tip_free: Option<bool>) {
        if let Some(t) = tip_free {
            self.artic.tip_free = t;
        }
        self.artic.set_target(values);
    }

    pub fn set_source(&mut self, values: &SourcePatch) {
        values.apply(&mut self.source);
        self.apply_source();
    }

    /// Add gestures (times on the voice clock).
    pub fn schedule(&mut self, gestures: &[Gesture]) {
        self.score.add_all(gestures);
    }

    /// End the open-ended gestures with this tag now (a sung note's key was released).
    pub fn release(&mut self, tag: f64) {
        self.score.release(tag, self.clock);
    }

    /// Cancel scheduled gestures (speech stops; the voice returns to the performer's posture).
    pub fn cancel_score(&mut self) {
        self.score.clear();
    }

    /// breath/voice on (1) or off (0); intermediate values scale the pressure
    pub fn set_gate(&mut self, level: f64) {
        self.gate_target = clamp(level, 0.0, 1.5);
    }

    fn apply_source(&mut self) {
        let s = self.source;
        let g = &mut self.glottis.params;
        let k2 = self.airway.body.scale * self.airway.body.scale;
        // the pulse's peak area is the vibrating fold's length by how far its edge swings
        let body = self.airway.body;
        g.amplitude = 0.17 * body.fold_length * body.scale * (if s.voiced { 1.0 } else { 0.0 });
        g.abduction = (if s.voiced { 0.1 * s.breathiness * s.breathiness } else { 0.2 + 0.1 * s.breathiness }) * k2;
        self.base_abduction = g.abduction;
        self.base_closure = 0.0;
        // Most voices, women's and trained singers' included, leave a small posterior gap between
        // the arytenoids through the closed phase (Södersten & Lindestad 1990). It leaks a little
        // air and damps the tract, which lifts H1 and the band below 500 Hz.
        g.chink = match self.glottis_ext.chink_cm2 {
            Some(c) => clamp(c, 0.0, 0.08),
            None => (0.008 + 0.03 * s.breathiness) * k2,
        };
        g.open_quotient = 0.78 - 0.36 * s.tension + body.open_phase;
        // Zhang 2016 (JASA 139, 1493, table II): closed quotient −0.0247 per degree of resting angle, in a 3D
        // model whose 0-4° open 0-10.1 mm². It's secondary there to the folds' thickness (hill-climb log, experiment 32)
        g.open_with_abduction = 0.98;
        // The folds close along their length and depth over a return phase, not all at once, so
        // a sung or spoken voice closes softly (0.22 at tension 0.55): an abrupt closure put
        // 3-8 dB too much energy above 2 kHz. Pressing harder than that brings the abrupt closure
        // back, up to 0.95 at full tension, so a pressed voice still has its edge. Brightness moves
        // the closure from there, and shortens or lengthens the closing phase: 0 closes as softly as
        // the model allows, 1 about as abruptly as a pressed voice.
        let bright = s.brightness - DEFAULT_SOURCE.brightness;
        let by_tension = 0.4 * s.tension + 1.375 * js_max(0.0, s.tension - 0.6);
        g.closure_sharpness = clamp(by_tension + 0.8 * bright, 0.0, 1.0);
        g.skew = 0.56 + 0.16 * s.tension + 0.2 * bright;
        g.fry = s.fry;
        // Jitter of a healthy, trained voice at the default roughness (0.1): about 0.45 %, well
        // under the clinical threshold (MDVP: 1.04 %).
        g.jitter = 0.0021 + 0.0245 * s.roughness;
        g.shimmer = 0.02 + 0.22 * s.roughness;
        g.diplophonia = if s.roughness > 0.5 { (s.roughness - 0.5) * 1.4 } else { 0.0 };
        g.vibrato_depth = s.vibrato_depth;
        g.vibrato_rate = s.vibrato_rate;
        g.drift = s.drift;
        g.effort = effort_at(s.pressure);
        let ov = self.glottis_override;
        if let Some(x) = ov.open_quotient {
            g.open_quotient = clamp(x, 0.35, 0.92);
        }
        if let Some(x) = ov.skew {
            g.skew = clamp(x, 0.45, 0.88);
        }
        if let Some(x) = ov.closure_sharpness {
            g.closure_sharpness = clamp(x, 0.0, 1.0);
        }
        if let Some(x) = ov.jitter {
            g.jitter = clamp(x, 0.0, 0.025);
        }
        if let Some(x) = ov.shimmer {
            g.shimmer = clamp(x, 0.0, 0.15);
        }
        if let Some(x) = ov.drift {
            g.drift = clamp(x, 0.0, 20.0);
        }
    }

    pub fn set_resonance_bias(&mut self, bias: ResonanceBias) {
        self.resonance_bias = bias;
    }

    pub fn set_glottis_override(&mut self, ov: GlottisOverride) {
        self.glottis_override = ov;
        self.apply_source();
    }

    /// Configure speaker-specific glottal pulse curvature, posterior chink, bilateral asymmetry,
    /// nonlinear Level-2 tract pressure coupling, and pitch-synchronous glottal jet vortex noise.
    pub fn set_glottis_ext(&mut self, ext: GlottisExtConfig) {
        let ext = ext.clamped();
        self.glottis_ext = ext;
        self.glottis.ext = ext;
        // Exact legacy 1.0x at jet_noise_gain == 1.0; smooth quadratic boost above 1.0 so 1..5
        // spans ~23 dB of physiological breathy/airy singing turbulence without saturating.
        let jg = ext.jet_noise_gain;
        let jet_scale = if jg <= 1.0 { jg } else { jg * (1.0 + 0.5 * (jg - 1.0)) };
        self.airway.noise_gain.glottis = 3.2e-6 * jet_scale;
        self.airway.glottis_noise_lp_hz = ext.jet_noise_lp_hz;
        // Wideband glottal jet impingement acts as a dipole source peaking at 2-6 kHz (Krane 2005):
        // gently raise the HP corner above 3500 Hz LP so high-frequency air does not muddy F1.
        self.airway.glottis_noise_hp_hz = if ext.jet_noise_lp_hz > 3500.0 {
            300.0 + 0.30 * (ext.jet_noise_lp_hz - 3500.0)
        } else {
            300.0
        };
        self.airway.glottis_noise_phase_mod = ext.jet_phase_mod > 0.0;
        self.airway.net.glottis_noise_mod = 1.0;
        self.apply_source();
    }

    /// Configure F0-coupled vocal register biomechanics (M1<->M2 CT/TA transition) and LF
    /// exponential mucosal-zippering return phase (Ta). Inactive/default preserves bit-exact output.
    pub fn set_register_ext(&mut self, cfg: RegisterExtConfig) {
        let cfg = cfg.clamped();
        self.register_ext = Some(cfg);
        self.glottis.register_ext = Some(cfg);
    }

    /// Configure Titze (1988) phase-locked 2-margin vertical mucosal-wave glottis, C1 LF return knee,
    /// cover-body 2nd harmonic, and dynamic convergent/divergent glottal exit pressure recovery.
    pub fn set_mucosal_wave(&mut self, cfg: MucosalWaveConfig) {
        let cfg = cfg.clamped();
        self.mucosal_wave = Some(cfg);
        self.glottis.mucosal_wave = Some(cfg);
        self.airway.net.glottis_kex_mod = 1.0;
    }

    /// Configure expressive singing dynamics (breath attack/release, pitch portamento, legato gap).
    pub fn set_expression(&mut self, cfg: ExpressionConfig) {
        self.expression = cfg.clamped();
    }

    /// Configure speaker-specific biomechanical articulatory space calibration, Maeda (1990)
    /// cross-axis muscle synergies, and generalized Sundberg (1987) high-F0 copertura.
    pub fn set_artic_cal(&mut self, cfg: ArticCalConfig) {
        self.artic_cal = Some(cfg.clamped());
    }

    /// Set a continuous time-varying F0 trajectory `(t_sec, f0_hz)`. Values `<= 30 Hz` (e.g. `0.0`)
    /// are treated as unset and fall back to score/source pitch. Sorted ascending by time off-thread.
    pub fn set_f0_curve(&mut self, mut pts: Vec<(f64, f64)>) {
        pts.retain(|&(t, f)| t.is_finite() && f.is_finite());
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.f0_curve = pts;
        self.f0_cursor = 0;
    }

    /// Set a continuous time-varying subglottal pressure envelope `(t_sec, pressure_scale)`
    /// clamped to `0.15..2.0`. Sorted ascending by time off-thread.
    pub fn set_pressure_curve(&mut self, mut pts: Vec<(f64, f64)>) {
        pts.retain(|&(t, p)| t.is_finite() && p.is_finite());
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.pressure_curve = pts;
        self.pressure_cursor = 0;
    }

    /// O(1) monotonic cursor log-frequency interpolation of `f0_curve` at voice clock `t`.
    #[inline]
    fn sample_f0_curve(&mut self, t: f64) -> Option<f64> {
        let pts = &self.f0_curve;
        if pts.is_empty() || t < pts[0].0 || t > pts[pts.len() - 1].0 {
            return None;
        }
        if self.f0_cursor > 0 && pts[self.f0_cursor].0 > t {
            self.f0_cursor = 0;
        }
        while self.f0_cursor + 1 < pts.len() && pts[self.f0_cursor + 1].0 <= t {
            self.f0_cursor += 1;
        }
        let (t0, f0) = pts[self.f0_cursor];
        if self.f0_cursor + 1 >= pts.len() {
            return if f0 > 30.0 { Some(f0) } else { None };
        }
        let (t1, f1) = pts[self.f0_cursor + 1];
        let dt = t1 - t0;
        if f0 > 30.0 && f1 > 30.0 && dt > 0.0 && dt <= 0.35 {
            let u = clamp((t - t0) / dt, 0.0, 1.0);
            Some(f0 * pow(f1 / f0, u))
        } else {
            None
        }
    }

    /// O(1) monotonic cursor linear interpolation of `pressure_curve` at voice clock `t`.
    #[inline]
    fn sample_pressure_curve(&mut self, t: f64) -> f64 {
        let pts = &self.pressure_curve;
        if pts.is_empty() {
            return 1.0;
        }
        if t <= pts[0].0 {
            return clamp(pts[0].1, 0.15, 2.0);
        }
        let last = pts.len() - 1;
        if t >= pts[last].0 {
            return clamp(pts[last].1, 0.15, 2.0);
        }
        if self.pressure_cursor > 0 && pts[self.pressure_cursor].0 > t {
            self.pressure_cursor = 0;
        }
        while self.pressure_cursor + 1 < pts.len() && pts[self.pressure_cursor + 1].0 <= t {
            self.pressure_cursor += 1;
        }
        let (t0, p0) = pts[self.pressure_cursor];
        let (t1, p1) = pts[self.pressure_cursor + 1];
        let dt = t1 - t0;
        let v = if dt > 1e-9 {
            let u = clamp((t - t0) / dt, 0.0, 1.0);
            p0 + (p1 - p0) * u
        } else {
            p1
        };
        clamp(v, 0.15, 2.0)
    }

    #[inline]
    fn with_resonance_bias(&self, mut x: crate::anatomy::human::HumanArtic) -> crate::anatomy::human::HumanArtic {
        let b = self.resonance_bias;
        if b.velum != 0.0 {
            x.velum = clamp(x.velum + b.velum, 0.0, 1.5);
        }
        if b.larynx != 0.0 {
            x.larynx = clamp(x.larynx + b.larynx, -1.5, 1.5);
        }
        if b.epilarynx != 0.0 {
            x.epilarynx = clamp(x.epilarynx + b.epilarynx, 0.0, 1.0);
        }
        if b.ventricular != 0.0 {
            x.ventricular = clamp(x.ventricular + b.ventricular, 0.0, 1.0);
        }
        if b.lip_width != 0.0 {
            x.lip_width = clamp(x.lip_width + b.lip_width, 0.0, 1.0);
        }
        if let Some(oa) = self.oral_anatomy {
            if oa.vowel_space_scale != 1.0 {
                let s = oa.vowel_space_scale;
                x.tb_x = NEUTRAL.tb_x + (x.tb_x - NEUTRAL.tb_x) * s;
                x.tb_y = NEUTRAL.tb_y + (x.tb_y - NEUTRAL.tb_y) * s;
                x.jaw = NEUTRAL.jaw + (x.jaw - NEUTRAL.jaw) * s;
                x.lip_ap = NEUTRAL.lip_ap + (x.lip_ap - NEUTRAL.lip_ap) * s;
                x.lip_prot = NEUTRAL.lip_prot + (x.lip_prot - NEUTRAL.lip_prot) * s;
            }
            if oa.tongue_x_bias != 0.0 {
                x.tb_x += oa.tongue_x_bias;
                x.tt_x += oa.tongue_x_bias;
            }
            if oa.tongue_y_bias != 0.0 {
                x.tb_y += oa.tongue_y_bias;
                x.tt_y += 0.65 * oa.tongue_y_bias;
            }
            if oa.jaw_bias != 0.0 {
                x.jaw += oa.jaw_bias;
            }
            // Sundberg (1975) soprano high-F0 formant tuning: jaw opens and tongue fronts smoothly above 330 Hz
            if oa.f0_jaw_tuning > 0.0 && self.f0 > 330.0 {
                let u = clamp((self.f0 - 330.0) / 300.0, 0.0, 1.0);
                let t = oa.f0_jaw_tuning * u;
                x.jaw += 0.55 * t;
                x.tb_x += 0.35 * t;
                x.tt_x += 0.35 * t;
                x.lip_ap += 0.25 * t;
            }
            x.jaw = clamp(x.jaw, -0.2, 3.0);
            x.lip_prot = clamp(x.lip_prot, -0.2, 1.6);
        }
        if let Some(ac) = self.artic_cal
            && ac.is_active()
        {
            let d_tbx = x.tb_x - NEUTRAL.tb_x;
            let d_tby = x.tb_y - NEUTRAL.tb_y;
            let d_jaw = x.jaw - NEUTRAL.jaw;
            let d_lap = x.lip_ap - NEUTRAL.lip_ap;
            let d_lpr = x.lip_prot - NEUTRAL.lip_prot;
            let back_amt = js_max(0.0, -d_tbx);
            let open_lip = smoothstep(0.05, 0.30, x.lip_ap);

            let new_tbx = NEUTRAL.tb_x + d_tbx * ac.tb_x_scale + ac.jaw_to_tb_x * d_jaw;
            let new_tby = NEUTRAL.tb_y + d_tby * ac.tb_y_scale + ac.back_to_tb_y * d_tbx;
            x.tt_x += 0.35 * (new_tbx - x.tb_x);
            x.tt_y += 0.35 * (new_tby - x.tb_y);
            x.tb_x = new_tbx;
            x.tb_y = new_tby;
            x.jaw = NEUTRAL.jaw + d_jaw * ac.jaw_scale;
            let lap_scaled = NEUTRAL.lip_ap + d_lap * ac.lip_ap_scale;
            x.lip_ap = x.lip_ap + open_lip * ((lap_scaled - x.lip_ap) + ac.lip_ap_bias + ac.back_to_lip_ap * back_amt);
            x.lip_prot = NEUTRAL.lip_prot + d_lpr * ac.lip_prot_scale + ac.lip_prot_bias + ac.back_to_lip_prot * back_amt;
            if ac.open_to_epilarynx != 0.0 {
                x.epilarynx = clamp(x.epilarynx + ac.open_to_epilarynx * d_jaw, 0.0, 1.0);
            }
            if self.f0 > ac.f0_tune_start_hz {
                let u = clamp((self.f0 - ac.f0_tune_start_hz) / 220.0, 0.0, 1.0);
                x.tb_y += ac.f0_tune_tb_y * u;
                x.tt_y += 0.35 * ac.f0_tune_tb_y * u;
                x.lip_prot += ac.f0_tune_lip_prot * u;
                x.lip_ap += open_lip * ac.f0_tune_lip_ap * u;
                if ac.f0_tune_larynx != 0.0 {
                    x.larynx = clamp(x.larynx + ac.f0_tune_larynx * u, -1.5, 1.5);
                }
            }
            x.tb_x = clamp(x.tb_x, 0.6, 5.2);
            x.tb_y = clamp(x.tb_y, 4.2, 9.2);
            x.jaw = clamp(x.jaw, -0.2, 3.0);
            x.lip_ap = clamp(x.lip_ap, -0.4, 3.2);
            x.lip_prot = clamp(x.lip_prot, -0.2, 1.8);
        }
        if let Some(rcfg) = self.register_ext
            && rcfg.is_active()
            && (rcfg.reg_epilarynx_shift != 0.0 || rcfg.reg_larynx_shift != 0.0)
        {
            let reg = register_blend(self.f0, rcfg);
            if rcfg.reg_epilarynx_shift != 0.0 {
                x.epilarynx = clamp(x.epilarynx + reg * rcfg.reg_epilarynx_shift, 0.0, 1.0);
            }
            if rcfg.reg_larynx_shift != 0.0 {
                x.larynx = clamp(x.larynx + reg * rcfg.reg_larynx_shift, -1.5, 1.5);
            }
        }
        x
    }

    /// Render `out.len()` output samples.
    pub fn render(&mut self, out: &mut [f32]) {
        let m = self.m;
        let lungs = self.airway.lungs;
        let (lung_port, lung_excess, lung_coef) = (self.airway.lung_port, self.airway.lung_port_excess, self.airway.lung_port_coef);
        let sub_node = self.airway.trachea.last_node();
        let supra = self.airway.pharynx.first_node();
        let gp = self.airway.glottis_port;
        let n_ph = self.airway.n_ph;
        let n_or = self.airway.n_or;
        let ph_first = self.airway.pharynx.first_node();
        let or_first = self.airway.oral.first_node();
        for o in out.iter_mut() {
            for _ in 0..m {
                if self.ctrl_counter <= 0 {
                    self.control();
                }
                self.ctrl_counter -= 1;
                let net = &mut self.airway.net;
                self.p_lung_now += self.p_lung_step;
                // the port's resistance is for sound: below its corner the lungs give back what it
                // takes beyond the lower airways' own, a passive R_dc + R·s/(s + ωc)
                self.lung_flow += lung_coef * (net.u[lung_port] - self.lung_flow);
                net.set_fixed_pressure(lungs, self.p_lung_now + lung_excess * self.lung_flow);
                let a = self.glottis.next(net.p[sub_node] - net.p[supra]);
                net.set_port_area(gp, a);
                if self.mucosal_wave.is_some() {
                    net.glottis_kex_mod = self.glottis.kex_mod;
                }
                if self.airway.glottis_noise_phase_mod {
                    net.glottis_noise_mod = self.glottis.jet_mod;
                }
                let y = net.step();
                if self.dec.push(y) {
                    // output sample
                    let mut v = self.dec.value * self.output_gain;
                    // DC blocker
                    let hp = v - self.dc_x + self.dc_coef * self.dc_y;
                    self.dc_x = v;
                    self.dc_y = hp;
                    v = hp;
                    // output limiter: a peak envelope held for longer than a glottal period, so a loud
                    // sung vowel is turned down by a steady gain instead of being squared off; only a
                    // rising level touches the soft clip
                    let av = v.abs();
                    if av >= self.lim_env {
                        self.lim_env = av;
                        self.lim_hold = self.lim_hold_n;
                    } else if self.lim_hold > 0 {
                        self.lim_hold -= 1;
                    } else {
                        self.lim_env *= self.lim_release;
                    }
                    if self.lim_env > 0.75 {
                        v *= 0.75 / self.lim_env;
                    }
                    let al = v.abs();
                    if al > 0.85 {
                        v = js_sign(v) * (0.85 + 0.15 * tanh((al - 0.85) / 0.15));
                    }
                    *o = v as f32;
                    self.out_acc += v * v;
                    self.out_count += 1;
                    // glottal scope at output rate
                    self.scope_area[self.scope_pos] = a as f32;
                    self.scope_flow[self.scope_pos] = net.u[gp] as f32;
                    let ph = self.glottis.cycle_phase();
                    if ph < self.last_phase {
                        self.cycle_starts[self.cycle_idx & 7] = self.scope_pos;
                        self.cycle_idx += 1;
                    }
                    self.last_phase = ph;
                    self.scope_pos = (self.scope_pos + 1) % SCOPE_LEN;
                }
                // decimated RMS accumulation for the pressure visualisation
                self.sub = self.sub.wrapping_add(1);
                if self.sub & 3 == 0 {
                    let p = &self.airway.net.p;
                    for k in 0..n_ph {
                        let v = p[ph_first + k];
                        self.rms_acc[k] += v * v;
                    }
                    for k in 0..n_or {
                        let v = p[or_first + k];
                        self.rms_acc[n_ph + k] += v * v;
                    }
                    self.rms_count += 1;
                }
            }
        }
    }

    /// Control-rate update: articulator dynamics, geometry → areas, breath, pitch.
    fn control(&mut self) {
        let dt = self.ctrl_every as f64 / self.fs;
        let t = self.clock;
        let mut breath_act = 0.0;
        let mut breath_val = 0.0;
        let mut f0_target = self.source.f0;
        if self.score.size() > 0 {
            self.score.blend_all(t, &mut self.blend);
            let b = &self.blend;
            // performer's base posture keeps a small say on keys the score controls
            self.artic.step(dt, Some(&b[..]), 0.05);
            let gp = &mut self.glottis.params;
            let k2 = self.airway.body.scale * self.airway.body.scale;
            let ab = b[ControlKey::ABDUCTION.index()];
            let ab_act = if ab.weight > 0.0 { js_min(1.0, ab.weight / 2.0) } else { 0.0 };
            gp.abduction = self.base_abduction + ab.value * ab_act * k2;
            let cl = b[ControlKey::CLOSURE.index()];
            gp.closure = js_max(self.base_closure, if cl.weight > 0.0 { cl.value * js_min(1.0, cl.weight / 2.0) } else { 0.0 });
            let br = b[ControlKey::BREATH.index()];
            if br.weight > 0.0 {
                breath_act = js_min(1.0, br.weight);
                breath_val = br.value;
            }
            let vb = b[ControlKey::VIBRATO.index()];
            gp.vibrato_depth = if vb.weight > 0.0 { (self.source.vibrato_depth * 0.05 + vb.value * vb.weight) / (0.05 + vb.weight) } else { self.source.vibrato_depth };
            let pf = b[ControlKey::F0.index()];
            if pf.weight > 0.0 {
                f0_target = (self.source.f0 * 0.02 + pf.value * pf.weight) / (0.02 + pf.weight);
                self.score_f0 = Some(f0_target);
            } else {
                self.score_f0 = None;
            }
            if js_trunc_i32(self.clock * 10.0) != js_trunc_i32((self.clock - dt) * 10.0) {
                self.score.prune(t - 0.2);
            }
        } else {
            self.artic.step(dt, None, 1.0);
            self.glottis.params.abduction = self.base_abduction;
            self.glottis.params.closure = self.base_closure;
            self.score_f0 = None;
        }
        self.clock += dt;
        // contact constraint on the frame computed anyway; re-apply only if a correction was made
        let x = self.with_resonance_bias(self.artic.x);
        self.airway.apply(&x, dt);
        if self.enforce_contacts() {
            let x = self.with_resonance_bias(self.artic.x);
            self.airway.reapply(&x);
        }
        self.airway.net.begin_block(self.ctrl_every);
        self.ctrl_counter = self.ctrl_every as i64;
        // breath: fast attack, slower release; a speaking score breathes on its own
        // a negative breath gesture (ingressive: inward K snares, gasps) overrides the performer's breath
        let score_breath = breath_val * breath_act;
        let gate_goal = if score_breath < 0.0 { score_breath } else { js_max(self.gate_target, score_breath) };
        // a score shapes its own breath ramps (beatbox hits end their breath abruptly, phrases end
        // into silence), including the moments just after its breath gesture has ended; the slow
        // release is for the performer's note-offs
        self.score_breath_hold = if breath_act > 0.0 { 0.15 } else { js_max(0.0, self.score_breath_hold - dt) };
        let tau = if gate_goal > self.gate {
            self.expression.breath_attack_s
        } else if self.score_breath_hold > 0.0 {
            self.expression.breath_release_s
        } else {
            0.07
        };
        self.gate += (gate_goal - self.gate) * (1.0 - exp(-dt / tau));
        // a breath let go decays toward zero for ever, and a denormal lung pressure makes denormals
        // of the whole airway (see `AirwayNetwork::flush_tiny`): nothing is nothing
        crate::airway::network::tiny(&mut self.gate);
        self.glottis.flush_tiny();
        crate::airway::network::tiny(&mut self.dc_x);
        crate::airway::network::tiny(&mut self.dc_y);
        crate::airway::network::tiny(&mut self.lim_env);
        crate::airway::network::tiny(&mut self.lung_flow);
        let mut p_eff = if let Some(rcfg) = self.register_ext
            && rcfg.is_active()
            && rcfg.reg_pressure_scale != 0.0
        {
            let reg = register_blend(self.f0, rcfg);
            let p_scale = clamp(1.0 + reg * rcfg.reg_pressure_scale, 0.45, 1.65);
            self.source.pressure * p_scale
        } else {
            self.source.pressure
        };
        if !self.pressure_curve.is_empty() {
            p_eff *= self.sample_pressure_curve(t);
        }
        self.p_lung = p_eff * CM_H2O * self.gate;
        if self.p_lung == 0.0 {
            crate::airway::network::tiny(&mut self.p_lung_now);
        }
        self.p_lung_step = (self.p_lung - self.p_lung_now) / self.ctrl_every as f64;
        // vocal effort follows the pressure actually applied: a harder breath (a louder sung note)
        // gives wider, sharper-closing pulses, as in real phonation, not just more flow
        self.glottis.params.effort = effort_at(p_eff * self.gate);
        // pitch glide (with optional continuous f0_curve tracking)
        let curve_f0 = if !self.f0_curve.is_empty() { self.sample_f0_curve(t) } else { None };
        if let Some(cf) = curve_f0 {
            f0_target = cf;
        }
        let base_g = js_max(0.002, if self.score_f0.is_some() { self.expression.pitch_glide_s } else { self.source.glide });
        let g = if curve_f0.is_some() { js_min(base_g, 0.012) } else { base_g };
        self.f0 *= pow(f0_target / self.f0, 1.0 - exp(-dt / g));
        self.glottis.params.f0 = self.f0;
        // smoothed mean flow per tract node (for particle speeds)
        let a = 1.0 - exp(-dt / 0.03);
        let n_ph = self.airway.n_ph;
        for k in 0..n_ph + self.airway.n_or {
            let br = if k < n_ph { self.airway.branch_of(self.airway.pharynx, k as isize) } else { self.airway.branch_of(self.airway.oral, (k - n_ph) as isize) };
            self.flow_sm[k] += a * (self.airway.net.u[br] - self.flow_sm[k]);
            crate::airway::network::tiny(&mut self.flow_sm[k]);
        }
    }

    /// Contact constraint: articulators cannot travel into the palate. Beyond `max_penetration` of
    /// tissue compression, the tongue tip/body is projected back along the contact normal and its
    /// inward velocity removed (inelastic). Keeps held closures still (no air pumping), makes
    /// releases start at the surface, and keeps the drawn anatomy physical.
    fn enforce_contacts(&mut self) -> bool {
        let tract = &self.airway.tract;
        let k = tract.scale();
        let lim = -self.max_penetration * k;
        let mut changed = false;
        let mut fix = |artic: &mut ArticulatorBank, d: f64, n: Vec2, kx: ArticKey, ky: ArticKey| {
            if !(d < lim) {
                return;
            }
            changed = true;
            let depth = lim - d; // > 0, body cm
            // body → template displacement (oral x is compressed by oral_x_scale in the template map)
            let oral_x = tract.oral_x_scale();
            let sx = (if artic.x.get(kx) > 0.5 { 1.0 / oral_x } else { 1.0 }) / k;
            let sy = 1.0 / k;
            *artic.x.get_mut(kx) += n.x * depth * sx;
            *artic.x.get_mut(ky) += n.y * depth * sy;
            let (ix, iy) = (kx.index(), ky.index());
            let vn = artic.v[ix] * n.x / sx + artic.v[iy] * n.y / sy; // normal velocity (body units)
            if vn < 0.0 {
                artic.v[ix] -= vn * n.x * sx;
                artic.v[iy] -= vn * n.y * sy;
            }
        };
        let (ct, ctn, cb, cbn) = (tract.contact_tip, tract.contact_tip_n, tract.contact_body, tract.contact_body_n);
        fix(&mut self.artic, ct, ctn, ArticKey::TtX, ArticKey::TtY);
        fix(&mut self.artic, cb, cbn, ArticKey::TbX, ArticKey::TbY);
        changed
    }

    /// How many of the voice's decaying states are denormal numbers (for tests: none should be;
    /// see `AirwayNetwork::flush_tiny`).
    pub fn denormal_states(&self) -> usize {
        use crate::airway::network::is_denormal;
        let own = [self.gate, self.dc_x, self.dc_y, self.lim_env, self.p_lung_now, self.lung_flow];
        let artic = ArticKey::ALL.iter().filter(|k| is_denormal(self.artic.x.get(**k))).count() + self.artic.v.iter().filter(|v| is_denormal(**v)).count();
        self.airway.net.denormal_states() + self.glottis.denormal_states() + own.iter().filter(|x| is_denormal(**x)).count() + self.flow_sm.iter().filter(|x| is_denormal(**x)).count() + artic
    }

    /// Fill a telemetry snapshot and reset the accumulators.
    pub fn telemetry(&mut self, out: &mut VoiceTelemetry) {
        let n_t = self.airway.n_ph + self.airway.n_or;
        out.artic.clear();
        out.artic.extend(ArticKey::ALL.iter().map(|k| self.artic.x.get(*k) as f32));
        debug_assert_eq!(out.artic.len(), N_ARTIC);
        let c = js_max(1.0, self.rms_count as f64);
        out.pressure_rms.clear();
        out.pressure_rms.extend((0..n_t).map(|k| sqrt(self.rms_acc[k] / c) as f32));
        self.rms_acc.fill(0.0);
        self.rms_count = 0;
        // phase-locked glottal scope: two most recent complete cycles
        let mut start = (self.scope_pos + SCOPE_LEN - 1024) % SCOPE_LEN;
        let mut len = 1024usize;
        if self.cycle_idx >= 3 && self.glottis.voicing > 0.2 {
            let c2 = self.cycle_starts[(self.cycle_idx - 3) & 7];
            let c0 = self.cycle_starts[(self.cycle_idx - 1) & 7];
            let span = (c0 + SCOPE_LEN - c2) % SCOPE_LEN;
            if span > 8 && span < SCOPE_LEN / 2 {
                start = c2;
                len = span;
            }
        }
        out.glottal_area.clear();
        out.glottal_flow.clear();
        for i in 0..SCOPE_POINTS {
            let idx = (start + (i * len) / SCOPE_POINTS) % SCOPE_LEN;
            out.glottal_area.push(self.scope_area[idx]);
            out.glottal_flow.push(self.scope_flow[idx]);
        }
        let mut noise_level = 0.0;
        let mut noise_node = -1i32;
        for s in self.airway.net.noise_sources() {
            if s.level > noise_level {
                noise_level = s.level;
                noise_node = s.src as i32;
            }
        }
        let out_rms = sqrt(self.out_acc / js_max(1.0, self.out_count as f64));
        self.out_acc = 0.0;
        self.out_count = 0;
        out.ph_areas.clear();
        out.ph_areas.extend(self.airway.ph_areas.iter().map(|x| *x as f32));
        out.or_areas.clear();
        out.or_areas.extend(self.airway.or_areas.iter().map(|x| *x as f32));
        out.ph_len = self.airway.ph_len;
        out.or_len = self.airway.or_len;
        out.flow.clear();
        out.flow.extend(self.flow_sm.iter().map(|x| *x as f32));
        out.velum_port = self.airway.frame.as_ref().map_or(0.0, |f| f.velum_port);
        out.f0 = self.glottis.f0_now;
        out.voicing = self.glottis.voicing;
        out.p_lung = self.p_lung_now / CM_H2O; // the pressure applied, not the ramp's target
        out.out_rms = out_rms;
        out.noise_level = noise_level;
        out.noise_node = noise_node;
        out.gate = self.gate;
        out.clock = self.clock;
        out.active.clear();
        // room for every label it can hold, so the first labelled gesture does not allocate
        out.active.reserve(4);
        for g in self.score.active_at(self.clock) {
            if out.active.len() == 4 {
                break;
            }
            if let Some(l) = g.label
                && !l.is_empty()
                && l.as_str() != "breath"
                && l.as_str() != "pitch"
            {
                out.active.push(l);
            }
        }
        let _ = n_t;
    }
}

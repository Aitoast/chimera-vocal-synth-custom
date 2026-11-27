//! Parametric vocal-fold source: generates the glottal *area* waveform, which drives the
//! interactive glottal port of the airway network. Flow is computed by the network
//! (Bernoulli + inertance), so pulse skewing, F1 ripple and devoicing under oral closure
//! emerge from the physics.
//!
//! Voicing is gated physiologically:
//!  - transglottal pressure must exceed the phonation threshold (≈2–3 cmH₂O),
//!  - wide abduction (voiceless consonants, /h/) stops vibration.

use crate::math::{Drift, PI, Rng, TAU, clamp, cos, exp, js_max, js_min, ln, pow, sin, smoothstep, tanh};
use crate::physics::CM_H2O;
use serde::{Deserialize, Serialize};

/// Speaker-specific vocal-fold dynamics, bilateral asymmetry, nonlinear source-tract coupling,
/// and pitch-synchronous glottal jet vortex turbulence (Fant et al. 1985; Södersten & Lindestad 1990;
/// Steinecke & Herzel 1995; Krane 2005; Titze 2008).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct GlottisExtConfig {
    /// Opening-phase mucosal curvature exponent (0.45..2.50, default 1.0 = legacy bit-exact).
    pub opening_power: f64,
    /// Closing-phase mucosal zippering / return-phase exponent (0.35..2.50, default 1.0).
    /// < 1.0 sharpens pre-closure MFDR (lifting H1*-A3* and 4.5-7.5 kHz harmonics).
    pub closing_power: f64,
    /// Direct speaker posterior cartilaginous glottal chink area (cm^2, 0.0..0.08).
    /// None preserves the breathiness-derived default.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chink_cm2: Option<f64>,
    /// Left/right vocal fold phase & amplitude asymmetry (0.0..0.25, default 0.0).
    pub fold_asymmetry: f64,
    /// Nonlinear Level-2 source-tract acoustic pressure coupling (0.0..1.0, default 0.0; Titze 2008).
    pub tract_coupling: f64,
    /// Pitch-synchronous Reynolds glottal jet turbulence gain multiplier (0.0..5.0, default 1.0).
    pub jet_noise_gain: f64,
    /// Glottal jet turbulence upper low-pass cutoff (Hz, 2500.0..7500.0, default 3500.0).
    pub jet_noise_lp_hz: f64,
    /// Pitch-synchronous vortex-shedding modulation depth across glottal phase (0.0..1.0, default 0.0).
    pub jet_phase_mod: f64,
}

impl Default for GlottisExtConfig {
    fn default() -> Self {
        GlottisExtConfig {
            opening_power: 1.0,
            closing_power: 1.0,
            chink_cm2: None,
            fold_asymmetry: 0.0,
            tract_coupling: 0.0,
            jet_noise_gain: 1.0,
            jet_noise_lp_hz: 3500.0,
            jet_phase_mod: 0.0,
        }
    }
}

impl GlottisExtConfig {
    pub fn clamped(self) -> Self {
        GlottisExtConfig {
            opening_power: clamp(self.opening_power, 0.45, 2.50),
            closing_power: clamp(self.closing_power, 0.35, 2.50),
            chink_cm2: self.chink_cm2.map(|c| clamp(c, 0.0, 0.08)),
            fold_asymmetry: clamp(self.fold_asymmetry, 0.0, 0.25),
            tract_coupling: clamp(self.tract_coupling, 0.0, 1.0),
            jet_noise_gain: clamp(self.jet_noise_gain, 0.0, 5.0),
            jet_noise_lp_hz: clamp(self.jet_noise_lp_hz, 2500.0, 7500.0),
            jet_phase_mod: clamp(self.jet_phase_mod, 0.0, 1.0),
        }
    }
}

/// F0-coupled vocal register biomechanics (M1 chest <-> M2 head/falsetto CT/TA transition)
/// and LF exponential mucosal zippering return phase (Fant et al. 1985; Titze 1994; Henrich et al. 2005).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RegisterExtConfig {
    /// Baseline LF return-phase time constant as a fraction of glottal period (0.0..0.22, default 0.0 = legacy bit-exact).
    #[serde(alias = "return_phase_ta")]
    pub return_phase_ta: f64,
    /// Speaker M1<->M2 register transition center frequency (passaggio, Hz, 160.0..650.0, default 380.0).
    #[serde(alias = "passaggio_hz")]
    pub passaggio_hz: f64,
    /// Smoothness width of logistic register transition in semitones (1.5..14.0, default 4.0).
    #[serde(alias = "transition_st")]
    pub transition_st: f64,
    /// Upper-register (M2) return-phase Ta shift (-0.12..0.22, default 0.0).
    #[serde(alias = "reg_ta_add")]
    pub reg_ta_add: f64,
    /// Upper-register (M2) open quotient shift (-0.20..0.25, default 0.0).
    #[serde(alias = "reg_oq_shift")]
    pub reg_oq_shift: f64,
    /// Upper-register (M2) pulse skew shift (-0.28..0.15, default 0.0).
    #[serde(alias = "reg_skew_shift")]
    pub reg_skew_shift: f64,
    /// Upper-register (M2) cartilaginous posterior chink addition (cm², 0.0..0.05, default 0.0).
    #[serde(alias = "reg_chink_add")]
    pub reg_chink_add: f64,
    /// Upper-register (M2) subglottal lung pressure multiplier offset (-0.45..0.55, default 0.0).
    /// Effective p_lung *= (1.0 + reg * reg_pressure_scale).
    #[serde(alias = "reg_pressure_scale")]
    pub reg_pressure_scale: f64,
    /// Upper-register (M2) epilarynx narrowing shift (-0.45..0.45, default 0.0).
    #[serde(alias = "reg_epilarynx_shift")]
    pub reg_epilarynx_shift: f64,
    /// Upper-register (M2) larynx height shift (cm, -0.60..0.60, default 0.0).
    #[serde(alias = "reg_larynx_shift")]
    pub reg_larynx_shift: f64,
}

impl Default for RegisterExtConfig {
    fn default() -> Self {
        RegisterExtConfig {
            return_phase_ta: 0.0,
            passaggio_hz: 380.0,
            transition_st: 4.0,
            reg_ta_add: 0.0,
            reg_oq_shift: 0.0,
            reg_skew_shift: 0.0,
            reg_chink_add: 0.0,
            reg_pressure_scale: 0.0,
            reg_epilarynx_shift: 0.0,
            reg_larynx_shift: 0.0,
        }
    }
}

impl RegisterExtConfig {
    pub fn clamped(self) -> Self {
        RegisterExtConfig {
            return_phase_ta: clamp(self.return_phase_ta, 0.0, 0.22),
            passaggio_hz: clamp(self.passaggio_hz, 160.0, 650.0),
            transition_st: clamp(self.transition_st, 1.5, 14.0),
            reg_ta_add: clamp(self.reg_ta_add, -0.12, 0.22),
            reg_oq_shift: clamp(self.reg_oq_shift, -0.20, 0.25),
            reg_skew_shift: clamp(self.reg_skew_shift, -0.28, 0.15),
            reg_chink_add: clamp(self.reg_chink_add, 0.0, 0.05),
            reg_pressure_scale: clamp(self.reg_pressure_scale, -0.45, 0.55),
            reg_epilarynx_shift: clamp(self.reg_epilarynx_shift, -0.45, 0.45),
            reg_larynx_shift: clamp(self.reg_larynx_shift, -0.60, 0.60),
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.return_phase_ta > 0.0
            || self.reg_ta_add != 0.0
            || self.reg_oq_shift != 0.0
            || self.reg_skew_shift != 0.0
            || self.reg_chink_add > 0.0
            || self.reg_pressure_scale != 0.0
            || self.reg_epilarynx_shift != 0.0
            || self.reg_larynx_shift != 0.0
    }
}

/// Logistic M1 (chest, 0) <-> M2 (head/falsetto, 1) register blend as a function of instantaneous F0.
#[inline]
pub fn register_blend(f0: f64, cfg: RegisterExtConfig) -> f64 {
    let st = 12.0 * ln(js_max(40.0, f0) / cfg.passaggio_hz) / ln(2.0);
    1.0 / (1.0 + exp(-clamp(st / cfg.transition_st, -12.0, 12.0)))
}

#[derive(Clone, Copy, Debug)]
pub struct GlottisParams {
    /// fundamental frequency (Hz)
    pub f0: f64,
    /// peak vibratory area (cm²) at full effort
    pub amplitude: f64,
    /// abduction: static opening between the vocal processes (cm²)
    pub abduction: f64,
    /// posterior chink leakage (cm²), always open
    pub chink: f64,
    /// open quotient 0..1
    pub open_quotient: f64,
    /// how much of the cycle folds held apart lose of their closed phase, per cm² of abduction
    pub open_with_abduction: f64,
    /// fraction of the open phase spent opening (0.5 symmetric, larger = faster closing)
    pub skew: f64,
    /// 0 = smooth (raised-cosine) closure, 1 = abrupt slope at closure
    pub closure_sharpness: f64,
    /// vocal effort 0..1 (scales amplitude; pressed voice lowers OQ)
    pub effort: f64,
    /// cycle-to-cycle period perturbation (fraction, e.g. 0.006)
    pub jitter: f64,
    /// cycle-to-cycle amplitude perturbation (fraction, e.g. 0.04)
    pub shimmer: f64,
    /// vibrato depth (cents) and rate (Hz)
    pub vibrato_depth: f64,
    pub vibrato_rate: f64,
    /// slow random pitch drift (cents)
    pub drift: f64,
    /// vocal fry 0..1: low-frequency double-pulsing with short open phase
    pub fry: f64,
    /// diplophonia / period doubling 0..1 (alternating amplitude & period)
    pub diplophonia: f64,
    /// extra glottal closure force 0..1 (glottal stop / ejective: holds the folds shut)
    pub closure: f64,
    /// bifurcation 0..1: a logistic map drives per-cycle period and amplitude. Rising values walk
    /// through period doubling (subharmonics, ~0.3), period four (~0.55) into deterministic chaos (>0.62).
    pub chaos: f64,
}

pub const DEFAULT_GLOTTIS: GlottisParams = GlottisParams {
    f0: 110.0,
    amplitude: 0.16,
    abduction: 0.0,
    chink: 0.006,
    open_quotient: 0.62,
    open_with_abduction: 0.0,
    skew: 0.62,
    closure_sharpness: 0.6,
    effort: 0.7,
    jitter: 0.004,
    shimmer: 0.03,
    vibrato_depth: 0.0,
    vibrato_rate: 6.0,
    drift: 6.0,
    fry: 0.0,
    diplophonia: 0.0,
    closure: 0.0,
    chaos: 0.0,
};

#[derive(Clone, Debug)]
pub struct ParametricGlottis {
    pub fs: f64,
    pub params: GlottisParams,
    /// Speaker-specific glottal physics extensions (Round 04; default is bit-exact legacy)
    pub ext: GlottisExtConfig,
    /// F0-coupled vocal register biomechanics & LF exponential return phase (Round 11; None/inactive is bit-exact legacy)
    pub register_ext: Option<RegisterExtConfig>,
    phase: f64,
    cycle_amp: f64,
    cycle_period_scale: f64,
    cycle_index: u64,
    chaos_x: f64,
    vib_phase: f64,
    rng: Rng,
    drift: Drift,
    drift_value: f64,
    drift_counter: i32,
    pitch_factor: f64,
    /// smoothed voicing gate 0..1 (telemetry)
    pub voicing: f64,
    voicing_sm: f64,
    /// smoothed transglottal pressure (dyn/cm²)
    dp_sm: f64,
    dp_coef: f64,
    voice_coef: f64,
    /// last area (telemetry)
    pub area: f64,
    /// instantaneous f0 actually used (telemetry)
    pub f0_now: f64,
    /// phonation threshold pressure (dyn/cm²)
    pub threshold: f64,
    // per-sample smoothing of control-rate parameters (steps in the glottal area at high airflow
    // radiate as clicks, because the output is the derivative of flow)
    static_sm: f64,
    closure_sm: f64,
    amp_sm: f64,
    sm_coef: f64,
    // Round 04: bilateral asymmetry per-cycle state, cover pressure-coupling filter, vortex mod
    asym_phase_lag: f64,
    asym_amp_diff: f64,
    tc_sm: f64,
    tc_coef: f64,
    /// instantaneous pitch-synchronous glottal jet vortex modulation multiplier (1.0 when disabled)
    pub jet_mod: f64,
}

impl ParametricGlottis {
    pub fn new(fs: f64) -> Self {
        ParametricGlottis {
            fs,
            params: DEFAULT_GLOTTIS,
            ext: GlottisExtConfig::default(),
            register_ext: None,
            phase: 0.0,
            cycle_amp: 1.0,
            cycle_period_scale: 1.0,
            cycle_index: 0,
            chaos_x: 0.37,
            vib_phase: 0.0,
            rng: Rng::new(777),
            drift: Drift::new(fs / 32.0, 0.3, 4242),
            drift_value: 0.0,
            drift_counter: 0,
            pitch_factor: 1.0,
            voicing: 0.0,
            voicing_sm: 0.0,
            dp_sm: 0.0,
            dp_coef: 1.0 - exp(-TAU * 30.0 / fs),
            voice_coef: 1.0 - exp(-TAU * 25.0 / fs),
            area: 0.0,
            f0_now: 110.0,
            threshold: 2.5 * CM_H2O,
            static_sm: 0.0,
            closure_sm: 0.0,
            amp_sm: 0.0,
            sm_coef: 1.0 - exp(-1.0 / (0.004 * fs)),
            asym_phase_lag: 0.0,
            asym_amp_diff: 0.0,
            tc_sm: 0.0,
            tc_coef: 1.0 - exp(-TAU * 1800.0 / fs),
            jet_mod: 1.0,
        }
    }

    /// Reset phase etc.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.voicing_sm = 0.0;
        self.dp_sm = 0.0;
        self.tc_sm = 0.0;
        self.jet_mod = 1.0;
    }

    /// Advance one sample. `dp` is the instantaneous transglottal pressure (p_sub − p_supra).
    /// Returns the glottal area (cm²).
    #[inline]
    pub fn next(&mut self, dp: f64) -> f64 {
        let p = self.params;
        self.dp_sm += self.dp_coef * (dp - self.dp_sm);

        // drift and vibrato evaluated at a decimated rate (pitch modulation is slow)
        self.drift_counter -= 1;
        if self.drift_counter <= 0 {
            self.drift_counter = 32;
            self.drift_value = self.drift.step();
            self.vib_phase += ((p.vibrato_rate * 32.0) / self.fs) * (1.0 + 0.04 * self.drift_value);
            if self.vib_phase > 1.0 {
                self.vib_phase -= 1.0;
            }
            let cents = p.vibrato_depth * sin(TAU * self.vib_phase) + p.drift * self.drift_value;
            self.pitch_factor = pow(2.0, cents / 1200.0);
        }
        let mut f0 = p.f0 * self.pitch_factor;
        // fry pulls the rate down toward ~45 Hz
        if p.fry > 0.0 {
            f0 = f0 * (1.0 - p.fry) + js_min(f0, 48.0) * p.fry;
        }
        self.f0_now = f0;

        // Round 11: optional F0-coupled register biomechanics (M1 <-> M2) & LF return phase Ta
        let reg_active = match &self.register_ext {
            Some(rcfg) if rcfg.is_active() => Some((rcfg, register_blend(f0, *rcfg))),
            _ => None,
        };
        let chink_eff = match reg_active {
            Some((rcfg, reg)) if rcfg.reg_chink_add > 0.0 => p.chink + reg * rcfg.reg_chink_add,
            _ => p.chink,
        };

        // voicing gate: pressure above threshold, adduction sufficient, not forcibly closed
        let pressure_gate = smoothstep(self.threshold * 0.8, self.threshold * 1.6, self.dp_sm);
        let adduct_gate = 1.0 - smoothstep(0.08, 0.22, self.static_sm - chink_eff);
        let target = pressure_gate * adduct_gate * (1.0 - self.closure_sm);
        self.voicing_sm += self.voice_coef * (target - self.voicing_sm);
        self.voicing = self.voicing_sm;

        // phase advance with per-cycle perturbations
        self.phase += (f0 / self.fs) / self.cycle_period_scale;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
            self.cycle_index += 1;
            let alt = if self.cycle_index & 1 == 1 { 1.0 } else { -1.0 };
            let mut chaos_p = 0.0;
            let mut chaos_a = 0.0;
            if p.chaos > 0.0 {
                let r = 2.9 + 1.1 * js_min(1.0, p.chaos);
                self.chaos_x = r * self.chaos_x * (1.0 - self.chaos_x);
                if !(self.chaos_x > 0.0 && self.chaos_x < 1.0) {
                    self.chaos_x = 0.37;
                }
                let dev = self.chaos_x - 0.5;
                chaos_p = 0.45 * p.chaos * dev;
                chaos_a = 1.1 * p.chaos * dev;
            }
            self.cycle_period_scale = 1.0 + p.jitter * self.rng.gauss() + p.diplophonia * 0.08 * alt + chaos_p;
            self.cycle_period_scale = clamp(self.cycle_period_scale, 0.55, 1.8);
            self.cycle_amp = js_max(0.12, 1.0 + p.shimmer * self.rng.gauss() - p.diplophonia * 0.35 * (if alt > 0.0 { 1.0 } else { 0.0 }) + chaos_a);
            if self.ext.fold_asymmetry > 0.0 {
                let asym = self.ext.fold_asymmetry;
                self.asym_phase_lag = clamp(asym * (0.14 + 0.06 * clamp(self.rng.gauss(), -1.5, 1.5)), 0.0, 0.08);
                self.asym_amp_diff = clamp(asym * 0.35 * self.rng.gauss(), -0.25, 0.25);
            }
        }

        // pulse shape within the cycle
        let mut oq = clamp(p.open_quotient - 0.18 * (p.effort - 0.5), 0.25, 0.98);
        // the chink is left out: it's a gap behind folds that still meet
        oq = js_min(0.98, oq + p.open_with_abduction * js_max(0.0, self.static_sm - chink_eff));
        if p.fry > 0.0 {
            oq = oq * (1.0 - p.fry) + 0.28 * p.fry;
        }
        let (skew_eff, ta_eff) = if let Some((rcfg, reg)) = reg_active {
            if rcfg.reg_oq_shift != 0.0 {
                oq = clamp(oq + reg * rcfg.reg_oq_shift, 0.25, 0.98);
            }
            let sk = if rcfg.reg_skew_shift != 0.0 {
                clamp(p.skew + reg * rcfg.reg_skew_shift, 0.30, 0.90)
            } else {
                p.skew
            };
            let ta = clamp(rcfg.return_phase_ta + reg * rcfg.reg_ta_add, 0.0, 0.26);
            (sk, ta)
        } else {
            (p.skew, 0.0)
        };
        let ext = self.ext;
        let eval_shape = |ph: f64, oq_v: f64| -> f64 {
            if ta_eff > 1e-5 {
                shape_lf(ph, oq_v, skew_eff, p.closure_sharpness, ext.opening_power, ext.closing_power, ta_eff)
            } else if ext.opening_power == 1.0 && ext.closing_power == 1.0 {
                shape(ph, oq_v, skew_eff, p.closure_sharpness)
            } else {
                shape_ext(ph, oq_v, skew_eff, p.closure_sharpness, ext.opening_power, ext.closing_power)
            }
        };
        let mut pulse = if ext.fold_asymmetry > 0.0 {
            let mut ph_r = self.phase - self.asym_phase_lag * oq;
            if ph_r < 0.0 {
                ph_r += 1.0;
            }
            let w_l = 0.5 * (1.0 + self.asym_amp_diff);
            let w_r = 0.5 * (1.0 - self.asym_amp_diff);
            w_l * eval_shape(self.phase, oq) + w_r * eval_shape(ph_r, oq)
        } else {
            eval_shape(self.phase, oq)
        };
        if p.fry > 0.3 {
            // second, weaker pulse shortly after the first (double pulsing typical of fry)
            let ph2 = self.phase - 0.38;
            if ph2 > 0.0 {
                pulse += 0.55 * smoothstep(0.3, 0.8, p.fry) * eval_shape(ph2, oq * 0.8);
            }
        }
        let effort_scale = 0.45 + 0.75 * p.effort;
        let sc = self.sm_coef;
        self.amp_sm += sc * (p.amplitude * effort_scale - self.amp_sm);
        self.closure_sm += sc * (p.closure - self.closure_sm);
        self.static_sm += sc * (p.abduction + chink_eff - self.static_sm);
        let mut vib = self.amp_sm * self.cycle_amp * self.voicing_sm * pulse;
        // Nonlinear Level-2 source-tract acoustic pressure coupling (Titze 2008):
        // bounded mucosal cover deflection driven by AC transglottal pressure ripple (dp - dp_sm).
        if ext.tract_coupling > 0.0 {
            let dp_ref = js_max(self.dp_sm.abs(), 3.0 * CM_H2O);
            let dp_ac = clamp((dp - self.dp_sm) / dp_ref, -1.5, 1.5);
            self.tc_sm += self.tc_coef * (dp_ac - self.tc_sm);
            let tc_mod = 1.0 + 0.35 * ext.tract_coupling * tanh(1.4 * self.tc_sm);
            vib *= tc_mod;
        }
        // Pitch-synchronous glottal jet vortex-shedding modulation (Krane 2005):
        // peaks during late-open / closing jet deceleration phase.
        if ext.jet_phase_mod > 0.0 {
            let d = (self.phase - 0.85 * oq) / js_max(0.15, 0.35 * oq);
            let burst = exp(-0.5 * d * d);
            let m = ext.jet_phase_mod;
            self.jet_mod = (1.0 - 0.75 * m) + 2.0 * m * burst;
        } else {
            self.jet_mod = 1.0;
        }
        let statics = self.static_sm * (1.0 - 0.92 * self.closure_sm);
        let a = js_max(0.0, vib + statics);
        self.area = a;
        a
    }

    pub fn cycle_phase(&self) -> f64 {
        self.phase
    }

    /// How many of the smoothed values are denormal (for tests: none should be).
    pub fn denormal_states(&self) -> usize {
        [self.dp_sm, self.voicing_sm, self.amp_sm, self.closure_sm, self.static_sm, self.tc_sm]
            .iter()
            .filter(|x| crate::airway::network::is_denormal(**x))
            .count()
    }

    /// Zero the smoothed values that have decayed to nothing (see `AirwayNetwork::flush_tiny`):
    /// with the breath off or the folds apart each of them heads for zero and would otherwise
    /// stall among the denormals. Called at control rate.
    pub fn flush_tiny(&mut self) {
        use crate::airway::network::tiny;
        tiny(&mut self.dp_sm);
        tiny(&mut self.voicing_sm);
        tiny(&mut self.amp_sm);
        tiny(&mut self.closure_sm);
        tiny(&mut self.static_sm);
        tiny(&mut self.tc_sm);
    }
}

/// Normalised area pulse (0..1) at cycle phase ph.
#[inline]
fn shape(ph: f64, oq: f64, skew: f64, sharp: f64) -> f64 {
    if ph >= oq {
        return 0.0;
    }
    let t = ph / oq;
    let s = clamp(skew, 0.3, 0.9);
    if t < s {
        return 0.5 - 0.5 * cos((PI * t) / s);
    }
    let u = (t - s) / (1.0 - s);
    let soft = 0.5 + 0.5 * cos(PI * u);
    let hard = cos(0.5 * PI * u);
    soft + (hard - soft) * sharp
}

/// Extended normalised area pulse with independent opening & closing curvature exponents
/// (Fant, Liljencrants & Lin 1985).
#[inline]
fn shape_ext(ph: f64, oq: f64, skew: f64, sharp: f64, open_pow: f64, close_pow: f64) -> f64 {
    if ph >= oq {
        return 0.0;
    }
    let t = ph / oq;
    let s = clamp(skew, 0.3, 0.9);
    if t < s {
        let base = 0.5 - 0.5 * cos((PI * t) / s);
        return if open_pow == 1.0 { base } else { pow(js_max(0.0, base), open_pow) };
    }
    let u = (t - s) / (1.0 - s);
    let soft = 0.5 + 0.5 * cos(PI * u);
    let hard = cos(0.5 * PI * u);
    let base = soft + (hard - soft) * sharp;
    if close_pow == 1.0 { base } else { pow(js_max(0.0, base), close_pow) }
}

/// Extended LF normalised area pulse with continuous C0 exponential mucosal-zippering return phase
/// (Fant, Liljencrants & Lin 1985; spectral corner F_a = f_0 / (2π·Ta)).
#[inline]
pub fn shape_lf(ph: f64, oq: f64, skew: f64, sharp: f64, open_pow: f64, close_pow: f64, ta: f64) -> f64 {
    if ta <= 1e-5 {
        return if open_pow == 1.0 && close_pow == 1.0 {
            shape(ph, oq, skew, sharp)
        } else {
            shape_ext(ph, oq, skew, sharp, open_pow, close_pow)
        };
    }
    let a_knee = clamp(ta * 2.2, 0.0, 0.42);
    if ph < oq {
        let t = ph / oq;
        let s = clamp(skew, 0.3, 0.9);
        if t < s {
            let base = 0.5 - 0.5 * cos((PI * t) / s);
            return if open_pow == 1.0 { base } else { pow(js_max(0.0, base), open_pow) };
        }
        let u = (t - s) / (1.0 - s);
        let soft = 0.5 + 0.5 * cos(PI * u);
        let hard = cos(0.5 * PI * u);
        let raw = soft + (hard - soft) * sharp;
        let close_raw = if close_pow == 1.0 { raw } else { pow(js_max(0.0, raw), close_pow) };
        return a_knee + (1.0 - a_knee) * close_raw;
    }
    let t_rem = 1.0 - oq;
    if t_rem <= 1e-4 {
        return 0.0;
    }
    let alpha = 1.0 / js_max(0.008, ta);
    let e_end = exp(-alpha * t_rem);
    js_max(0.0, a_knee * (exp(-alpha * (ph - oq)) - e_end) / js_max(1e-9, 1.0 - e_end))
}

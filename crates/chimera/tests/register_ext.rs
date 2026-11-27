//! F0-coupled vocal register biomechanics (M1 chest <-> M2 head/falsetto CT/TA transition)
//! and LF exponential mucosal-zippering return phase (Ta) tests (Fant et al. 1985; Titze 1994;
//! Henrich et al. 2005 — Round 11).
use chimera::RegisterExtConfig;
use chimera::analysis::fft::Fft;
use chimera::anatomy::human::BodyName;
use chimera::sources::glottis::{GlottisExtConfig, register_blend, shape_lf};
use chimera::voice::human_airway::{
    AirwayExtensions, LarynxExtConfig, NasalExtConfig, OralAnatomyConfig, PiriformConfig, RadiationExtConfig, WallExtConfig,
};
use chimera::voice::human_voice::{HumanVoice, ResonanceBias, SourcePatch, oversample_for};

fn band_db(sig: &[f32], fs: f64, lo: f64, hi: f64) -> f64 {
    let n = 4096;
    let fft = Fft::new(n);
    let start = sig.len() / 2;
    let mut re: Vec<f64> = (0..n)
        .map(|i| sig[start + i] as f64 * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()))
        .collect();
    let mut im = vec![0.0; n];
    fft.transform(&mut re, &mut im);
    let (mut s, mut c) = (0.0, 0usize);
    for i in 0..n / 2 {
        let f = i as f64 * fs / n as f64;
        if f >= lo && f <= hi {
            s += re[i] * re[i] + im[i] * im[i];
            c += 1;
        }
    }
    10.0 * (s / c.max(1) as f64).max(1e-20).log10()
}

fn rms_db(sig: &[f32]) -> f64 {
    let half = &sig[sig.len() / 2..];
    let p = half.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / half.len().max(1) as f64;
    10.0 * p.max(1e-20).log10()
}

#[test]
fn lf_return_phase_ta_is_c0_continuous_and_smoothly_rolls_off_high_harmonics() {
    // 1) Mathematical C0 continuity & boundary invariants of shape_lf
    for oq in [0.45, 0.65, 0.88] {
        for ta in [0.02, 0.08, 0.18, 0.25] {
            let a0 = shape_lf(0.0, oq, 0.65, 0.6, 1.1, 0.8, ta);
            let a_left = shape_lf(oq - 1e-9, oq, 0.65, 0.6, 1.1, 0.8, ta);
            let a_right = shape_lf(oq, oq, 0.65, 0.6, 1.1, 0.8, ta);
            let a_end = shape_lf(1.0 - 1e-9, oq, 0.65, 0.6, 1.1, 0.8, ta);
            assert!(a0.abs() < 1e-12, "shape_lf(0) must be 0, got {a0}");
            assert!(
                (a_left - a_right).abs() < 1e-5,
                "C0 continuity broken at ph=oq={oq}, ta={ta}: left={a_left}, right={a_right}"
            );
            assert!(a_end.abs() < 1e-4, "shape_lf(1.0) must decay to 0, got {a_end}");
            // Verify non-negativity & absence of jumps over fine grid
            let mut prev = 0.0;
            for step in 0..=1000 {
                let ph = step as f64 / 1000.0;
                let y = shape_lf(ph, oq, 0.65, 0.6, 1.1, 0.8, ta);
                assert!(y.is_finite() && (-1e-12..=1.0001).contains(&y), "invalid y={y} at ph={ph}");
                if step > 0 {
                    assert!((y - prev).abs() < 0.05, "waveform jump detected at ph={ph}: {prev} -> {y}");
                }
                prev = y;
            }
        }
    }

    // 2) Acoustic high-frequency spectral roll-off: Ta 0.0 -> 0.08 -> 0.18 monotonically softens HF slope
    let render_ta = |ta: f64| -> (f64, f64) {
        let mut v = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
        v.set_source(&SourcePatch {
            f0: Some(260.0),
            pressure: Some(9.0),
            tension: Some(0.65),
            brightness: Some(0.45),
            drift: Some(0.0),
            roughness: Some(0.0),
            ..Default::default()
        });
        v.set_register_ext(RegisterExtConfig {
            return_phase_ta: ta,
            ..Default::default()
        });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        assert!(out.iter().all(|x| x.is_finite()));
        assert_eq!(v.denormal_states(), 0);
        let lf = band_db(&out, 48000.0, 200.0, 650.0);
        let hf = band_db(&out, 48000.0, 2000.0, 5500.0);
        // Check absence of sample-to-sample clicks/spikes in steady-state
        let steady = &out[out.len() / 2..];
        let peak = steady.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let max_diff = steady.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1.2 * peak.max(1e-4), "unexpected discontinuity/spike at ta={ta}");
        (hf - lf, hf)
    };

    let (tilt0, _) = render_ta(0.0);
    let (tilt1, _) = render_ta(0.08);
    let (tilt2, _) = render_ta(0.18);
    println!("LF return_phase_ta 0.0 -> 0.08 -> 0.18 HF/LF tilt (dB): {tilt0:+.2} -> {tilt1:+.2} -> {tilt2:+.2}");
    assert!(
        tilt1 < tilt0 - 1.5,
        "Ta=0.08 must roll off 2-5.5 kHz relative to Ta=0.0 by >1.5 dB ({tilt0:+.2} -> {tilt1:+.2} dB)"
    );
    assert!(
        tilt2 < tilt1 - 1.5,
        "Ta=0.18 must roll off 2-5.5 kHz further than Ta=0.08 by >1.5 dB ({tilt1:+.2} -> {tilt2:+.2} dB)"
    );
}

#[test]
fn f0_coupled_register_transition_differentiates_m1_chest_and_m2_head() {
    let reg_cfg = RegisterExtConfig {
        return_phase_ta: 0.0,
        passaggio_hz: 360.0,
        transition_st: 4.0,
        reg_ta_add: 0.10,
        reg_oq_shift: 0.15,
        reg_skew_shift: -0.10,
        reg_chink_add: 0.015,
        reg_pressure_scale: -0.25,
        reg_epilarynx_shift: -0.15,
        reg_larynx_shift: 0.15,
    };
    let b_lo = register_blend(220.0, reg_cfg);
    let b_mid = register_blend(360.0, reg_cfg);
    let b_hi = register_blend(520.0, reg_cfg);
    println!("register_blend (passaggio=360 Hz, 4 st): 220 Hz={b_lo:.3}, 360 Hz={b_mid:.3}, 520 Hz={b_hi:.3}");
    assert!(b_lo < 0.20 && (b_mid - 0.5).abs() < 1e-6 && b_hi > 0.80);

    let measure = |f0: f64, enabled: bool| -> (f64, f64, f64) {
        let mut v = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
        v.set_source(&SourcePatch {
            f0: Some(f0),
            pressure: Some(6.5),
            tension: Some(0.60),
            brightness: Some(0.35),
            drift: Some(0.0),
            roughness: Some(0.0),
            glide: Some(0.002),
            ..Default::default()
        });
        if enabled {
            v.set_register_ext(reg_cfg);
        }
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        let mut tele = chimera::voice::human_voice::VoiceTelemetry::default();
        v.telemetry(&mut tele);
        let h12 = band_db(&out, 48000.0, 0.8 * f0, 2.3 * f0);
        let hf = band_db(&out, 48000.0, 2000.0, 5000.0);
        (hf - h12, rms_db(&out), tele.p_lung)
    };

    let (tilt_lo_off, rms_lo_off, p_lo_off) = measure(220.0, false);
    let (tilt_lo_on, rms_lo_on, p_lo_on) = measure(220.0, true);
    let (tilt_hi_off, rms_hi_off, p_hi_off) = measure(520.0, false);
    let (tilt_hi_on, rms_hi_on, p_hi_on) = measure(520.0, true);

    let dtilt_lo = tilt_lo_on - tilt_lo_off;
    let dtilt_hi = tilt_hi_on - tilt_hi_off;
    let drms_lo = rms_lo_on - rms_lo_off;
    let drms_hi = rms_hi_on - rms_hi_off;
    println!(
        "M1 (220 Hz) vs M2 (520 Hz) deltas: dTilt = {dtilt_lo:+.2} vs {dtilt_hi:+.2} dB; dRMS = {drms_lo:+.2} vs {drms_hi:+.2} dB; p_lung = {p_lo_off:.2}->{p_lo_on:.2} vs {p_hi_off:.2}->{p_hi_on:.2} cmH2O"
    );
    // In M2 (520 Hz), higher Ta + higher OQ + lower skew + lower pressure must produce much stronger
    // high-frequency softening, lung pressure reduction, and level attenuation than in M1 (220 Hz)
    assert!(
        dtilt_hi < dtilt_lo - 2.5,
        "M2 (520 Hz) should soften HF tilt by >2.5 dB more than M1 (220 Hz): {dtilt_lo:+.2} vs {dtilt_hi:+.2} dB"
    );
    assert!(
        drms_hi < drms_lo - 1.5,
        "M2 (520 Hz) with reg_pressure_scale=-0.25 should reduce RMS by >1.5 dB more than M1 (220 Hz): {drms_lo:+.2} vs {drms_hi:+.2} dB"
    );
    assert!(
        p_hi_on < p_lo_on * 0.86,
        "M2 lung pressure ({p_hi_on:.2}) should be substantially lower than M1 ({p_lo_on:.2}) under reg_pressure_scale=-0.25"
    );
}

#[test]
fn register_ext_default_matches_none_bit_for_bit() {
    let run = |cfg: Option<RegisterExtConfig>| -> Vec<f32> {
        let mut v = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
        v.set_source(&SourcePatch {
            f0: Some(340.0),
            pressure: Some(8.5),
            ..Default::default()
        });
        if let Some(c) = cfg {
            v.set_register_ext(c);
        }
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 4800];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        out
    };
    let a = run(None);
    let b = run(Some(RegisterExtConfig::default()));
    assert_eq!(
        a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()),
        None,
        "default RegisterExtConfig must be 100% bit-identical to None"
    );
}

#[test]
fn register_ext_with_all_8_extensions_holds_across_rates_extremes_and_block_sizes() {
    let corners = [
        // Extreme M2 head/falsetto softening corner
        RegisterExtConfig {
            return_phase_ta: 0.22,
            passaggio_hz: 160.0,
            transition_st: 1.5,
            reg_ta_add: 0.22,
            reg_oq_shift: 0.25,
            reg_skew_shift: -0.28,
            reg_chink_add: 0.05,
            reg_pressure_scale: -0.45,
            reg_epilarynx_shift: -0.45,
            reg_larynx_shift: -0.60,
        },
        // Extreme pressed/belting upper-register corner
        RegisterExtConfig {
            return_phase_ta: 0.05,
            passaggio_hz: 650.0,
            transition_st: 14.0,
            reg_ta_add: -0.12,
            reg_oq_shift: -0.20,
            reg_skew_shift: 0.15,
            reg_chink_add: 0.0,
            reg_pressure_scale: 0.55,
            reg_epilarynx_shift: 0.45,
            reg_larynx_shift: 0.60,
        },
        // Realistic adult female M1<->M2 passaggio configuration
        RegisterExtConfig {
            return_phase_ta: 0.04,
            passaggio_hz: 365.0,
            transition_st: 4.5,
            reg_ta_add: 0.09,
            reg_oq_shift: 0.12,
            reg_skew_shift: -0.10,
            reg_chink_add: 0.012,
            reg_pressure_scale: -0.18,
            reg_epilarynx_shift: -0.12,
            reg_larynx_shift: 0.10,
        },
    ];

    let ext_all = AirwayExtensions {
        piriform: Some(PiriformConfig {
            left_len_cm: 1.15,
            right_len_cm: 1.35,
            left_area_cm2: 0.30,
            right_area_cm2: 0.35,
            tap_cm: 2.2,
            damping: 3.0,
        }),
        larynx_ext: Some(LarynxExtConfig {
            epilarynx_len_scale: 0.88,
            epilarynx_area_scale: 0.65,
            ventricle_vol_cm3: 0.20,
            ventricle_neck_area_cm2: 0.35,
            ventricle_neck_len_cm: 0.35,
            vallecula_len_cm: 0.85,
            vallecula_area_cm2: 0.35,
            vallecula_tap_cm: 3.5,
            vallecula_damping: 2.5,
        }),
        oral_anatomy: Some(OralAnatomyConfig {
            oral_len_scale: 0.88,
            palate_height_cm: 0.20,
            oral_area_scale: 0.90,
            pharynx_area_scale: 1.10,
            tongue_x_bias: 0.35,
            tongue_y_bias: 0.10,
            jaw_bias: 0.15,
            vowel_space_scale: 1.05,
            f0_jaw_tuning: 0.60,
            vestibule_vol_cm3: 0.60,
        }),
        wall_ext: Some(WallExtConfig {
            pharynx_mass_scale: 0.70,
            pharynx_res_scale: 2.10,
            oral_stiff_scale: 3.0,
            pharynx_skin_rad: 0.12,
            viscous_scale: 1.50,
            viscous_omega_hz: 1500.0,
            ..Default::default()
        }),
        radiation_ext: Some(RadiationExtConfig {
            lip_inertance_scale: 0.85,
            lip_resistance_scale: 1.15,
            head_radius_cm: 8.2,
            baffle_strength: 0.70,
            nostril_delay_cm: 2.0,
            nostril_gain: 0.75,
        }),
        nasal_ext: Some(NasalExtConfig {
            nasal_len_scale: 0.96,
            nasal_area_scale: 1.10,
            nasal_damping: 1.15,
            maxillary_vol_scale: 0.85,
            maxillary_neck_scale: 1.20,
            sphenoid_vol_cm3: 4.5,
            sphenoid_neck_area_cm2: 0.14,
            frontal_vol_cm3: 4.0,
            frontal_neck_area_cm2: 0.11,
        }),
        ..Default::default()
    };
    let gext = GlottisExtConfig {
        opening_power: 1.2,
        closing_power: 0.65,
        chink_cm2: Some(0.015),
        fold_asymmetry: 0.04,
        tract_coupling: 0.35,
        jet_noise_gain: 2.0,
        jet_noise_lp_hz: 6800.0,
        jet_phase_mod: 0.65,
    };

    // 1) Multi-rate time-domain stability & zero denormals at 16 / 48 / 96 kHz
    for body_name in [BodyName::Female, BodyName::Child] {
        for rcfg in corners {
            for fs_out in [16000.0, 48000.0, 96000.0] {
                let mut v = HumanVoice::new_with_config(fs_out, body_name.body(), oversample_for(fs_out), ext_all);
                v.set_source(&SourcePatch { f0: Some(497.0), pressure: Some(11.0), ..Default::default() });
                v.set_resonance_bias(ResonanceBias { velum: 0.25, ..Default::default() });
                v.set_glottis_ext(gext);
                v.set_register_ext(rcfg);
                v.set_gate(1.0);
                let mut out = vec![0.0f32; (fs_out * 0.20) as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} rcfg={rcfg:?} produced NaN/Inf");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    // 2) Block-size independence with ALL 8 extensions active simultaneously
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, ext_all);
        v.set_source(&SourcePatch { f0: Some(497.0), pressure: Some(11.0), ..Default::default() });
        v.set_resonance_bias(ResonanceBias { velum: 0.25, ..Default::default() });
        v.set_glottis_ext(gext);
        v.set_register_ext(corners[2]);
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 4800];
        for ch in out.chunks_mut(block) {
            v.render(ch);
        }
        out
    };
    let r128 = run(128);
    for block in [1usize, 77, 1024] {
        let got = run(block);
        let diff = r128.iter().zip(&got).position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(diff, None, "register_ext block size {block} diverged at sample {diff:?}");
    }
}

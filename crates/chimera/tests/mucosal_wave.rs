//! Titze (1988) F0-locked two-margin vertical mucosal-wave glottis, C1 smooth LF return-phase
//! knee, 2nd-harmonic cover-body mode, and dynamic convergent/divergent exit pressure recovery
//! tests (Round 19).
use chimera::{
    AeroLossConfig, ArticCalConfig, ExpressionConfig, MucosalWaveConfig, RegisterExtConfig, TongueExtConfig, TractProfileConfig,
};
use chimera::analysis::fft::Fft;
use chimera::analysis::pitch::{YinOpts, yin_pitch};
use chimera::anatomy::human::BodyName;
use chimera::sources::glottis::{GlottisExtConfig, shape_lf_mw};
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

#[test]
fn mucosal_wave_default_matches_none_bit_for_bit_and_parses_both_cases() {
    let run = |mw: Option<MucosalWaveConfig>| -> Vec<f32> {
        let mut v = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
        v.set_source(&SourcePatch { f0: Some(330.0), pressure: Some(8.5), ..Default::default() });
        if let Some(cfg) = mw {
            v.set_mucosal_wave(cfg);
        }
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 4800];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        out
    };
    let a = run(None);
    let b = run(Some(MucosalWaveConfig::default()));
    assert_eq!(
        a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()),
        None,
        "MucosalWaveConfig::default() must be 100% bit-identical to None"
    );

    let j_snake = serde_json::json!({
        "mucosal_phase_lag": 0.22,
        "upper_amp_ratio": 0.92,
        "margin_smooth_eps": 0.05,
        "return_knee_ratio": 0.25,
        "return_c1_blend": 0.70,
        "cover_harm2_amp": 0.18,
        "cover_harm2_phase": 0.65,
        "conv_div_kex_mod": 0.25
    });
    let j_camel = serde_json::json!({
        "mucosalPhaseLag": 0.22,
        "upperAmpRatio": 0.92,
        "marginSmoothEps": 0.05,
        "returnKneeRatio": 0.25,
        "returnC1Blend": 0.70,
        "coverHarm2Amp": 0.18,
        "coverHarm2Phase": 0.65,
        "convDivKexMod": 0.25
    });
    let c1: MucosalWaveConfig = serde_json::from_value(j_snake).unwrap();
    let c2: MucosalWaveConfig = serde_json::from_value(j_camel).unwrap();
    assert_eq!(c1, c2);
    assert!(c1.is_active());
    assert!(!MucosalWaveConfig::default().is_active());
}

#[test]
fn mucosal_wave_preserves_exact_f0_lock_c1_continuity_and_shapes_waveform_and_harmonics() {
    // 1) Mathematical C1 smoothness of shape_lf_mw across ph = oq (no derivative jump!)
    let mw_c1 = MucosalWaveConfig {
        return_knee_ratio: 0.28,
        return_c1_blend: 0.85,
        ..Default::default()
    };
    let oq = 0.68;
    let h = 1e-4;
    let d_left = (shape_lf_mw(oq, oq, 0.75, 0.9, 1.0, 1.0, 0.08, mw_c1)
        - shape_lf_mw(oq - h, oq, 0.75, 0.9, 1.0, 1.0, 0.08, mw_c1))
        / h;
    let d_right = (shape_lf_mw(oq + h, oq, 0.75, 0.9, 1.0, 1.0, 0.08, mw_c1)
        - shape_lf_mw(oq, oq, 0.75, 0.9, 1.0, 1.0, 0.08, mw_c1))
        / h;
    let y_end = shape_lf_mw(1.0, oq, 0.75, 0.9, 1.0, 1.0, 0.08, mw_c1);
    println!("shape_lf_mw C1 check at ph=oq={oq}: d_left={d_left:.3}, d_right={d_right:.3}, y(1.0)={y_end:.6}");
    assert!((d_left - d_right).abs() < 0.15, "C1 fillet must eliminate derivative kink at ph=oq ({d_left:.3} vs {d_right:.3})");
    assert_eq!(y_end, 0.0, "shape_lf_mw(1.0) must be strictly 0.0");

    // 2) Exact F0 lock (< 0.5% error across 130..497 Hz) + measurable closing spike & harmonic shaping
    let mw_cfg = MucosalWaveConfig {
        mucosal_phase_lag: 0.22,
        upper_amp_ratio: 0.95,
        margin_smooth_eps: 0.05,
        return_knee_ratio: 0.22,
        return_c1_blend: 0.70,
        cover_harm2_amp: 0.18,
        cover_harm2_phase: 0.40,
        conv_div_kex_mod: 0.25,
    };
    let fs = 48000.0;
    for target_f0 in [140.0, 260.0, 497.0] {
        let mut v = HumanVoice::new(fs, BodyName::Female.body(), 2);
        v.set_source(&SourcePatch {
            f0: Some(target_f0),
            pressure: Some(8.5),
            tension: Some(0.60),
            brightness: Some(0.55),
            drift: Some(0.0),
            roughness: Some(0.0),
            glide: Some(0.002),
            ..Default::default()
        });
        v.set_mucosal_wave(mw_cfg);
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        let frame: Vec<f64> = out[14000..18096].iter().map(|&x| x as f64).collect();
        let est = yin_pitch(&frame, fs, YinOpts { min_f0: Some(80.0), max_f0: Some(650.0), ..Default::default() });
        let rel_err = (est.f0 - target_f0).abs() / target_f0;
        println!("MucosalWave F0 lock: target={target_f0:.1} Hz -> measured={:.2} Hz (err={:.3}%)", est.f0, rel_err * 100.0);
        assert!(rel_err < 0.005, "mucosal_wave must hold F0 within <0.5% (target {target_f0}, got {:.2})", est.f0);
    }

    // 3) Compare waveform closing spike asymmetry & harmonic balance (OFF vs ON)
    let measure = |mw: Option<MucosalWaveConfig>| -> (f64, f64, f64) {
        let mut v = HumanVoice::new(fs, BodyName::Female.body(), 2);
        v.set_source(&SourcePatch {
            f0: Some(250.0),
            pressure: Some(8.5),
            tension: Some(0.65),
            brightness: Some(0.65),
            drift: Some(0.0),
            roughness: Some(0.0),
            glide: Some(0.002),
            ..Default::default()
        });
        if let Some(cfg) = mw {
            v.set_mucosal_wave(cfg);
        }
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        let steady = &out[12000..];
        let pos_pk = steady.iter().copied().fold(0.0f32, f32::max) as f64;
        let neg_pk = steady.iter().map(|x| (-*x).max(0.0)).fold(0.0f32, f32::max) as f64;
        let h1 = band_db(&out, fs, 210.0, 290.0);
        let h2 = band_db(&out, fs, 460.0, 540.0);
        let hf = band_db(&out, fs, 2200.0, 5200.0);
        (neg_pk / pos_pk.max(1e-6), h1 - h2, h1 - hf)
    };
    let (asym0, h12_0, h1hf_0) = measure(None);
    let (asym1, h12_1, h1hf_1) = measure(Some(mw_cfg));
    println!(
        "MucosalWave OFF->ON (250 Hz): neg/pos spike {asym0:.3} -> {asym1:.3}, H1-H2 {h12_0:+.2} -> {h12_1:+.2} dB, H1-HF {h1hf_0:+.2} -> {h1hf_1:+.2} dB"
    );
    assert!(
        (asym1 - asym0).abs() > 0.05 || (h12_1 - h12_0).abs() > 0.8 || (h1hf_1 - h1hf_0).abs() > 1.5,
        "mucosal_wave must measurably shape closing spike asymmetry and harmonic balance"
    );
}

#[test]
fn mucosal_wave_with_all_13_extensions_holds_across_rates_extremes_and_block_sizes() {
    let corners = [
        MucosalWaveConfig {
            mucosal_phase_lag: 0.45,
            upper_amp_ratio: 0.50,
            margin_smooth_eps: 0.005,
            return_knee_ratio: 0.55,
            return_c1_blend: 1.0,
            cover_harm2_amp: -0.38,
            cover_harm2_phase: -std::f64::consts::PI,
            conv_div_kex_mod: -0.45,
        },
        MucosalWaveConfig {
            mucosal_phase_lag: 0.45,
            upper_amp_ratio: 1.50,
            margin_smooth_eps: 0.30,
            return_knee_ratio: 0.55,
            return_c1_blend: 1.0,
            cover_harm2_amp: 0.38,
            cover_harm2_phase: std::f64::consts::PI,
            conv_div_kex_mod: 0.45,
        },
        MucosalWaveConfig {
            mucosal_phase_lag: 0.22,
            upper_amp_ratio: 0.95,
            margin_smooth_eps: 0.05,
            return_knee_ratio: 0.22,
            return_c1_blend: 0.70,
            cover_harm2_amp: 0.16,
            cover_harm2_phase: 0.50,
            conv_div_kex_mod: 0.25,
        },
    ];

    let ext_all = AirwayExtensions {
        piriform: Some(PiriformConfig { left_len_cm: 1.15, right_len_cm: 1.35, left_area_cm2: 0.30, right_area_cm2: 0.35, tap_cm: 2.2, damping: 3.0 }),
        larynx_ext: Some(LarynxExtConfig { epilarynx_len_scale: 0.88, epilarynx_area_scale: 0.65, ventricle_vol_cm3: 0.20, ventricle_neck_area_cm2: 0.35, ventricle_neck_len_cm: 0.35, vallecula_len_cm: 0.85, vallecula_area_cm2: 0.35, vallecula_tap_cm: 3.5, vallecula_damping: 2.5 }),
        oral_anatomy: Some(OralAnatomyConfig { oral_len_scale: 0.88, palate_height_cm: 0.20, oral_area_scale: 0.90, pharynx_area_scale: 1.10, tongue_x_bias: 0.35, tongue_y_bias: 0.10, jaw_bias: 0.15, vowel_space_scale: 1.05, f0_jaw_tuning: 0.60, vestibule_vol_cm3: 0.60 }),
        wall_ext: Some(WallExtConfig { pharynx_mass_scale: 0.70, pharynx_res_scale: 2.10, oral_stiff_scale: 3.0, pharynx_skin_rad: 0.12, viscous_scale: 1.50, viscous_omega_hz: 1500.0, ..Default::default() }),
        radiation_ext: Some(RadiationExtConfig { lip_inertance_scale: 0.85, lip_resistance_scale: 1.15, head_radius_cm: 8.2, baffle_strength: 0.70, nostril_delay_cm: 2.0, nostril_gain: 0.75 }),
        nasal_ext: Some(NasalExtConfig { nasal_len_scale: 0.96, nasal_area_scale: 1.10, nasal_damping: 1.15, maxillary_vol_scale: 0.85, maxillary_neck_scale: 1.20, sphenoid_vol_cm3: 4.5, sphenoid_neck_area_cm2: 0.14, frontal_vol_cm3: 4.0, frontal_neck_area_cm2: 0.11 }),
        tongue_ext: Some(TongueExtConfig { aspect_x: 1.06, aspect_y: 0.94, back_bulge_cm: 0.18, front_bulge_cm: -0.14, blade_lift_cm: 0.12, root_bias_cm: 0.15, oral_area_beta: 1.52, pharynx_area_beta: 1.32, sublingual_vol_cm3: 0.75, sublingual_neck_area_cm2: 0.30 }),
        aero_loss: Some(AeroLossConfig { hf_visc_gain: 1.6, hf_visc_hz: 2200.0, epi_inlet_scale: 0.85, epi_taper: 0.35, epi_flare_frac: 0.25, glottis_thickness_scale: 1.35, glottis_kin: 0.45, glottis_kex: 0.85, glottis_slit_scale: 1.15 }),
        tract_profile: Some(TractProfileConfig { c1: 0.12, c2: -0.18, c3: 0.09, c4: 0.15, c5: -0.12, c6: -0.22, c7: 0.10, c8: 0.24, s1: -0.14, s2: 0.11, lip_area_scale: 1.18 }),
    };
    let gext = GlottisExtConfig { opening_power: 1.2, closing_power: 0.65, chink_cm2: Some(0.015), fold_asymmetry: 0.04, tract_coupling: 0.35, jet_noise_gain: 2.0, jet_noise_lp_hz: 6800.0, jet_phase_mod: 0.65 };
    let rcfg = RegisterExtConfig { return_phase_ta: 0.04, passaggio_hz: 365.0, transition_st: 4.5, reg_ta_add: 0.09, reg_oq_shift: 0.12, reg_skew_shift: -0.10, reg_chink_add: 0.012, reg_pressure_scale: -0.18, reg_epilarynx_shift: -0.12, reg_larynx_shift: 0.10 };
    let expr = ExpressionConfig { breath_attack_s: 0.040, breath_release_s: 0.055, pitch_glide_s: 0.045, legato_gap_s: 0.16 };
    let ac = ArticCalConfig { tb_x_scale: 1.15, back_to_tb_y: -0.22, f0_tune_start_hz: 340.0, f0_tune_tb_y: 0.25, ..Default::default() };

    for body_name in [BodyName::Female, BodyName::Child] {
        for mw in corners {
            for fs_out in [16000.0, 48000.0, 96000.0] {
                let mut v = HumanVoice::new_with_config(fs_out, body_name.body(), oversample_for(fs_out), ext_all);
                v.set_source(&SourcePatch { f0: Some(460.0), pressure: Some(10.0), ..Default::default() });
                v.set_resonance_bias(ResonanceBias { velum: 0.20, epilarynx: 0.45, ..Default::default() });
                v.set_glottis_ext(gext);
                v.set_register_ext(rcfg);
                v.set_expression(expr);
                v.set_artic_cal(ac);
                v.set_mucosal_wave(mw);
                v.set_gate(1.0);
                let mut out = vec![0.0f32; (fs_out * 0.20) as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} mw={mw:?} produced NaN/Inf");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, ext_all);
        v.set_source(&SourcePatch { f0: Some(460.0), pressure: Some(10.0), ..Default::default() });
        v.set_resonance_bias(ResonanceBias { velum: 0.20, epilarynx: 0.45, ..Default::default() });
        v.set_glottis_ext(gext);
        v.set_register_ext(rcfg);
        v.set_expression(expr);
        v.set_artic_cal(ac);
        v.set_mucosal_wave(corners[2]);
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
        assert_eq!(diff, None, "mucosal_wave block size {block} diverged at sample {diff:?}");
    }
}

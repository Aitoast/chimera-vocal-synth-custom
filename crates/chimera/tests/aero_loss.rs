//! Passive Foster-1 sqrt(omega) viscous-thermal damping, speaker epilarynx taper/flare
//! geometry, and Ishizaka-Flanagan / Pelorson glottal channel aerodynamics tests (Round 16).
use chimera::{AeroLossConfig, ArticCalConfig, ExpressionConfig, RegisterExtConfig, TongueExtConfig};
use chimera::airway::frequency::{find_peaks, transfer_function};
use chimera::analysis::fft::Fft;
use chimera::anatomy::human::{BodyName, NEUTRAL};
use chimera::phonetics::planner::vowel_table;
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{
    AirwayExtensions, HumanAirway, LarynxExtConfig, NasalExtConfig, OralAnatomyConfig, PiriformConfig, RadiationExtConfig, WallExtConfig,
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
fn aero_loss_default_matches_none_bit_for_bit_and_parses_both_cases() {
    let run = |al: Option<AeroLossConfig>| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(
            48000.0,
            BodyName::Female.body(),
            2,
            AirwayExtensions { aero_loss: al, ..Default::default() },
        );
        v.set_source(&SourcePatch { f0: Some(320.0), pressure: Some(8.5), ..Default::default() });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 4800];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        out
    };
    let a = run(None);
    let b = run(Some(AeroLossConfig::default()));
    assert_eq!(
        a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()),
        None,
        "AeroLossConfig::default() must be 100% bit-identical to None"
    );

    let j_snake = serde_json::json!({
        "hf_visc_gain": 1.8,
        "hf_visc_hz": 2100.0,
        "epi_inlet_scale": 1.25,
        "epi_taper": 0.40,
        "epi_flare_frac": 0.25,
        "glottis_thickness_scale": 1.4,
        "glottis_kin": 0.55,
        "glottis_kex": 0.85,
        "glottis_slit_scale": 1.2
    });
    let j_camel = serde_json::json!({
        "hfViscGain": 1.8,
        "hfViscHz": 2100.0,
        "epiInletScale": 1.25,
        "epiTaper": 0.40,
        "epiFlareFrac": 0.25,
        "glottisThicknessScale": 1.4,
        "glottisKin": 0.55,
        "glottisKex": 0.85,
        "glottisSlitScale": 1.2
    });
    let c1: AeroLossConfig = serde_json::from_value(j_snake).unwrap();
    let c2: AeroLossConfig = serde_json::from_value(j_camel).unwrap();
    assert_eq!(c1, c2);
    assert!(c1.is_active());
    assert!(!AeroLossConfig::default().is_active());
}

#[test]
fn foster1_hf_viscous_damping_broadens_upper_formants_while_sparing_f1() {
    let freqs: Vec<f64> = (0..550).map(|i| 150.0 + 10.0 * i as f64).collect();
    let measure_tf = |gain: f64| {
        let mut air = HumanAirway::new_with_config(
            96000.0,
            BodyName::Female.body(),
            AirwayExtensions {
                aero_loss: Some(AeroLossConfig { hf_visc_gain: gain, hf_visc_hz: 2000.0, ..Default::default() }),
                ..Default::default()
            },
        );
        air.apply(&NEUTRAL, 0.0);
        air.net.snap_to_targets();
        let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), &freqs, &[air.glottis_port]);
        find_peaks(&freqs, &tf.mag, 150.0)
    };
    let p0 = measure_tf(0.0);
    let p2 = measure_tf(2.0);
    assert!(p0.len() >= 4 && p2.len() >= 4);
    println!(
        "Foster-1 TF B1..B4 (Hz): gain=0 -> ({:.1}, {:.1}, {:.1}, {:.1}) vs gain=2.0 -> ({:.1}, {:.1}, {:.1}, {:.1})",
        p0[0].bw, p0[1].bw, p0[2].bw, p0[3].bw, p2[0].bw, p2[1].bw, p2[2].bw, p2[3].bw
    );
    // B3 & B4 must broaden substantially (and peak heights drop >1.5 dB) while B1 barely moves
    assert!(p2[2].bw > p0[2].bw * 1.30, "B3 must broaden by >30% ({:.1} -> {:.1} Hz)", p0[2].bw, p2[2].bw);
    assert!(p2[3].bw > p0[3].bw * 1.25, "B4 must broaden by >25% ({:.1} -> {:.1} Hz)", p0[3].bw, p2[3].bw);
    assert!(p2[2].db < p0[2].db - 1.5, "F3 peak must damp by >1.5 dB ({:.2} -> {:.2} dB)", p0[2].db, p2[2].db);
    assert!(p2[3].db < p0[3].db - 1.5, "F4 peak must damp by >1.5 dB ({:.2} -> {:.2} dB)", p0[3].db, p2[3].db);
    assert!((p2[0].bw - p0[0].bw).abs() < 10.0, "F1 bandwidth must remain spared ({:.1} -> {:.1} Hz)", p0[0].bw, p2[0].bw);
    assert!((p2[0].db - p0[0].db).abs() < 0.6, "F1 peak must remain spared ({:.2} -> {:.2} dB)", p0[0].db, p2[0].db);

    // Time-domain verification: HF 2.5-6 kHz energy drops relative to F1 300-1000 Hz
    let render_gain = |gain: f64| -> (f64, f64) {
        let mut v = HumanVoice::new_with_config(
            48000.0,
            BodyName::Female.body(),
            2,
            AirwayExtensions {
                aero_loss: Some(AeroLossConfig { hf_visc_gain: gain, hf_visc_hz: 2000.0, ..Default::default() }),
                ..Default::default()
            },
        );
        v.set_source(&SourcePatch { f0: Some(230.0), pressure: Some(8.5), drift: Some(0.0), roughness: Some(0.0), ..Default::default() });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        assert!(out.iter().all(|x| x.is_finite()));
        assert_eq!(v.denormal_states(), 0);
        (band_db(&out, 48000.0, 300.0, 1000.0), band_db(&out, 48000.0, 2500.0, 6000.0))
    };
    let (lf0, hf0) = render_gain(0.0);
    let (lf2, hf2) = render_gain(2.0);
    let dtilt = (hf2 - lf2) - (hf0 - lf0);
    println!("Foster-1 time-domain (gain 0 -> 2.0 @ 2 kHz): LF {lf0:.2}->{lf2:.2} dB, HF {hf0:.2}->{hf2:.2} dB, dTilt={dtilt:+.2} dB");
    assert!(dtilt < -0.35, "Foster-1 hf_visc_gain=2.0 must damp 2.5-6 kHz vs 300-1000 Hz by >0.35 dB (got {dtilt:+.2} dB)");
    assert!((lf2 - lf0).abs() < 0.8, "F1 band (300-1000 Hz) must not be damped excessively (delta {:.2} dB)", lf2 - lf0);
}

#[test]
fn epilarynx_taper_flare_and_glottal_aerodynamics_modulate_cluster_and_flow_skew() {
    // 1) Epilarynx inlet/taper/flare shifts the 2.8-4.8 kHz spectral cluster
    let freqs: Vec<f64> = (0..500).map(|i| 200.0 + 10.0 * i as f64).collect();
    let tf_epi = |al: AeroLossConfig| -> Vec<f64> {
        let mut air = HumanAirway::new_with_config(
            96000.0,
            BodyName::Female.body(),
            AirwayExtensions { aero_loss: Some(al), ..Default::default() },
        );
        let mut art = vowel_table()["female"]["ɑ"].artic.apply_to(&NEUTRAL);
        art.epilarynx = 0.55;
        air.apply(&art, 0.0);
        air.net.snap_to_targets();
        transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), &freqs, &[air.glottis_port]).pressure_db
    };
    let db_base = tf_epi(AeroLossConfig::default());
    let db_flared = tf_epi(AeroLossConfig {
        epi_inlet_scale: 0.65,
        epi_taper: 0.65,
        epi_flare_frac: 0.38,
        ..Default::default()
    });
    let max_epi_delta = freqs
        .iter()
        .enumerate()
        .filter(|(_, f)| (2800.0..=4800.0).contains(*f))
        .map(|(i, _)| (db_flared[i] - db_base[i]).abs())
        .fold(0.0f64, f64::max);
    println!("Epilarynx taper/flare 2.8-4.8 kHz max |delta|: {max_epi_delta:.2} dB");
    assert!(max_epi_delta > 3.0, "epilarynx inlet/taper/flare must shift 2.8-4.8 kHz cluster by >3 dB (got {max_epi_delta:.2} dB)");

    // 2) Glottal channel aerodynamics (thickness, kex, slit) alters harmonic balance / pulse skew
    let render_glot = |al: AeroLossConfig| -> (f64, f64) {
        let mut v = HumanVoice::new_with_config(
            48000.0,
            BodyName::Female.body(),
            2,
            AirwayExtensions { aero_loss: Some(al), ..Default::default() },
        );
        v.set_source(&SourcePatch { f0: Some(250.0), pressure: Some(8.5), drift: Some(0.0), roughness: Some(0.0), ..Default::default() });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        let lf = band_db(&out, 48000.0, 200.0, 700.0);
        let hf = band_db(&out, 48000.0, 2000.0, 5500.0);
        // Peak positive vs negative asymmetry in radiated pressure derivative (reflects glottal closure spike)
        let steady = &out[out.len() / 2..];
        let pos_pk = steady.iter().copied().fold(0.0f32, f32::max) as f64;
        let neg_pk = steady.iter().map(|x| (-*x).max(0.0)).fold(0.0f32, f32::max) as f64;
        (hf - lf, neg_pk / pos_pk.max(1e-6))
    };
    let (tilt_thin, asym_thin) = render_glot(AeroLossConfig {
        glottis_thickness_scale: 0.45,
        glottis_kex: 0.50,
        glottis_slit_scale: 0.55,
        ..Default::default()
    });
    let (tilt_thick, asym_thick) = render_glot(AeroLossConfig {
        glottis_thickness_scale: 2.20,
        glottis_kex: 1.40,
        glottis_slit_scale: 1.85,
        ..Default::default()
    });
    println!(
        "Glottal aerodynamics thin->thick: HF/LF tilt {tilt_thin:+.2} -> {tilt_thick:+.2} dB, neg/pos spike ratio {asym_thin:.3} -> {asym_thick:.3}"
    );
    assert!(
        (tilt_thick - tilt_thin).abs() > 1.2 || (asym_thick - asym_thin).abs() > 0.08,
        "glottal channel aerodynamics must measurably alter harmonic balance or closure spike ratio"
    );
}

#[test]
fn aero_loss_with_all_extensions_holds_across_rates_extremes_and_block_sizes() {
    let corners = [
        AeroLossConfig {
            hf_visc_gain: 4.0,
            hf_visc_hz: 800.0,
            epi_inlet_scale: 0.45,
            epi_taper: -0.60,
            epi_flare_frac: 0.05,
            glottis_thickness_scale: 0.35,
            glottis_kin: 0.08,
            glottis_kex: 0.40,
            glottis_slit_scale: 0.45,
        },
        AeroLossConfig {
            hf_visc_gain: 4.0,
            hf_visc_hz: 5500.0,
            epi_inlet_scale: 2.00,
            epi_taper: 0.80,
            epi_flare_frac: 0.45,
            glottis_thickness_scale: 2.50,
            glottis_kin: 1.20,
            glottis_kex: 1.50,
            glottis_slit_scale: 2.00,
        },
        AeroLossConfig {
            hf_visc_gain: 1.6,
            hf_visc_hz: 2200.0,
            epi_inlet_scale: 0.85,
            epi_taper: 0.35,
            epi_flare_frac: 0.25,
            glottis_thickness_scale: 1.35,
            glottis_kin: 0.45,
            glottis_kex: 0.85,
            glottis_slit_scale: 1.15,
        },
    ];

    let base_ext = AirwayExtensions {
        piriform: Some(PiriformConfig { left_len_cm: 1.15, right_len_cm: 1.35, left_area_cm2: 0.30, right_area_cm2: 0.35, tap_cm: 2.2, damping: 3.0 }),
        larynx_ext: Some(LarynxExtConfig { epilarynx_len_scale: 0.88, epilarynx_area_scale: 0.65, ventricle_vol_cm3: 0.20, ventricle_neck_area_cm2: 0.35, ventricle_neck_len_cm: 0.35, vallecula_len_cm: 0.85, vallecula_area_cm2: 0.35, vallecula_tap_cm: 3.5, vallecula_damping: 2.5 }),
        oral_anatomy: Some(OralAnatomyConfig { oral_len_scale: 0.88, palate_height_cm: 0.20, oral_area_scale: 0.90, pharynx_area_scale: 1.10, tongue_x_bias: 0.35, tongue_y_bias: 0.10, jaw_bias: 0.15, vowel_space_scale: 1.05, f0_jaw_tuning: 0.60, vestibule_vol_cm3: 0.60 }),
        wall_ext: Some(WallExtConfig { pharynx_mass_scale: 0.70, pharynx_res_scale: 2.10, oral_stiff_scale: 3.0, pharynx_skin_rad: 0.12, viscous_scale: 1.50, viscous_omega_hz: 1500.0, ..Default::default() }),
        radiation_ext: Some(RadiationExtConfig { lip_inertance_scale: 0.85, lip_resistance_scale: 1.15, head_radius_cm: 8.2, baffle_strength: 0.70, nostril_delay_cm: 2.0, nostril_gain: 0.75 }),
        nasal_ext: Some(NasalExtConfig { nasal_len_scale: 0.96, nasal_area_scale: 1.10, nasal_damping: 1.15, maxillary_vol_scale: 0.85, maxillary_neck_scale: 1.20, sphenoid_vol_cm3: 4.5, sphenoid_neck_area_cm2: 0.14, frontal_vol_cm3: 4.0, frontal_neck_area_cm2: 0.11 }),
        tongue_ext: Some(TongueExtConfig { aspect_x: 1.06, aspect_y: 0.94, back_bulge_cm: 0.18, front_bulge_cm: -0.14, blade_lift_cm: 0.12, root_bias_cm: 0.15, oral_area_beta: 1.52, pharynx_area_beta: 1.32, sublingual_vol_cm3: 0.75, sublingual_neck_area_cm2: 0.30 }),
        aero_loss: None,
        ..Default::default()
    };
    let gext = GlottisExtConfig { opening_power: 1.2, closing_power: 0.65, chink_cm2: Some(0.015), fold_asymmetry: 0.04, tract_coupling: 0.35, jet_noise_gain: 2.0, jet_noise_lp_hz: 6800.0, jet_phase_mod: 0.65 };
    let rcfg = RegisterExtConfig { return_phase_ta: 0.04, passaggio_hz: 365.0, transition_st: 4.5, reg_ta_add: 0.09, reg_oq_shift: 0.12, reg_skew_shift: -0.10, reg_chink_add: 0.012, reg_pressure_scale: -0.18, reg_epilarynx_shift: -0.12, reg_larynx_shift: 0.10 };
    let expr = ExpressionConfig { breath_attack_s: 0.040, breath_release_s: 0.055, pitch_glide_s: 0.045, legato_gap_s: 0.16 };
    let ac = ArticCalConfig { tb_x_scale: 1.15, back_to_tb_y: -0.22, f0_tune_start_hz: 340.0, f0_tune_tb_y: 0.25, ..Default::default() };

    for body_name in [BodyName::Female, BodyName::Child] {
        for al in corners {
            for fs_out in [16000.0, 48000.0, 96000.0] {
                let mut v = HumanVoice::new_with_config(
                    fs_out,
                    body_name.body(),
                    oversample_for(fs_out),
                    AirwayExtensions { aero_loss: Some(al), ..base_ext },
                );
                v.set_source(&SourcePatch { f0: Some(460.0), pressure: Some(10.0), ..Default::default() });
                v.set_resonance_bias(ResonanceBias { velum: 0.20, epilarynx: 0.45, ..Default::default() });
                v.set_glottis_ext(gext);
                v.set_register_ext(rcfg);
                v.set_expression(expr);
                v.set_artic_cal(ac);
                v.set_gate(1.0);
                let mut out = vec![0.0f32; (fs_out * 0.20) as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} al={al:?} produced NaN/Inf");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    let ext_all = AirwayExtensions { aero_loss: Some(corners[2]), ..base_ext };
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, ext_all);
        v.set_source(&SourcePatch { f0: Some(460.0), pressure: Some(10.0), ..Default::default() });
        v.set_resonance_bias(ResonanceBias { velum: 0.20, epilarynx: 0.45, ..Default::default() });
        v.set_glottis_ext(gext);
        v.set_register_ext(rcfg);
        v.set_expression(expr);
        v.set_artic_cal(ac);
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
        assert_eq!(diff, None, "aero_loss block size {block} diverged at sample {diff:?}");
    }
}

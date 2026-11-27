//! Speaker-specific articulatory space calibration, Maeda (1990) cross-axis muscle synergies,
//! and generalized Sundberg (1987) high-F0 vowel modification (copertura) tests (Round 15).
use chimera::{ArticCalConfig, ExpressionConfig, RegisterExtConfig, TongueExtConfig};
use chimera::airway::frequency::{find_peaks, transfer_function};
use chimera::anatomy::human::{ArticKey, ArticPatch, BodyName};
use chimera::phonetics::planner::vowel_table;
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{
    AirwayExtensions, LarynxExtConfig, NasalExtConfig, OralAnatomyConfig, PiriformConfig, RadiationExtConfig, WallExtConfig,
};
use chimera::voice::human_voice::{HumanVoice, ResonanceBias, SourcePatch, oversample_for};

fn steady_formants(ipa: &str, f0: f64, ac: Option<ArticCalConfig>) -> Vec<f64> {
    let mut v = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
    let patch = vowel_table()["female"][ipa].artic;
    v.set_articulation(&patch, Some(true));
    v.set_source(&SourcePatch {
        f0: Some(f0),
        pressure: Some(8.0),
        glide: Some(0.002),
        drift: Some(0.0),
        roughness: Some(0.0),
        ..Default::default()
    });
    if let Some(cfg) = ac {
        v.set_artic_cal(cfg);
    }
    v.set_gate(1.0);
    // Let articulators & pitch settle cleanly (~300 ms)
    let mut out = vec![0.0f32; 14400];
    for ch in out.chunks_mut(128) {
        v.render(ch);
    }
    assert!(out.iter().all(|x| x.is_finite()));
    let freqs: Vec<f64> = (0..450).map(|i| 150.0 + 10.0 * i as f64).collect();
    let tf = transfer_function(
        &v.airway.net.linear_elements(),
        v.airway.pharynx.first_node(),
        &freqs,
        &[v.airway.glottis_port],
    );
    find_peaks(&freqs, &tf.mag, 150.0).into_iter().map(|p| p.freq).collect()
}

#[test]
fn artic_cal_default_matches_none_bit_for_bit() {
    let run = |ac: Option<ArticCalConfig>| -> Vec<f32> {
        let mut v = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
        let patch = vowel_table()["female"]["ɔ"].artic;
        v.set_articulation(&patch, Some(true));
        v.set_source(&SourcePatch { f0: Some(360.0), pressure: Some(8.5), ..Default::default() });
        if let Some(cfg) = ac {
            v.set_artic_cal(cfg);
        }
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 4800];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        out
    };
    let a = run(None);
    let b = run(Some(ArticCalConfig::default()));
    assert_eq!(
        a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()),
        None,
        "ArticCalConfig::default() must be 100% bit-identical to None"
    );

    // Also verify camelCase and snake_case JSON deserialization produce identical configs
    let j_snake = serde_json::json!({
        "tb_x_scale": 1.2,
        "back_to_tb_y": -0.35,
        "back_to_lip_ap": 0.40,
        "f0_tune_start_hz": 310.0,
        "f0_tune_tb_y": -0.45
    });
    let j_camel = serde_json::json!({
        "tbXScale": 1.2,
        "backToTbY": -0.35,
        "backToLipAp": 0.40,
        "f0TuneStartHz": 310.0,
        "f0TuneTbY": -0.45
    });
    let c1: ArticCalConfig = serde_json::from_value(j_snake).unwrap();
    let c2: ArticCalConfig = serde_json::from_value(j_camel).unwrap();
    assert_eq!(c1, c2);
    assert!(c1.is_active());
    assert!(!ArticCalConfig::default().is_active());
}

#[test]
fn maeda_synergies_and_copertura_shift_back_and_high_f0_formants_while_preserving_bilabial_seal() {
    // 1) Back-vowel /ɔ/ formants respond strongly to back_to_tb_y, back_to_lip_ap, and tb_x_scale
    let f_base = steady_formants("ɔ", 220.0, None);
    let f_b2y = steady_formants(
        "ɔ",
        220.0,
        Some(ArticCalConfig { back_to_tb_y: -0.60, ..Default::default() }),
    );
    let f_b2lap = steady_formants(
        "ɔ",
        220.0,
        Some(ArticCalConfig { back_to_lip_ap: 0.65, ..Default::default() }),
    );
    let f_tbx = steady_formants(
        "ɔ",
        220.0,
        Some(ArticCalConfig { tb_x_scale: 1.20, ..Default::default() }),
    );
    println!(
        "/ɔ/ (220 Hz) F1-3: base={:?}, back_to_tb_y(-0.6)={:?}, back_to_lip_ap(+0.65)={:?}, tb_x_scale(1.20)={:?}",
        &f_base[..3.min(f_base.len())],
        &f_b2y[..3.min(f_b2y.len())],
        &f_b2lap[..3.min(f_b2lap.len())],
        &f_tbx[..3.min(f_tbx.len())],
    );
    assert!(f_base.len() >= 3 && f_b2y.len() >= 3 && f_b2lap.len() >= 3 && f_tbx.len() >= 3);
    let max_shift = |a: &[f64], b: &[f64]| (0..3).map(|i| (b[i] - a[i]).abs()).fold(0.0f64, f64::max);
    assert!(max_shift(&f_base, &f_b2y) >= 40.0, "back_to_tb_y must measurably shift /ɔ/ formants");
    assert!(max_shift(&f_base, &f_b2lap) >= 35.0, "back_to_lip_ap must measurably shift /ɔ/ formants");
    assert!(max_shift(&f_base, &f_tbx) >= 40.0, "tb_x_scale must measurably shift /ɔ/ formants");

    // 2) Generalized high-F0 copertura (f0_tune_tb_y): leaves low F0 (220 Hz) unchanged, shifts high F0 (497 Hz)
    let cop_cfg = ArticCalConfig {
        f0_tune_start_hz: 320.0,
        f0_tune_tb_y: 0.65,
        f0_tune_lip_prot: 0.35,
        f0_tune_larynx: -0.35,
        ..Default::default()
    };
    let f_lo_off = steady_formants("ɑ", 220.0, None);
    let f_lo_on = steady_formants("ɑ", 220.0, Some(cop_cfg));
    let f_hi_off = steady_formants("ɑ", 497.0, None);
    let f_hi_on = steady_formants("ɑ", 497.0, Some(cop_cfg));
    let d_lo = max_shift(&f_lo_off, &f_lo_on);
    let d_hi = max_shift(&f_hi_off, &f_hi_on);
    println!(
        "/ɑ/ copertura (start=320 Hz): low 220 Hz max shift={d_lo:.1} Hz, high 497 Hz max shift={d_hi:.1} Hz (F1-3 {:?} -> {:?})",
        &f_hi_off[..3.min(f_hi_off.len())],
        &f_hi_on[..3.min(f_hi_on.len())],
    );
    assert!(d_lo < 1.0, "copertura above 320 Hz must not perturb 220 Hz (got {d_lo:.2} Hz)");
    assert!(d_hi >= 60.0, "copertura at 497 Hz must shift /ɑ/ formants by >=60 Hz (got {d_hi:.1} Hz)");

    // 3) Bilabial seal gate: even with extreme positive lip_ap_bias + back_to_lip_ap + f0_tune_lip_ap,
    //    a bilabial stop posture (lip_ap <= 0.0) MUST remain completely sealed (lip_area == 0.0)!
    let mut vp = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
    let mut bilabial = ArticPatch::default();
    bilabial.set(ArticKey::LipAp, -0.15).set(ArticKey::Jaw, 0.20).set(ArticKey::TbX, 1.5);
    vp.set_articulation(&bilabial, Some(true));
    vp.set_source(&SourcePatch { f0: Some(500.0), glide: Some(0.002), ..Default::default() });
    vp.set_artic_cal(ArticCalConfig {
        lip_ap_scale: 1.85,
        lip_ap_bias: 0.85,
        back_to_lip_ap: 0.80,
        f0_tune_start_hz: 240.0,
        f0_tune_lip_ap: 0.80,
        ..Default::default()
    });
    vp.set_gate(1.0);
    let mut out = vec![0.0f32; 14400];
    for ch in out.chunks_mut(128) {
        vp.render(ch);
    }
    let lip_area = vp.airway.frame.as_ref().unwrap().lip_area;
    println!("Bilabial /p/ closure lip_area under max positive ArticCal lip_ap biases: {lip_area:.6} cm^2");
    assert!(lip_area < 1e-4, "bilabial closure must remain sealed (lip_area={lip_area})");
}

#[test]
fn artic_cal_with_all_extensions_holds_across_rates_extremes_and_block_sizes() {
    let corners = [
        ArticCalConfig {
            tb_x_scale: 0.40,
            tb_y_scale: 0.40,
            jaw_scale: 0.40,
            lip_ap_scale: 0.35,
            lip_ap_bias: -0.65,
            lip_prot_scale: 0.00,
            lip_prot_bias: -0.30,
            jaw_to_tb_x: -0.80,
            back_to_tb_y: -0.80,
            back_to_lip_prot: -0.80,
            back_to_lip_ap: -0.80,
            open_to_epilarynx: -0.55,
            f0_tune_start_hz: 240.0,
            f0_tune_tb_y: -0.80,
            f0_tune_lip_prot: -0.60,
            f0_tune_lip_ap: -0.60,
            f0_tune_larynx: -0.80,
        },
        ArticCalConfig {
            tb_x_scale: 1.80,
            tb_y_scale: 1.80,
            jaw_scale: 1.80,
            lip_ap_scale: 1.85,
            lip_ap_bias: 0.85,
            lip_prot_scale: 2.00,
            lip_prot_bias: 0.85,
            jaw_to_tb_x: 0.80,
            back_to_tb_y: 0.80,
            back_to_lip_prot: 0.80,
            back_to_lip_ap: 0.80,
            open_to_epilarynx: 0.55,
            f0_tune_start_hz: 320.0,
            f0_tune_tb_y: 0.80,
            f0_tune_lip_prot: 0.80,
            f0_tune_lip_ap: 0.80,
            f0_tune_larynx: 0.80,
        },
        ArticCalConfig {
            tb_x_scale: 1.15,
            tb_y_scale: 0.92,
            jaw_scale: 1.08,
            lip_ap_scale: 1.10,
            lip_ap_bias: 0.12,
            lip_prot_scale: 0.85,
            lip_prot_bias: 0.08,
            jaw_to_tb_x: -0.18,
            back_to_tb_y: -0.22,
            back_to_lip_prot: 0.20,
            back_to_lip_ap: -0.15,
            open_to_epilarynx: 0.12,
            f0_tune_start_hz: 340.0,
            f0_tune_tb_y: 0.25,
            f0_tune_lip_prot: 0.18,
            f0_tune_lip_ap: 0.20,
            f0_tune_larynx: -0.18,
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
        ..Default::default()
    };
    let gext = GlottisExtConfig { opening_power: 1.2, closing_power: 0.65, chink_cm2: Some(0.015), fold_asymmetry: 0.04, tract_coupling: 0.35, jet_noise_gain: 2.0, jet_noise_lp_hz: 6800.0, jet_phase_mod: 0.65 };
    let rcfg = RegisterExtConfig { return_phase_ta: 0.04, passaggio_hz: 365.0, transition_st: 4.5, reg_ta_add: 0.09, reg_oq_shift: 0.12, reg_skew_shift: -0.10, reg_chink_add: 0.012, reg_pressure_scale: -0.18, reg_epilarynx_shift: -0.12, reg_larynx_shift: 0.10 };
    let expr = ExpressionConfig { breath_attack_s: 0.040, breath_release_s: 0.055, pitch_glide_s: 0.045, legato_gap_s: 0.16 };

    for body_name in [BodyName::Female, BodyName::Child] {
        for ac in corners {
            for fs_out in [16000.0, 48000.0, 96000.0] {
                let mut v = HumanVoice::new_with_config(fs_out, body_name.body(), oversample_for(fs_out), ext_all);
                v.set_articulation(&vowel_table()[body_name.as_str()]["ɔ"].artic, Some(true));
                v.set_source(&SourcePatch { f0: Some(497.0), pressure: Some(10.0), ..Default::default() });
                v.set_resonance_bias(ResonanceBias { velum: 0.20, ..Default::default() });
                v.set_glottis_ext(gext);
                v.set_register_ext(rcfg);
                v.set_expression(expr);
                v.set_artic_cal(ac);
                v.set_gate(1.0);
                let mut out = vec![0.0f32; (fs_out * 0.20) as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} ac={ac:?} produced NaN/Inf");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, ext_all);
        v.set_articulation(&vowel_table()["female"]["ɔ"].artic, Some(true));
        v.set_source(&SourcePatch { f0: Some(497.0), pressure: Some(10.0), ..Default::default() });
        v.set_resonance_bias(ResonanceBias { velum: 0.20, ..Default::default() });
        v.set_glottis_ext(gext);
        v.set_register_ext(rcfg);
        v.set_expression(expr);
        v.set_artic_cal(corners[2]);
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
        assert_eq!(diff, None, "artic_cal block size {block} diverged at sample {diff:?}");
    }
}

//! Story (2005) / Schroeder-Mermelstein (1967) 3D vocal-tract cross-sectional area-function
//! spatial perturbation basis tests (c1..c8, s1..s2, lip_area_scale — Round 18).
use chimera::{AeroLossConfig, ArticCalConfig, ExpressionConfig, RegisterExtConfig, TongueExtConfig, TractProfileConfig};
use chimera::airway::frequency::{find_peaks, transfer_function};
use chimera::anatomy::human::{BodyName, HumanArtic, NEUTRAL};
use chimera::phonetics::inventory::phoneme;
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{
    AirwayExtensions, HumanAirway, LarynxExtConfig, NasalExtConfig, OralAnatomyConfig, PiriformConfig, RadiationExtConfig, WallExtConfig,
};
use chimera::voice::human_voice::{HumanVoice, ResonanceBias, SourcePatch, oversample_for};

fn formants_for(body: BodyName, tp: Option<TractProfileConfig>, artic: &HumanArtic) -> Vec<f64> {
    let mut air = HumanAirway::new_with_config(
        96000.0,
        body.body(),
        AirwayExtensions { tract_profile: tp, ..Default::default() },
    );
    air.apply(artic, 0.0);
    air.net.snap_to_targets();
    let freqs: Vec<f64> = (0..550).map(|i| 150.0 + 10.0 * i as f64).collect();
    let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), &freqs, &[air.glottis_port]);
    find_peaks(&freqs, &tf.mag, 150.0).into_iter().map(|p| p.freq).collect()
}

#[test]
fn tract_profile_default_matches_none_bit_for_bit_and_parses_both_cases() {
    let run = |tp: Option<TractProfileConfig>| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(
            48000.0,
            BodyName::Female.body(),
            2,
            AirwayExtensions { tract_profile: tp, ..Default::default() },
        );
        v.set_source(&SourcePatch { f0: Some(310.0), pressure: Some(8.5), ..Default::default() });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 4800];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        out
    };
    let a = run(None);
    let b = run(Some(TractProfileConfig::default()));
    assert_eq!(
        a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()),
        None,
        "TractProfileConfig::default() must be 100% bit-identical to None"
    );

    let j_snake = serde_json::json!({
        "c1": 0.15, "c2": -0.20, "c3": 0.10, "c4": -0.15,
        "c5": 0.08, "c6": -0.25, "c7": 0.12, "c8": 0.22,
        "s1": -0.18, "s2": 0.14, "lip_area_scale": 1.35
    });
    let j_camel = serde_json::json!({
        "c1": 0.15, "c2": -0.20, "c3": 0.10, "c4": -0.15,
        "c5": 0.08, "c6": -0.25, "c7": 0.12, "c8": 0.22,
        "s1": -0.18, "s2": 0.14, "lipAreaScale": 1.35
    });
    let t1: TractProfileConfig = serde_json::from_value(j_snake).unwrap();
    let t2: TractProfileConfig = serde_json::from_value(j_camel).unwrap();
    assert_eq!(t1, t2);
    assert!(t1.is_active());
    assert!(!TractProfileConfig::default().is_active());
}

#[test]
fn schroeder_mermelstein_modes_shift_f1_to_f4_while_strictly_preserving_consonant_closures() {
    // 1) Schroeder (1967) closed-open tube perturbation law: sensitivity of Fn goes as cos((2n-1)*pi*u)
    //    (c1 -> F1, c3 -> F2, c5 -> F3, c7 -> F4; epilarynx offset also couples even modes c2/c4/c6/c8).
    let f_c1_neg = formants_for(BodyName::Female, Some(TractProfileConfig { c1: -0.25, ..Default::default() }), &NEUTRAL);
    let f_c1_pos = formants_for(BodyName::Female, Some(TractProfileConfig { c1: 0.25, ..Default::default() }), &NEUTRAL);
    let f_c3_neg = formants_for(BodyName::Female, Some(TractProfileConfig { c3: -0.25, ..Default::default() }), &NEUTRAL);
    let f_c3_pos = formants_for(BodyName::Female, Some(TractProfileConfig { c3: 0.25, ..Default::default() }), &NEUTRAL);
    let f_c5_neg = formants_for(BodyName::Female, Some(TractProfileConfig { c5: -0.25, ..Default::default() }), &NEUTRAL);
    let f_c5_pos = formants_for(BodyName::Female, Some(TractProfileConfig { c5: 0.25, ..Default::default() }), &NEUTRAL);
    let f_c4_neg = formants_for(BodyName::Female, Some(TractProfileConfig { c4: -0.25, ..Default::default() }), &NEUTRAL);
    let f_c4_pos = formants_for(BodyName::Female, Some(TractProfileConfig { c4: 0.25, ..Default::default() }), &NEUTRAL);
    let f_c6_neg = formants_for(BodyName::Female, Some(TractProfileConfig { c6: -0.25, ..Default::default() }), &NEUTRAL);
    let f_c6_pos = formants_for(BodyName::Female, Some(TractProfileConfig { c6: 0.25, ..Default::default() }), &NEUTRAL);
    // On Male NEUTRAL, F4 (~3450 Hz) is a main-tract standing wave (unpinned from the epilarynx resonance)
    let f_c7_neg = formants_for(BodyName::Male, Some(TractProfileConfig { c7: -0.25, ..Default::default() }), &NEUTRAL);
    let f_c7_pos = formants_for(BodyName::Male, Some(TractProfileConfig { c7: 0.25, ..Default::default() }), &NEUTRAL);
    let f_c8_neg = formants_for(BodyName::Male, Some(TractProfileConfig { c8: -0.25, ..Default::default() }), &NEUTRAL);
    let f_c8_pos = formants_for(BodyName::Male, Some(TractProfileConfig { c8: 0.25, ..Default::default() }), &NEUTRAL);

    assert!(f_c1_neg.len() >= 4 && f_c1_pos.len() >= 4);
    assert!(f_c3_neg.len() >= 4 && f_c3_pos.len() >= 4);
    assert!(f_c5_neg.len() >= 4 && f_c5_pos.len() >= 4);
    assert!(f_c4_neg.len() >= 4 && f_c4_pos.len() >= 4);
    assert!(f_c6_neg.len() >= 4 && f_c6_pos.len() >= 4);
    assert!(f_c7_neg.len() >= 4 && f_c7_pos.len() >= 4);
    assert!(f_c8_neg.len() >= 4 && f_c8_pos.len() >= 4);

    let d_f1 = (f_c1_pos[0] - f_c1_neg[0]).abs();
    let d_f2_c3 = (f_c3_pos[1] - f_c3_neg[1]).abs();
    let d_f2_c4 = (f_c4_pos[1] - f_c4_neg[1]).abs();
    let d_f3_c5 = (f_c5_pos[2] - f_c5_neg[2]).abs();
    let d_f3_c6 = (f_c6_pos[2] - f_c6_neg[2]).abs();
    let d_f4_c7 = (f_c7_pos[3] - f_c7_neg[3]).abs();
    let d_f4_c8 = (f_c8_pos[3] - f_c8_neg[3]).abs();
    println!(
        "Schroeder-Mermelstein (±0.25): c1->F1 {:.0}..{:.0} (Δ={d_f1:.0} Hz), c3/c4->F2 Δ={d_f2_c3:.0}/{d_f2_c4:.0} Hz, c5/c6->F3 Δ={d_f3_c5:.0}/{d_f3_c6:.0} Hz, Male c7/c8->F4 {:.0}..{:.0} (Δ={d_f4_c7:.0}/{d_f4_c8:.0} Hz)",
        f_c1_neg[0], f_c1_pos[0], f_c7_neg[3], f_c7_pos[3]
    );
    assert!(d_f1 > 60.0, "c1 ±0.25 must shift F1 by >60 Hz (got {d_f1:.1} Hz)");
    assert!(d_f2_c3.max(d_f2_c4) > 100.0, "c3/c4 ±0.25 must shift F2 by >100 Hz");
    assert!(d_f3_c5.max(d_f3_c6) > 80.0, "c5/c6 ±0.25 must shift F3 by >80 Hz");
    assert!(d_f4_c7.max(d_f4_c8) > 85.0, "c7/c8 ±0.25 must shift F4 by >85 Hz (got {d_f4_c7:.1}/{d_f4_c8:.1} Hz)");

    // 2) Strict consonant closure preservation: /p/ (bilabial) and /t/ (alveolar) MUST remain 0.0
    let extreme_pos = TractProfileConfig {
        c1: 0.40, c2: 0.40, c3: 0.40, c4: 0.40, c5: 0.40, c6: 0.40, c7: 0.40, c8: 0.40,
        s1: 0.40, s2: 0.40, lip_area_scale: 1.80,
    };
    let mut air = HumanAirway::new_with_config(
        96000.0,
        BodyName::Female.body(),
        AirwayExtensions { tract_profile: Some(extreme_pos), ..Default::default() },
    );

    let mut art_p = NEUTRAL;
    art_p.lip_ap = -0.15;
    let f_p = air.apply(&art_p, 0.0);
    assert_eq!(f_p.lip_area, 0.0, "bilabial /p/ lip_area must stay strictly 0.0 under max TractProfile");

    let t_def = phoneme("t", BodyName::Female.into()).unwrap();
    let art_t = t_def.targets.apply_to(&NEUTRAL);
    air.apply(&art_t, 0.0);
    let min_or_t = air.or_min.iter().copied().fold(f64::INFINITY, f64::min);
    println!("Consonant closures under max +0.40 TractProfile + 1.8x lip_area_scale: /p/ lip_area=0.0, /t/ min_or={min_or_t:.6}");
    assert_eq!(min_or_t, 0.0, "alveolar /t/ closure must stay strictly 0.0 under max TractProfile");
}

#[test]
fn tract_profile_with_all_12_extensions_holds_across_rates_extremes_and_block_sizes() {
    let corners = [
        TractProfileConfig {
            c1: -0.40, c2: -0.40, c3: -0.40, c4: -0.40, c5: -0.40, c6: -0.40, c7: -0.40, c8: -0.40,
            s1: -0.40, s2: -0.40, lip_area_scale: 0.50,
        },
        TractProfileConfig {
            c1: 0.40, c2: 0.40, c3: 0.40, c4: 0.40, c5: 0.40, c6: 0.40, c7: 0.40, c8: 0.40,
            s1: 0.40, s2: 0.40, lip_area_scale: 1.80,
        },
        TractProfileConfig {
            c1: 0.12, c2: -0.18, c3: 0.09, c4: 0.15, c5: -0.12, c6: -0.22, c7: 0.10, c8: 0.24,
            s1: -0.14, s2: 0.11, lip_area_scale: 1.18,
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
        aero_loss: Some(AeroLossConfig { hf_visc_gain: 1.6, hf_visc_hz: 2200.0, epi_inlet_scale: 0.85, epi_taper: 0.35, epi_flare_frac: 0.25, glottis_thickness_scale: 1.35, glottis_kin: 0.45, glottis_kex: 0.85, glottis_slit_scale: 1.15 }),
        tract_profile: None,
    };
    let gext = GlottisExtConfig { opening_power: 1.2, closing_power: 0.65, chink_cm2: Some(0.015), fold_asymmetry: 0.04, tract_coupling: 0.35, jet_noise_gain: 2.0, jet_noise_lp_hz: 6800.0, jet_phase_mod: 0.65 };
    let rcfg = RegisterExtConfig { return_phase_ta: 0.04, passaggio_hz: 365.0, transition_st: 4.5, reg_ta_add: 0.09, reg_oq_shift: 0.12, reg_skew_shift: -0.10, reg_chink_add: 0.012, reg_pressure_scale: -0.18, reg_epilarynx_shift: -0.12, reg_larynx_shift: 0.10 };
    let expr = ExpressionConfig { breath_attack_s: 0.040, breath_release_s: 0.055, pitch_glide_s: 0.045, legato_gap_s: 0.16 };
    let ac = ArticCalConfig { tb_x_scale: 1.15, back_to_tb_y: -0.22, f0_tune_start_hz: 340.0, f0_tune_tb_y: 0.25, ..Default::default() };

    for body_name in [BodyName::Female, BodyName::Child] {
        for tp in corners {
            for fs_out in [16000.0, 48000.0, 96000.0] {
                let mut v = HumanVoice::new_with_config(
                    fs_out,
                    body_name.body(),
                    oversample_for(fs_out),
                    AirwayExtensions { tract_profile: Some(tp), ..base_ext },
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
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} tp={tp:?} produced NaN/Inf");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    let ext_all = AirwayExtensions { tract_profile: Some(corners[2]), ..base_ext };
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
        assert_eq!(diff, None, "tract_profile block size {block} diverged at sample {diff:?}");
    }
}

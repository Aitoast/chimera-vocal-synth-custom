//! Deformable muscular-hydrostat elliptical tongue, 3D cross-sectional area-law exponent (beta),
//! and sublingual cavity side-branch tests (Maeda 1990; Stevens 1998; Espy-Wilson et al. 2000;
//! Birkholz 2013 — Round 12).
use chimera::{RegisterExtConfig, TongueExtConfig};
use chimera::airway::frequency::{find_peaks, transfer_function};
use chimera::anatomy::human::{BodyName, HumanArtic, NEUTRAL};
use chimera::phonetics::planner::vowel_table;
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{
    AirwayExtensions, HumanAirway, LarynxExtConfig, NasalExtConfig, OralAnatomyConfig, PiriformConfig, RadiationExtConfig, WallExtConfig,
};
use chimera::voice::human_voice::{HumanVoice, ResonanceBias, SourcePatch, oversample_for};

fn vowel_artic(body: &str, ipa: &str) -> HumanArtic {
    vowel_table()[body][ipa].artic.apply_to(&NEUTRAL)
}

fn formants_and_tf(body: BodyName, artic: &HumanArtic, tx: Option<TongueExtConfig>, freqs: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut air = HumanAirway::new_with_config(
        96000.0,
        body.body(),
        AirwayExtensions { tongue_ext: tx, ..Default::default() },
    );
    air.apply(artic, 0.0);
    air.net.snap_to_targets();
    let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), freqs, &[air.glottis_port]);
    let peaks = find_peaks(freqs, &tf.mag, 150.0).into_iter().map(|p| p.freq).collect();
    (peaks, tf.mag)
}

#[test]
fn deformable_tongue_bulges_independently_shift_vowel_formants() {
    let freqs: Vec<f64> = (0..450).map(|i| 150.0 + 10.0 * i as f64).collect(); // 150..4640 Hz

    // 1) Back/velar dorsum bulge (-0.4 -> +0.4 cm) on /ɑ/ and /ʌ/
    let art_a = vowel_artic("female", "ɑ");
    let art_schwa = vowel_artic("female", "ʌ");
    let art_i = vowel_artic("female", "i");

    let (fa_lo, _) = formants_and_tf(
        BodyName::Female,
        &art_a,
        Some(TongueExtConfig { back_bulge_cm: -0.40, ..Default::default() }),
        &freqs,
    );
    let (fa_hi, _) = formants_and_tf(
        BodyName::Female,
        &art_a,
        Some(TongueExtConfig { back_bulge_cm: 0.40, ..Default::default() }),
        &freqs,
    );
    let (fv_lo, _) = formants_and_tf(
        BodyName::Female,
        &art_schwa,
        Some(TongueExtConfig { back_bulge_cm: -0.40, ..Default::default() }),
        &freqs,
    );
    let (fv_hi, _) = formants_and_tf(
        BodyName::Female,
        &art_schwa,
        Some(TongueExtConfig { back_bulge_cm: 0.40, ..Default::default() }),
        &freqs,
    );
    let (fi_lo, _) = formants_and_tf(
        BodyName::Female,
        &art_i,
        Some(TongueExtConfig { front_bulge_cm: -0.40, ..Default::default() }),
        &freqs,
    );
    let (fi_hi, _) = formants_and_tf(
        BodyName::Female,
        &art_i,
        Some(TongueExtConfig { front_bulge_cm: 0.40, ..Default::default() }),
        &freqs,
    );
    let (fv_flo, _) = formants_and_tf(
        BodyName::Female,
        &art_schwa,
        Some(TongueExtConfig { front_bulge_cm: -0.40, ..Default::default() }),
        &freqs,
    );
    let (fv_fhi, _) = formants_and_tf(
        BodyName::Female,
        &art_schwa,
        Some(TongueExtConfig { front_bulge_cm: 0.40, ..Default::default() }),
        &freqs,
    );

    println!(
        "/ɑ/ back_bulge -0.4->+0.4: F1-3 {:?} -> {:?}",
        &fa_lo[..3.min(fa_lo.len())],
        &fa_hi[..3.min(fa_hi.len())]
    );
    println!(
        "/ʌ/ back_bulge -0.4->+0.4: F1-3 {:?} -> {:?}",
        &fv_lo[..3.min(fv_lo.len())],
        &fv_hi[..3.min(fv_hi.len())]
    );
    println!(
        "/i/ front_bulge -0.4->+0.4: F1-3 {:?} -> {:?}",
        &fi_lo[..3.min(fi_lo.len())],
        &fi_hi[..3.min(fi_hi.len())]
    );
    println!(
        "/ʌ/ front_bulge -0.4->+0.4: F1-3 {:?} -> {:?}",
        &fv_flo[..3.min(fv_flo.len())],
        &fv_fhi[..3.min(fv_fhi.len())]
    );

    assert!(fa_lo.len() >= 3 && fa_hi.len() >= 3);
    assert!(fv_lo.len() >= 3 && fv_hi.len() >= 3);
    assert!(fi_lo.len() >= 3 && fi_hi.len() >= 3);
    assert!(fv_flo.len() >= 3 && fv_fhi.len() >= 3);

    let max_shift = |a: &[f64], b: &[f64]| -> f64 {
        (0..3).map(|i| (b[i] - a[i]).abs()).fold(0.0f64, f64::max)
    };
    let shift_a_back = max_shift(&fa_lo, &fa_hi);
    let shift_v_back = max_shift(&fv_lo, &fv_hi);
    let shift_i_front = max_shift(&fi_lo, &fi_hi);
    let shift_v_front = max_shift(&fv_flo, &fv_fhi);
    println!(
        "Max F1-3 shifts: /ɑ/ back={shift_a_back:.0} Hz, /ʌ/ back={shift_v_back:.0} Hz, /i/ front={shift_i_front:.0} Hz, /ʌ/ front={shift_v_front:.0} Hz"
    );
    assert!(shift_a_back >= 80.0, "/ɑ/ back_bulge should shift F1-3 by >=80 Hz (got {shift_a_back:.0} Hz)");
    assert!(shift_v_back >= 80.0, "/ʌ/ back_bulge should shift F1-3 by >=80 Hz (got {shift_v_back:.0} Hz)");
    assert!(shift_i_front >= 80.0, "/i/ front_bulge should shift F1-3 by >=80 Hz (got {shift_i_front:.0} Hz)");
    assert!(shift_v_front >= 80.0, "/ʌ/ front_bulge should shift F1-3 by >=80 Hz (got {shift_v_front:.0} Hz)");
}

#[test]
fn area_beta_and_sublingual_cavity_modulate_upper_formants_and_midhigh_tf() {
    let freqs: Vec<f64> = (0..450).map(|i| 150.0 + 10.0 * i as f64).collect();
    let art_schwa = vowel_artic("female", "ʌ");

    // 1) 3D cross-section exponent beta (1.10 -> 1.75)
    let (fb_lo, tf_blo) = formants_and_tf(
        BodyName::Female,
        &art_schwa,
        Some(TongueExtConfig { oral_area_beta: 1.10, ..Default::default() }),
        &freqs,
    );
    let (fb_hi, tf_bhi) = formants_and_tf(
        BodyName::Female,
        &art_schwa,
        Some(TongueExtConfig { oral_area_beta: 1.75, ..Default::default() }),
        &freqs,
    );
    let max_beta_db = freqs
        .iter()
        .enumerate()
        .filter(|(_, f)| (2000.0..=4500.0).contains(*f))
        .map(|(i, _)| (tf_bhi[i] - tf_blo[i]).abs())
        .fold(0.0f64, f64::max);

    // 2) Sublingual cavity volume (0.0 -> 1.5 cm³)
    let (fs_off, tf_soff) = formants_and_tf(
        BodyName::Female,
        &art_schwa,
        Some(TongueExtConfig { sublingual_vol_cm3: 0.0, ..Default::default() }),
        &freqs,
    );
    let (fs_on, tf_son) = formants_and_tf(
        BodyName::Female,
        &art_schwa,
        Some(TongueExtConfig { sublingual_vol_cm3: 1.5, sublingual_neck_area_cm2: 0.35, ..Default::default() }),
        &freqs,
    );
    let max_subl_db = freqs
        .iter()
        .enumerate()
        .filter(|(_, f)| (2000.0..=4500.0).contains(*f))
        .map(|(i, _)| (tf_son[i] - tf_soff[i]).abs())
        .fold(0.0f64, f64::max);

    println!(
        "oral_area_beta 1.10->1.75: F1-3 {:?} -> {:?}, 2-4.5 kHz max |delta|={max_beta_db:.2} dB",
        &fb_lo[..3.min(fb_lo.len())],
        &fb_hi[..3.min(fb_hi.len())]
    );
    println!(
        "sublingual 0.0->1.5 cm3: F1-3 {:?} -> {:?}, 2-4.5 kHz max |delta|={max_subl_db:.2} dB",
        &fs_off[..3.min(fs_off.len())],
        &fs_on[..3.min(fs_on.len())]
    );
    assert!(max_beta_db > 2.0, "oral_area_beta 1.10->1.75 should produce >2 dB TF change in 2-4.5 kHz (got {max_beta_db:.2} dB)");
    assert!(max_subl_db > 3.0, "sublingual cavity 1.5 cm3 should produce >3 dB pole-zero change in 2-4.5 kHz (got {max_subl_db:.2} dB)");
}

#[test]
fn tongue_ext_default_matches_none_bit_for_bit() {
    let run = |tx: Option<TongueExtConfig>| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(
            48000.0,
            BodyName::Female.body(),
            2,
            AirwayExtensions { tongue_ext: tx, ..Default::default() },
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
    let b = run(Some(TongueExtConfig::default()));
    assert_eq!(
        a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()),
        None,
        "default TongueExtConfig must be 100% bit-identical to None"
    );
}

#[test]
fn tongue_ext_with_all_9_extensions_holds_across_rates_extremes_and_block_sizes() {
    let corners = [
        // Extreme compressed/retracted + tiny high-neck sublingual cavity (CFL/Helmholtz stress)
        TongueExtConfig {
            aspect_x: 0.75,
            aspect_y: 0.75,
            back_bulge_cm: -0.55,
            front_bulge_cm: -0.55,
            blade_lift_cm: -0.45,
            root_bias_cm: -0.60,
            oral_area_beta: 1.05,
            pharynx_area_beta: 1.05,
            sublingual_vol_cm3: 0.02,
            sublingual_neck_area_cm2: 0.80,
        },
        // Extreme expanded/protruded + large sublingual cavity (palate contact stress)
        TongueExtConfig {
            aspect_x: 1.30,
            aspect_y: 1.30,
            back_bulge_cm: 0.55,
            front_bulge_cm: 0.55,
            blade_lift_cm: 0.55,
            root_bias_cm: 0.60,
            oral_area_beta: 1.85,
            pharynx_area_beta: 1.85,
            sublingual_vol_cm3: 2.50,
            sublingual_neck_area_cm2: 0.08,
        },
        // Realistic adult female deformable tongue + sublingual pocket
        TongueExtConfig {
            aspect_x: 1.06,
            aspect_y: 0.94,
            back_bulge_cm: 0.18,
            front_bulge_cm: -0.14,
            blade_lift_cm: 0.12,
            root_bias_cm: 0.15,
            oral_area_beta: 1.52,
            pharynx_area_beta: 1.32,
            sublingual_vol_cm3: 0.75,
            sublingual_neck_area_cm2: 0.30,
        },
    ];

    let base_ext = AirwayExtensions {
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
        tongue_ext: None,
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
    let rcfg = RegisterExtConfig {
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
    };

    // 1) CFL check across all 3 bodies & all standard sample rates (8..96 kHz)
    let mut max_cfl = 0.0f64;
    for body_name in [BodyName::Male, BodyName::Female, BodyName::Child] {
        let body = body_name.body();
        for fs_out in [8000.0, 16000.0, 22050.0, 32000.0, 44100.0, 48000.0, 96000.0] {
            let os = oversample_for(fs_out);
            for tx in corners {
                let mut air = HumanAirway::new_with_config(
                    fs_out * os as f64,
                    body,
                    AirwayExtensions { tongue_ext: Some(tx), ..base_ext },
                );
                air.apply(&NEUTRAL, 0.0);
                let cfl = air.net.check_cfl();
                if cfl > max_cfl {
                    max_cfl = cfl;
                }
                assert!(cfl <= 0.971, "{body_name:?} fs_out={fs_out} os={os} tx={tx:?}: CFL {cfl:.4}");
            }
        }
    }
    println!("Max CFL across all 3 bodies x 7 sample rates x 3 extreme corners (all 9 extensions): {max_cfl:.4}");

    // 2) Time-domain multi-rate stability & zero denormals at 16 / 48 / 96 kHz
    for body_name in [BodyName::Female, BodyName::Child] {
        for tx in corners {
            for fs_out in [16000.0, 48000.0, 96000.0] {
                let mut v = HumanVoice::new_with_config(
                    fs_out,
                    body_name.body(),
                    oversample_for(fs_out),
                    AirwayExtensions { tongue_ext: Some(tx), ..base_ext },
                );
                v.set_source(&SourcePatch { f0: Some(460.0), pressure: Some(10.5), ..Default::default() });
                v.set_resonance_bias(ResonanceBias { velum: 0.25, ..Default::default() });
                v.set_glottis_ext(gext);
                v.set_register_ext(rcfg);
                v.set_gate(1.0);
                let mut out = vec![0.0f32; (fs_out * 0.20) as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} tx={tx:?} produced NaN/Inf");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    // 3) Block-size independence with ALL 9 extensions active simultaneously
    let ext_all = AirwayExtensions { tongue_ext: Some(corners[2]), ..base_ext };
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, ext_all);
        v.set_source(&SourcePatch { f0: Some(460.0), pressure: Some(10.5), ..Default::default() });
        v.set_resonance_bias(ResonanceBias { velum: 0.25, ..Default::default() });
        v.set_glottis_ext(gext);
        v.set_register_ext(rcfg);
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
        assert_eq!(diff, None, "tongue_ext block size {block} diverged at sample {diff:?}");
    }
}

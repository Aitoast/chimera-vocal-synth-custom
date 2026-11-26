//! Speaker oral/palatal arch anatomy, tongue/jaw resting articulation habits, Sundberg (1975)
//! high-F0 jaw-tongue formant tuning, and oral vestibule side-cavity tests (Round 06).
use chimera::airway::frequency::{find_peaks, transfer_function};
use chimera::anatomy::human::{BodyName, NEUTRAL};
use chimera::math::log10;
use chimera::phonetics::planner::vowel_table;
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{HumanAirway, LarynxExtConfig, OralAnatomyConfig, PiriformConfig};
use chimera::voice::human_voice::{HumanVoice, SourcePatch, oversample_for};

fn formants_of(air: &mut HumanAirway, vowel: &str, body_key: &str, tx_bias: f64) -> Vec<f64> {
    let mut a = vowel_table()[body_key][vowel].artic.apply_to(&NEUTRAL);
    a.tb_x += tx_bias;
    a.tt_x += tx_bias;
    air.apply(&a, 0.0);
    let freqs: Vec<f64> = (0..550).map(|i| 100.0 + 10.0 * i as f64).collect();
    let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), &freqs, &[air.glottis_port]);
    find_peaks(&freqs, &tf.mag, 150.0).into_iter().map(|p| p.freq).collect()
}

#[test]
fn oral_len_scale_and_tongue_fronting_shift_open_vowel_f2_and_f3() {
    let body = BodyName::Female.body();
    let mut air_long = HumanAirway::new_with_anatomy(
        96000.0,
        body,
        None,
        None,
        Some(OralAnatomyConfig { oral_len_scale: 1.15, ..Default::default() }),
    );
    let mut air_short = HumanAirway::new_with_anatomy(
        96000.0,
        body,
        None,
        None,
        Some(OralAnatomyConfig { oral_len_scale: 0.80, ..Default::default() }),
    );

    let f_long = formants_of(&mut air_long, "ɑ", "female", -0.5);
    let f_short = formants_of(&mut air_short, "ɑ", "female", 0.5);
    println!("/ɑ/ long+backed (1.15, tx=-0.5): F1-F3 = {:?}", &f_long[..3.min(f_long.len())]);
    println!("/ɑ/ short+fronted (0.80, tx=+0.5): F1-F3 = {:?}", &f_short[..3.min(f_short.len())]);

    assert!(f_long.len() >= 3 && f_short.len() >= 3, "expected at least 3 formants");
    assert!(
        f_short[1] > f_long[1] + 250.0,
        "shorter oral cavity + tongue fronting should substantially raise /ɑ/ F2 ({:.0} -> {:.0} Hz)",
        f_long[1],
        f_short[1]
    );
    assert!(
        f_short[2] > f_long[2] + 250.0,
        "shorter oral cavity + tongue fronting should substantially raise /ɑ/ F3 ({:.0} -> {:.0} Hz)",
        f_long[2],
        f_short[2]
    );
}

#[test]
fn f0_jaw_tuning_and_vestibule_affect_high_pitch_formants_and_hf_tf() {
    let body = BodyName::Female.body();
    // 1) Verify Sundberg (1975) F0-jaw tuning raises F1/F2 at 497 Hz on /ɑ/
    let measure_voice_formants = |f0_jaw: f64| -> Vec<f64> {
        let oa = OralAnatomyConfig { f0_jaw_tuning: f0_jaw, ..Default::default() };
        let mut v = HumanVoice::new_with_anatomy(48000.0, body, 2, None, None, Some(oa));
        v.set_articulation(&vowel_table()["female"]["ɑ"].artic, None);
        v.set_source(&SourcePatch { f0: Some(497.0), pressure: Some(11.0), glide: Some(0.01), ..Default::default() });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 9600]; // 200 ms so f0 and articulators settle
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        let freqs: Vec<f64> = (0..500).map(|i| 100.0 + 10.0 * i as f64).collect();
        let tf = transfer_function(&v.airway.net.linear_elements(), v.airway.pharynx.first_node(), &freqs, &[v.airway.glottis_port]);
        find_peaks(&freqs, &tf.mag, 150.0).into_iter().map(|p| p.freq).collect()
    };
    let f_no_tune = measure_voice_formants(0.0);
    let f_tuned = measure_voice_formants(1.0);
    println!("497 Hz /ɑ/ F1-F3: f0_jaw=0.0 -> {:?}, f0_jaw=1.0 -> {:?}", &f_no_tune[..3.min(f_no_tune.len())], &f_tuned[..3.min(f_tuned.len())]);
    assert!(f_no_tune.len() >= 2 && f_tuned.len() >= 2);
    assert!(
        f_tuned[0] > f_no_tune[0] + 40.0 || f_tuned[1] > f_no_tune[1] + 80.0,
        "f0_jaw_tuning at 497 Hz should raise F1/F2 ({:?} -> {:?})",
        &f_no_tune[..2],
        &f_tuned[..2]
    );

    // 2) Verify oral vestibule Helmholtz side-cavity shapes 2.5-6.5 kHz transfer function
    let freqs: Vec<f64> = (0..600).map(|i| 1000.0 + 10.0 * i as f64).collect();
    let tf_db = |vol: f64| -> Vec<f64> {
        let mut air = HumanAirway::new_with_anatomy(
            96000.0,
            body,
            None,
            None,
            Some(OralAnatomyConfig { vestibule_vol_cm3: vol, ..Default::default() }),
        );
        air.apply(&NEUTRAL, 0.0);
        let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), &freqs, &[air.glottis_port]);
        tf.mag.iter().map(|&m| 20.0 * log10(m.max(1e-12))).collect()
    };
    let db0 = tf_db(0.0);
    let db1 = tf_db(1.2);
    let max_diff = freqs
        .iter()
        .zip(db0.iter().zip(&db1))
        .filter(|&(f, _)| *f >= 2500.0 && *f <= 6500.0)
        .map(|(_, (a, b))| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!("Oral vestibule (1.2 cm3) max 2.5-6.5 kHz TF delta: {max_diff:.2} dB");
    assert!(max_diff > 2.0, "oral vestibule should measurably shape 2.5-6.5 kHz TF (got {max_diff:.2} dB)");
}

#[test]
fn oral_anatomy_with_all_extensions_holds_cfl_stability_and_block_independence() {
    let corners = [
        // Shortest oral cavity + lowered palate + tiny vestibule (worst-case CFL + Helmholtz)
        OralAnatomyConfig {
            oral_len_scale: 0.72,
            palate_height_cm: -0.55,
            oral_area_scale: 0.60,
            pharynx_area_scale: 0.60,
            tongue_x_bias: -0.85,
            tongue_y_bias: 0.65,
            jaw_bias: -0.45,
            vowel_space_scale: 1.35,
            f0_jaw_tuning: 1.0,
            vestibule_vol_cm3: 0.02,
        },
        // Longest oral cavity + high palate + large vestibule
        OralAnatomyConfig {
            oral_len_scale: 1.25,
            palate_height_cm: 0.55,
            oral_area_scale: 1.50,
            pharynx_area_scale: 1.50,
            tongue_x_bias: 0.85,
            tongue_y_bias: -0.65,
            jaw_bias: 0.85,
            vowel_space_scale: 0.65,
            f0_jaw_tuning: 1.0,
            vestibule_vol_cm3: 2.50,
        },
        // Physiological bright female singing setup
        OralAnatomyConfig {
            oral_len_scale: 0.88,
            palate_height_cm: 0.25,
            oral_area_scale: 0.90,
            pharynx_area_scale: 1.10,
            tongue_x_bias: 0.35,
            tongue_y_bias: 0.15,
            jaw_bias: 0.20,
            vowel_space_scale: 1.05,
            f0_jaw_tuning: 0.60,
            vestibule_vol_cm3: 0.85,
        },
    ];
    let pf = Some(PiriformConfig {
        left_len_cm: 1.15,
        right_len_cm: 1.35,
        left_area_cm2: 0.30,
        right_area_cm2: 0.35,
        tap_cm: 2.2,
        damping: 3.0,
    });
    let lex = Some(LarynxExtConfig {
        epilarynx_len_scale: 0.88,
        epilarynx_area_scale: 0.65,
        ventricle_vol_cm3: 0.20,
        ventricle_neck_area_cm2: 0.35,
        ventricle_neck_len_cm: 0.35,
        vallecula_len_cm: 0.85,
        vallecula_area_cm2: 0.35,
        vallecula_tap_cm: 3.5,
        vallecula_damping: 2.5,
    });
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

    for body_name in [BodyName::Male, BodyName::Female, BodyName::Child] {
        let body = body_name.body();
        for fs_out in [8000.0, 16000.0, 22050.0, 32000.0, 44100.0, 48000.0, 96000.0] {
            let os = oversample_for(fs_out);
            for oa in corners {
                let mut air = HumanAirway::new_with_anatomy(fs_out * os as f64, body, pf, lex, Some(oa));
                air.apply(&NEUTRAL, 0.0);
                let cfl = air.net.check_cfl();
                assert!(cfl <= 0.971, "{body_name:?} fs_out={fs_out} os={os} oa={oa:?}: CFL {cfl:.3}");
            }
        }
    }

    // Time-domain multi-rate stability with ALL 4 extensions active simultaneously
    for body_name in [BodyName::Female, BodyName::Child] {
        for oa in corners {
            for fs_out in [16000.0, 48000.0] {
                let mut v = HumanVoice::new_with_anatomy(fs_out, body_name.body(), oversample_for(fs_out), pf, lex, Some(oa));
                v.set_source(&SourcePatch { f0: Some(460.0), pressure: Some(11.0), ..Default::default() });
                v.set_glottis_ext(gext);
                v.set_gate(1.0);
                let mut out = vec![0.0f32; (fs_out * 0.25) as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} oa={oa:?} produced NaN");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    // Block-size independence with ALL 4 extensions active simultaneously
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_anatomy(48000.0, BodyName::Female.body(), 2, pf, lex, Some(corners[2]));
        v.set_source(&SourcePatch { f0: Some(460.0), pressure: Some(11.0), ..Default::default() });
        v.set_glottis_ext(gext);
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
        assert_eq!(diff, None, "oral_anatomy block size {block} diverged at sample {diff:?}");
    }
}

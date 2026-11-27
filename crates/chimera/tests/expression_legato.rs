//! Seamless singing expression (breath attack/release, continuous F0 & pressure curves,
//! legato rest bridging) and Korean fortis (경음 ㄲ, ㄸ, ㅃ, ㅉ, ㅆ) glottal stiffening tests (Round 13).
use chimera::{ExpressionConfig, RegisterExtConfig, TongueExtConfig};
use chimera::analysis::pitch::{YinOpts, yin_pitch};
use chimera::anatomy::human::BodyName;
use chimera::phonetics::korean::Korean;
use chimera::phonetics::planner::{PlanOptions, plan_utterance};
use chimera::phonetics::sing::{SongOptions, SungNote, plan_song};
use chimera::phonetics::syllables::FrontEnd;
use chimera::phonetics::Segment;
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{
    AirwayExtensions, LarynxExtConfig, NasalExtConfig, OralAnatomyConfig, PiriformConfig, RadiationExtConfig, WallExtConfig,
};
use chimera::voice::human_voice::{HumanVoice, ResonanceBias, SourcePatch, oversample_for};

fn rms_db(slice: &[f32]) -> f64 {
    let p = slice.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / slice.len().max(1) as f64;
    10.0 * p.max(1e-20).log10()
}

fn measure_f0(sig: &[f32], fs: f64, t_center: f64) -> f64 {
    let n = 2048;
    let start = ((t_center * fs) as usize).saturating_sub(n / 2).min(sig.len() - n);
    let frame: Vec<f64> = sig[start..start + n].iter().map(|&x| x as f64).collect();
    yin_pitch(&frame, fs, YinOpts { min_f0: Some(120.0), max_f0: Some(600.0), ..Default::default() }).f0
}

#[test]
fn continuous_f0_curve_and_pressure_curve_drive_smooth_singing_expression() {
    let fs = 48000.0;

    // 1) Continuous F0 glide curve: 220 Hz -> 440 Hz over 0.1..0.9 s
    let mut v = HumanVoice::new(fs, BodyName::Female.body(), 2);
    v.set_source(&SourcePatch {
        f0: Some(220.0),
        pressure: Some(8.0),
        drift: Some(0.0),
        roughness: Some(0.0),
        ..Default::default()
    });
    v.set_f0_curve(vec![(0.0, 220.0), (0.25, 277.18), (0.50, 329.63), (0.75, 392.0), (1.0, 440.0)]);
    v.set_gate(1.0);
    let mut out = vec![0.0f32; fs as usize];
    for ch in out.chunks_mut(128) {
        v.render(ch);
    }
    assert!(out.iter().all(|x| x.is_finite()));
    assert_eq!(v.denormal_states(), 0);
    let f1 = measure_f0(&out, fs, 0.20);
    let f2 = measure_f0(&out, fs, 0.50);
    let f3 = measure_f0(&out, fs, 0.85);
    println!("f0_curve (220 -> 440 Hz) measured YIN f0: t=0.20s -> {f1:.1} Hz, t=0.50s -> {f2:.1} Hz, t=0.85s -> {f3:.1} Hz");
    assert!(f1 > 210.0 && f1 < 290.0, "early f0 should be near 250 Hz, got {f1:.1}");
    assert!(f2 > f1 + 45.0, "mid f0 should rise smoothly above early f0 ({f1:.1} -> {f2:.1})");
    assert!(f3 > f2 + 55.0 && f3 > 380.0, "late f0 should reach ~400+ Hz ({f2:.1} -> {f3:.1})");

    // 2) Continuous subglottal pressure curve: 0.45 -> 1.35 -> 0.45 crescendo-decrescendo
    let mut vp = HumanVoice::new(fs, BodyName::Female.body(), 2);
    vp.set_source(&SourcePatch {
        f0: Some(280.0),
        pressure: Some(7.0),
        drift: Some(0.0),
        roughness: Some(0.0),
        ..Default::default()
    });
    vp.set_pressure_curve(vec![(0.0, 0.45), (0.20, 0.45), (0.60, 1.35), (1.00, 0.45), (1.20, 0.45)]);
    vp.set_gate(1.0);
    let mut out_p = vec![0.0f32; (fs * 1.2) as usize];
    for ch in out_p.chunks_mut(128) {
        vp.render(ch);
    }
    assert!(out_p.iter().all(|x| x.is_finite()));
    assert_eq!(vp.denormal_states(), 0);
    let r_start = rms_db(&out_p[(0.12 * fs) as usize..(0.24 * fs) as usize]);
    let r_peak = rms_db(&out_p[(0.54 * fs) as usize..(0.66 * fs) as usize]);
    let r_end = rms_db(&out_p[(0.96 * fs) as usize..(1.08 * fs) as usize]);
    let swell_up = r_peak - r_start;
    let swell_dn = r_peak - r_end;
    println!(
        "pressure_curve (0.45 -> 1.35 -> 0.45) RMS (dB): start={r_start:.2}, peak={r_peak:.2}, end={r_end:.2} (swell +{swell_up:.2} / -{swell_dn:.2} dB)"
    );
    assert!(swell_up > 6.0, "crescendo should raise RMS by >6 dB (got {swell_up:+.2} dB)");
    assert!(swell_dn > 6.0, "decrescendo should lower RMS by >6 dB (got {swell_dn:+.2} dB)");
}

#[test]
fn korean_fortis_consonants_produce_stiff_short_vot_distinct_from_lax_and_aspirated() {
    let k = Korean;
    let syl_ga = k.word("가");
    let syl_kka = k.word("까");
    let syl_ka = k.word("카");
    let syl_sa = k.word("사");
    let syl_ssa = k.word("싸");

    // 1) Verify fortis metadata on Korean tense consonants only
    assert_eq!(syl_ga[0].onset[0].fortis, None);
    assert_eq!(syl_kka[0].onset[0].fortis, Some(true));
    assert_eq!(syl_kka[0].onset[0].aspirated, Some(false));
    assert_eq!(syl_ka[0].onset[0].fortis, None);
    assert_eq!(syl_sa[0].onset[0].fortis, None);
    assert_eq!(syl_ssa[0].onset[0].fortis, Some(true));

    // 2) Verify planner emits crisp fortis closure gesture for 까/싸 and shorter aspiration/release than 가/카
    let plan_word = |word: &str| {
        let s = &k.word(word)[0];
        let segs: Vec<Segment> = s.onset.iter().cloned().chain([s.nucleus.clone()]).chain(s.coda.iter().cloned()).collect();
        plan_utterance(&segs, &PlanOptions { body: BodyName::Female.into(), t0: 0.05, f0: Some(260.0), ..Default::default() })
    };
    let p_ga = plan_word("가");
    let p_kka = plan_word("까");
    let p_ka = plan_word("카");
    let p_ssa = plan_word("싸");

    let has_label = |plan: &chimera::phonetics::Plan, name: &str| {
        plan.gestures.iter().any(|g| g.label.as_ref().map(|l| l.as_str()) == Some(name))
    };
    let end_of = |plan: &chimera::phonetics::Plan, name: &str| {
        plan.gestures.iter().find(|g| g.label.as_ref().map(|l| l.as_str()) == Some(name)).unwrap().end()
    };
    assert!(has_label(&p_kka, "fortis"), "까 must emit fortis closure gesture");
    assert!(has_label(&p_kka, "fortis_larynx"), "까 must emit fortis_larynx gesture");
    assert!(has_label(&p_ssa, "fortis"), "싸 must emit fortis gesture");
    assert!(!has_label(&p_ga, "fortis"));

    // Compare glottal release end: fortis 까 releases right at consonant end, earlier than lax 가 / aspirated 카
    let ga_end = end_of(&p_ga, "aspiration");
    let kka_end = end_of(&p_kka, "fortis");
    let ka_end = end_of(&p_ka, "aspiration");
    println!("Korean stop release end (s): 까(fortis)={kka_end:.4} < 가(lax)={ga_end:.4} < 카(asp)={ka_end:.4}");
    assert!(kka_end < ga_end - 0.020, "fortis 까 must reach voicing onset earlier than lax 가 ({kka_end:.4} vs {ga_end:.4})");
    assert!(ga_end < ka_end - 0.035, "lax 가 must reach voicing onset earlier than aspirated 카 ({ga_end:.4} vs {ka_end:.4})");

    // 3) Acoustic render of 가 / 까 / 카 and 사 / 싸: finite, zero denormals, distinct waveforms & no clicks
    let render_syl = |word: &str| -> Vec<f32> {
        let s = k.word(word);
        let plan = plan_song(
            &[SungNote { midi: 60.0, beats: 1.0, syl: s[0].clone() }],
            &SongOptions { body: BodyName::Female.into(), bpm: 120.0, t0: 0.15, vibrato: 0.0 },
        );
        let mut v = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
        v.set_source(&SourcePatch { f0: Some(261.63), pressure: Some(8.5), drift: Some(0.0), roughness: Some(0.0), ..Default::default() });
        v.schedule(&plan.gestures);
        let mut out = vec![0.0f32; 38400];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        assert!(out.iter().all(|x| x.is_finite()), "{word} produced NaN/Inf");
        assert_eq!(v.denormal_states(), 0, "{word} left denormals");
        out
    };
    let w_ga = render_syl("가");
    let w_kka = render_syl("까");
    let w_sa = render_syl("사");
    let w_ssa = render_syl("싸");
    let diff_stop: f64 = w_ga.iter().zip(&w_kka).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
    let diff_fric: f64 = w_sa.iter().zip(&w_ssa).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
    println!("Korean fortis acoustic L2 deltas: 가 vs 까 = {diff_stop:.3}, 사 vs 싸 = {diff_fric:.3}");
    assert!(diff_stop > 0.5, "까 must be acoustically distinct from 가 (L2={diff_stop:.3})");
    assert!(diff_fric > 0.2, "싸 must be acoustically distinct from 사 (L2={diff_fric:.3})");
}

#[test]
fn expression_default_is_bit_exact_and_all_extensions_hold_across_rates_and_blocks() {
    // 1) Default ExpressionConfig & empty curves == 100% bit-identical to baseline
    let run_plain = |with_def: bool| -> Vec<f32> {
        let mut v = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
        v.set_source(&SourcePatch { f0: Some(330.0), pressure: Some(8.5), ..Default::default() });
        if with_def {
            v.set_expression(ExpressionConfig::default());
            v.set_f0_curve(Vec::new());
            v.set_pressure_curve(Vec::new());
        }
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 4800];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        out
    };
    let a = run_plain(false);
    let b = run_plain(true);
    assert_eq!(
        a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()),
        None,
        "ExpressionConfig::default() must be 100% bit-identical to legacy"
    );

    // 2) Full 10-feature stack (9 physical extensions + ExpressionConfig + f0_curve + pressure_curve)
    //    across 16/48/96 kHz & block sizes 1 / 77 / 128 / 1024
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
    let expr = ExpressionConfig { breath_attack_s: 0.045, breath_release_s: 0.065, pitch_glide_s: 0.055, legato_gap_s: 0.18 };
    let f0_pts = vec![(0.0, 260.0), (0.10, 340.0), (0.20, 440.0)];
    let p_pts = vec![(0.0, 0.75), (0.10, 1.20), (0.20, 0.85)];

    for body_name in [BodyName::Female, BodyName::Child] {
        for fs_out in [16000.0, 48000.0, 96000.0] {
            let mut v = HumanVoice::new_with_config(fs_out, body_name.body(), oversample_for(fs_out), ext_all);
            v.set_source(&SourcePatch { f0: Some(260.0), pressure: Some(9.5), ..Default::default() });
            v.set_resonance_bias(ResonanceBias { velum: 0.20, ..Default::default() });
            v.set_glottis_ext(gext);
            v.set_register_ext(rcfg);
            v.set_expression(expr);
            v.set_f0_curve(f0_pts.clone());
            v.set_pressure_curve(p_pts.clone());
            v.set_gate(1.0);
            let mut out = vec![0.0f32; (fs_out * 0.20) as usize];
            for ch in out.chunks_mut(128) {
                v.render(ch);
            }
            assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} produced NaN/Inf");
            assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
        }
    }

    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, ext_all);
        v.set_source(&SourcePatch { f0: Some(260.0), pressure: Some(9.5), ..Default::default() });
        v.set_resonance_bias(ResonanceBias { velum: 0.20, ..Default::default() });
        v.set_glottis_ext(gext);
        v.set_register_ext(rcfg);
        v.set_expression(expr);
        v.set_f0_curve(f0_pts.clone());
        v.set_pressure_curve(p_pts.clone());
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
        assert_eq!(diff, None, "expression_legato block size {block} diverged at sample {diff:?}");
    }
}

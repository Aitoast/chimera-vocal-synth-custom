//! Multi-paranasal sinuses (maxillary + sphenoid + frontal) & speaker-specific nasal tract
//! profile tests (Dang, Honda & Suzuki 1994; Maeda 1982; Feng & Castelli 1996 — Round 09).
use chimera::airway::frequency::transfer_function;
use chimera::anatomy::human::{BodyName, NEUTRAL};
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{
    AirwayExtensions, HumanAirway, LarynxExtConfig, NasalExtConfig, OralAnatomyConfig, PiriformConfig, RadiationExtConfig, WallExtConfig,
};
use chimera::voice::human_voice::{HumanVoice, ResonanceBias, SourcePatch, oversample_for};

fn nasalized_tf(body: BodyName, nx: Option<NasalExtConfig>, velum_cm2: f64, freqs: &[f64]) -> Vec<f64> {
    let mut air = HumanAirway::new_with_config(
        96000.0,
        body.body(),
        AirwayExtensions { nasal_ext: nx, ..Default::default() },
    );
    air.apply(&NEUTRAL, 0.0);
    air.net.set_port_target(air.velum_port, velum_cm2);
    air.net.snap_to_targets();
    transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), freqs, &[air.glottis_port]).mag
}

#[test]
fn sphenoid_and_frontal_sinuses_create_midband_pole_zero_modulations() {
    let freqs: Vec<f64> = (0..300).map(|i| 400.0 + 10.0 * i as f64).collect(); // 400..3390 Hz
    let base = nasalized_tf(BodyName::Female, Some(NasalExtConfig::default()), 0.45, &freqs);
    let sph = nasalized_tf(
        BodyName::Female,
        Some(NasalExtConfig {
            sphenoid_vol_cm3: 5.0,
            sphenoid_neck_area_cm2: 0.14,
            ..Default::default()
        }),
        0.45,
        &freqs,
    );
    let fr = nasalized_tf(
        BodyName::Female,
        Some(NasalExtConfig {
            frontal_vol_cm3: 4.5,
            frontal_neck_area_cm2: 0.12,
            ..Default::default()
        }),
        0.45,
        &freqs,
    );
    let both = nasalized_tf(
        BodyName::Female,
        Some(NasalExtConfig {
            sphenoid_vol_cm3: 5.0,
            sphenoid_neck_area_cm2: 0.14,
            frontal_vol_cm3: 4.5,
            frontal_neck_area_cm2: 0.12,
            ..Default::default()
        }),
        0.45,
        &freqs,
    );

    let max_delta_in = |a: &[f64], b: &[f64], lo: f64, hi: f64| -> (f64, f64) {
        let (mut best_d, mut best_f) = (0.0, 0.0);
        for (i, &f) in freqs.iter().enumerate() {
            if f >= lo && f <= hi {
                let d = (b[i] - a[i]).abs();
                if d > best_d {
                    best_d = d;
                    best_f = f;
                }
            }
        }
        (best_d, best_f)
    };

    let (d_sph, f_sph) = max_delta_in(&base, &sph, 500.0, 3000.0);
    let (d_fr, f_fr) = max_delta_in(&base, &fr, 500.0, 3000.0);
    let (d_both, f_both) = max_delta_in(&base, &both, 500.0, 3000.0);
    let (d_pair, f_pair) = max_delta_in(&sph, &both, 500.0, 3000.0);
    println!(
        "Paranasal TF max |delta| (0.5-3.0 kHz, velum=0.45): sphenoid={d_sph:.2} dB @ {f_sph:.0} Hz, frontal={d_fr:.2} dB @ {f_fr:.0} Hz, both={d_both:.2} dB @ {f_both:.0} Hz, +frontal over sph={d_pair:.2} dB @ {f_pair:.0} Hz"
    );
    assert!(d_sph > 2.0, "sphenoid sinus should produce >2 dB pole-zero modulation in 0.5-3 kHz (got {d_sph:.2} dB)");
    assert!(d_fr > 2.0, "frontal sinus should produce >2 dB pole-zero modulation in 0.5-3 kHz (got {d_fr:.2} dB)");
    assert!(d_both > 2.5, "combined sphenoid+frontal sinuses should produce >2.5 dB modulation (got {d_both:.2} dB)");
    assert!(d_pair > 1.5, "adding frontal sinus on top of sphenoid should remain distinctly measurable (got {d_pair:.2} dB)");
}

#[test]
fn maxillary_sinus_and_nasal_geometry_shift_nasal_resonances() {
    let freqs: Vec<f64> = (0..320).map(|i| 300.0 + 10.0 * i as f64).collect(); // 300..3490 Hz

    // 1) Maxillary sinus volume sweep (0.4 -> 2.0): larger volume lowers Helmholtz anti-resonance frequency
    //    (a) In open nasalized vowel (NEUTRAL, velum=0.45): coupled low-mid notch shifts downward
    let tf_small = nasalized_tf(
        BodyName::Female,
        Some(NasalExtConfig { maxillary_vol_scale: 0.4, ..Default::default() }),
        0.45,
        &freqs,
    );
    let tf_large = nasalized_tf(
        BodyName::Female,
        Some(NasalExtConfig { maxillary_vol_scale: 2.0, ..Default::default() }),
        0.45,
        &freqs,
    );
    let notch_freq = |curve: &[f64], ref_curve: &[f64], lo: f64, hi: f64| -> (f64, f64) {
        let (mut min_diff, mut min_f) = (f64::INFINITY, 0.0);
        for (i, &f) in freqs.iter().enumerate() {
            if (lo..=hi).contains(&f) {
                let diff = curve[i] - ref_curve[i];
                if diff < min_diff {
                    min_diff = diff;
                    min_f = f;
                }
            }
        }
        (min_f, min_diff)
    };
    let (f_small, dip_small) = notch_freq(&tf_small, &tf_large, 400.0, 1500.0);
    let (f_large, dip_large) = notch_freq(&tf_large, &tf_small, 400.0, 1500.0);
    println!(
        "Maxillary vol_scale 0.4 -> 2.0 (open nasalized vowel): notch shifts {f_small:.0} Hz ({dip_small:+.2} dB) -> {f_large:.0} Hz ({dip_large:+.2} dB)"
    );
    assert!(
        f_small > f_large + 50.0,
        "larger maxillary sinus volume must lower coupled nasal-F1 frequency ({f_small:.0} -> {f_large:.0} Hz)"
    );
    assert!(dip_small < -2.0 && dip_large < -2.0, "maxillary anti-resonance dip should exceed 2 dB");

    //    (b) In bilabial nasal murmur (/m/, lips closed): direct maxillary Helmholtz zero f_H ∝ 1/√V
    let murmur_tf = |vol_scale: f64| -> Vec<f64> {
        let mut air = HumanAirway::new_with_config(
            96000.0,
            BodyName::Female.body(),
            AirwayExtensions {
                nasal_ext: Some(NasalExtConfig { maxillary_vol_scale: vol_scale, ..Default::default() }),
                ..Default::default()
            },
        );
        let mut m = NEUTRAL;
        m.lip_ap = -0.2;
        m.velum = 0.45;
        air.apply(&m, 0.0);
        air.net.snap_to_targets();
        transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), &freqs, &[air.glottis_port]).mag
    };
    let m_small = murmur_tf(0.4);
    let m_large = murmur_tf(2.0);
    let (fm_small, dm_small) = notch_freq(&m_small, &m_large, 450.0, 1600.0);
    let (fm_large, dm_large) = notch_freq(&m_large, &m_small, 450.0, 1600.0);
    println!(
        "Maxillary vol_scale 0.4 -> 2.0 (nasal murmur /m/): Helmholtz zero shifts {fm_small:.0} Hz ({dm_small:+.2} dB) -> {fm_large:.0} Hz ({dm_large:+.2} dB)"
    );
    assert!(
        fm_small > fm_large + 350.0,
        "in nasal murmur, larger maxillary sinus volume must shift Helmholtz zero down by >350 Hz ({fm_small:.0} -> {fm_large:.0} Hz)"
    );

    // 2) Nasal cross-sectional area sweep (0.6 -> 1.6) & length sweep (0.8 -> 1.2)
    let tf_narrow = nasalized_tf(
        BodyName::Female,
        Some(NasalExtConfig { nasal_area_scale: 0.6, ..Default::default() }),
        0.45,
        &freqs,
    );
    let tf_wide = nasalized_tf(
        BodyName::Female,
        Some(NasalExtConfig { nasal_area_scale: 1.6, ..Default::default() }),
        0.45,
        &freqs,
    );
    let max_area_delta = tf_narrow
        .iter()
        .zip(&tf_wide)
        .map(|(a, b)| (b - a).abs())
        .fold(0.0f64, f64::max);

    let tf_short = nasalized_tf(
        BodyName::Female,
        Some(NasalExtConfig { nasal_len_scale: 0.80, ..Default::default() }),
        0.45,
        &freqs,
    );
    let tf_long = nasalized_tf(
        BodyName::Female,
        Some(NasalExtConfig { nasal_len_scale: 1.20, ..Default::default() }),
        0.45,
        &freqs,
    );
    let max_len_delta = tf_short
        .iter()
        .zip(&tf_long)
        .map(|(a, b)| (b - a).abs())
        .fold(0.0f64, f64::max);

    println!("Nasal geometry TF max |delta| (0.3-3.5 kHz): area(0.6->1.6)={max_area_delta:.2} dB, len(0.8->1.2)={max_len_delta:.2} dB");
    assert!(max_area_delta > 2.5, "nasal_area_scale 0.6 -> 1.6 should shift nasal transfer function by >2.5 dB (got {max_area_delta:.2} dB)");
    assert!(max_len_delta > 2.5, "nasal_len_scale 0.8 -> 1.2 should shift nasal resonances by >2.5 dB (got {max_len_delta:.2} dB)");
}

#[test]
fn nasal_ext_default_matches_none_bit_for_bit() {
    for velum in [0.0, 0.45] {
        let run = |nx: Option<NasalExtConfig>| -> Vec<f32> {
            let mut v = HumanVoice::new_with_config(
                48000.0,
                BodyName::Female.body(),
                2,
                AirwayExtensions { nasal_ext: nx, ..Default::default() },
            );
            v.set_source(&SourcePatch::f0(320.0));
            v.set_resonance_bias(ResonanceBias { velum, ..Default::default() });
            v.set_gate(1.0);
            let mut out = vec![0.0f32; 4800];
            for ch in out.chunks_mut(128) {
                v.render(ch);
            }
            out
        };
        let a = run(None);
        let b = run(Some(NasalExtConfig::default()));
        assert_eq!(
            a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()),
            None,
            "default NasalExtConfig must be bit-identical to None (velum={velum})"
        );
    }
}

#[test]
fn nasal_ext_with_all_7_extensions_holds_across_rates_extremes_and_block_sizes() {
    let corners = [
        // Extreme small/short/high-neck corner (hardest CFL & Helmholtz stability stress)
        NasalExtConfig {
            nasal_len_scale: 0.75,
            nasal_area_scale: 0.50,
            nasal_damping: 0.50,
            maxillary_vol_scale: 0.25,
            maxillary_neck_scale: 2.50,
            sphenoid_vol_cm3: 0.05,
            sphenoid_neck_area_cm2: 0.35,
            frontal_vol_cm3: 0.05,
            frontal_neck_area_cm2: 0.30,
        },
        // Extreme large/long/high-damping corner
        NasalExtConfig {
            nasal_len_scale: 1.25,
            nasal_area_scale: 1.80,
            nasal_damping: 3.00,
            maxillary_vol_scale: 2.20,
            maxillary_neck_scale: 0.30,
            sphenoid_vol_cm3: 10.0,
            sphenoid_neck_area_cm2: 0.04,
            frontal_vol_cm3: 12.0,
            frontal_neck_area_cm2: 0.03,
        },
        // Realistic adult female nasal mask + multi-sinus configuration
        NasalExtConfig {
            nasal_len_scale: 0.96,
            nasal_area_scale: 1.10,
            nasal_damping: 1.15,
            maxillary_vol_scale: 0.85,
            maxillary_neck_scale: 1.20,
            sphenoid_vol_cm3: 4.5,
            sphenoid_neck_area_cm2: 0.14,
            frontal_vol_cm3: 4.0,
            frontal_neck_area_cm2: 0.11,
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
        nasal_ext: None,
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

    // 1) CFL check across all 3 bodies & all standard sample rates (8..96 kHz)
    let mut max_cfl = 0.0f64;
    for body_name in [BodyName::Male, BodyName::Female, BodyName::Child] {
        let body = body_name.body();
        for fs_out in [8000.0, 16000.0, 22050.0, 32000.0, 44100.0, 48000.0, 96000.0] {
            let os = oversample_for(fs_out);
            for nx in corners {
                let mut air = HumanAirway::new_with_config(
                    fs_out * os as f64,
                    body,
                    AirwayExtensions { nasal_ext: Some(nx), ..base_ext },
                );
                air.apply(&NEUTRAL, 0.0);
                let cfl = air.net.check_cfl();
                if cfl > max_cfl {
                    max_cfl = cfl;
                }
                assert!(cfl <= 0.971, "{body_name:?} fs_out={fs_out} os={os} nx={nx:?}: CFL {cfl:.4}");
            }
        }
    }
    println!("Max CFL across all 3 bodies x 7 sample rates x 3 extreme corners (all 7 extensions): {max_cfl:.4}");

    // 2) Time-domain multi-rate stability & zero denormals at 16/48/96 kHz
    for body_name in [BodyName::Female, BodyName::Child] {
        for nx in corners {
            for fs_out in [16000.0, 48000.0, 96000.0] {
                let mut v = HumanVoice::new_with_config(
                    fs_out,
                    body_name.body(),
                    oversample_for(fs_out),
                    AirwayExtensions { nasal_ext: Some(nx), ..base_ext },
                );
                v.set_source(&SourcePatch { f0: Some(430.0), pressure: Some(11.0), ..Default::default() });
                v.set_resonance_bias(ResonanceBias { velum: 0.35, ..Default::default() });
                v.set_glottis_ext(gext);
                v.set_gate(1.0);
                let mut out = vec![0.0f32; (fs_out * 0.20) as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} nx={nx:?} produced NaN/Inf");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    // 3) Block-size independence with ALL 7 extensions active simultaneously
    let ext_all = AirwayExtensions { nasal_ext: Some(corners[2]), ..base_ext };
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, ext_all);
        v.set_source(&SourcePatch { f0: Some(430.0), pressure: Some(11.0), ..Default::default() });
        v.set_resonance_bias(ResonanceBias { velum: 0.35, ..Default::default() });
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
        assert_eq!(diff, None, "nasal_ext block size {block} diverged at sample {diff:?}");
    }
}

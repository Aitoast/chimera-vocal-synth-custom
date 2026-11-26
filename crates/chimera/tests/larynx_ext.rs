//! Speaker-specific epilarynx geometry, laryngeal ventricle (sinus of Morgagni), and epiglottic
//! vallecula side-branch tests (Takemoto et al. 2006, 2013; Story 2005).
use chimera::airway::frequency::transfer_function;
use chimera::anatomy::human::{BodyName, NEUTRAL};
use chimera::math::log10;
use chimera::voice::human_airway::{HumanAirway, LarynxExtConfig, PiriformConfig};
use chimera::voice::human_voice::{HumanVoice, SourcePatch, oversample_for};

fn transfer_db(air: &mut HumanAirway, epi_narrow: f64, freqs: &[f64]) -> Vec<f64> {
    let mut a = NEUTRAL;
    a.epilarynx = epi_narrow;
    air.apply(&a, 0.0);
    let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), freqs, &[air.glottis_port]);
    tf.mag.iter().map(|&m| 20.0 * log10(m.max(1e-12))).collect()
}

fn band_mean(freqs: &[f64], db: &[f64], lo: f64, hi: f64) -> f64 {
    let mut s = 0.0;
    let mut c = 0usize;
    for (&f, &v) in freqs.iter().zip(db) {
        if f >= lo && f <= hi {
            s += v;
            c += 1;
        }
    }
    s / c.max(1) as f64
}

#[test]
fn shorter_epilarynx_shifts_ring_cluster_into_3_2_to_4_5_khz() {
    use chimera::airway::frequency::find_peaks;
    let body = BodyName::Male.body(); // epi_len = 2.4 cm at 1.0 -> F4/epilarynx ring near 3.1 kHz
    let freqs: Vec<f64> = (0..650).map(|i| 500.0 + 10.0 * i as f64).collect();
    let pf = Some(PiriformConfig {
        left_len_cm: 1.05,
        right_len_cm: 1.25,
        left_area_cm2: 0.25,
        right_area_cm2: 0.28,
        tap_cm: 2.3,
        damping: 2.5,
    });

    let f4_of = |scale: f64| -> (f64, f64, Vec<f64>) {
        let lex = LarynxExtConfig {
            epilarynx_len_scale: scale,
            epilarynx_area_scale: 0.85,
            ..LarynxExtConfig::for_body(body)
        };
        let mut air = HumanAirway::new_with_extensions(96000.0, body, pf, Some(lex));
        let mut a = NEUTRAL;
        a.epilarynx = 0.75;
        air.apply(&a, 0.0);
        let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), &freqs, &[air.glottis_port]);
        let db: Vec<f64> = tf.mag.iter().map(|&m| 20.0 * log10(m.max(1e-12))).collect();
        let peaks: Vec<f64> = find_peaks(&freqs, &tf.mag, 150.0).into_iter().map(|p| p.freq).collect();
        let ring = band_mean(&freqs, &db, 3200.0, 4500.0);
        let f4 = peaks.get(3).copied().unwrap_or(0.0);
        println!("scale={scale:.2}: peaks={peaks:?}, 3.2-4.5k={ring:.2} dB");
        (f4, ring, peaks)
    };

    let (f4_long, ring_long, _) = f4_of(1.25);
    let (f4_base, _ring_base, _) = f4_of(1.00);
    let (f4_mid, ring_mid, _) = f4_of(0.80);
    let (f4_short, ring_short, _) = f4_of(0.65);

    assert!(
        f4_mid > f4_long + 250.0,
        "shortening epilarynx (1.25 -> 0.80) should raise F4/epilarynx resonance ({f4_long:.0} -> {f4_mid:.0} Hz)"
    );
    assert!(
        f4_short > f4_base + 200.0 || ring_mid > ring_long + 1.5,
        "shorter epilarynx should shift epilaryngeal ring upward (f4: {f4_base:.0} -> {f4_short:.0}, 3.2-4.5k: {ring_long:.2} -> {ring_mid:.2} / {ring_short:.2} dB)"
    );
}

#[test]
fn ventricle_and_vallecula_side_cavities_shape_high_frequency_transfer_function() {
    let body = BodyName::Female.body();
    let freqs: Vec<f64> = (0..650).map(|i| 1000.0 + 10.0 * i as f64).collect();
    let pf = Some(PiriformConfig {
        left_len_cm: 1.10,
        right_len_cm: 1.30,
        left_area_cm2: 0.25,
        right_area_cm2: 0.28,
        tap_cm: 2.3,
        damping: 2.5,
    });

    let base_lex = LarynxExtConfig {
        epilarynx_len_scale: 0.75,
        epilarynx_area_scale: 0.90,
        ..LarynxExtConfig::for_body(body)
    };
    let mut air_base = HumanAirway::new_with_extensions(96000.0, body, pf, Some(base_lex));
    let db_base = transfer_db(&mut air_base, 0.60, &freqs);

    let vent_lex = LarynxExtConfig {
        ventricle_vol_cm3: 0.55,
        ventricle_neck_area_cm2: 0.25,
        ventricle_neck_len_cm: 0.30,
        ..base_lex
    };
    let mut air_vent = HumanAirway::new_with_extensions(96000.0, body, pf, Some(vent_lex));
    let db_vent = transfer_db(&mut air_vent, 0.60, &freqs);

    let val_lex = LarynxExtConfig {
        vallecula_len_cm: 1.15,
        vallecula_area_cm2: 0.45,
        vallecula_tap_cm: 3.4,
        vallecula_damping: 1.5,
        ..base_lex
    };
    let mut air_val = HumanAirway::new_with_extensions(96000.0, body, pf, Some(val_lex));
    let db_val = transfer_db(&mut air_val, 0.60, &freqs);

    let max_diff = |a: &[f64], b: &[f64], lo: f64, hi: f64| -> f64 {
        freqs
            .iter()
            .zip(a.iter().zip(b))
            .filter(|&(f, _)| *f >= lo && *f <= hi)
            .map(|(_, (x, y))| (x - y).abs())
            .fold(0.0f64, f64::max)
    };
    let dv = max_diff(&db_base, &db_vent, 2500.0, 6500.0);
    let dl = max_diff(&db_base, &db_val, 2500.0, 6500.0);
    println!("max 2.5-6.5 kHz TF delta: ventricle={dv:.2} dB, vallecula={dl:.2} dB");
    assert!(dv > 1.5, "laryngeal ventricle cavity should measurably affect 2.5-6.5 kHz TF (got {dv:.2} dB)");
    assert!(dl > 2.5, "vallecula side-branch should measurably shape 2.5-6.5 kHz TF (got {dl:.2} dB)");
}

#[test]
fn larynx_ext_holds_cfl_stability_and_block_independence_across_rates() {
    let corners = [
        // Tiny ventricle + huge neck + short vallecula + shortest epilarynx (worst-case CFL/Helmholtz corner)
        LarynxExtConfig {
            epilarynx_len_scale: 0.55,
            epilarynx_area_scale: 0.40,
            ventricle_vol_cm3: 0.02,
            ventricle_neck_area_cm2: 0.60,
            ventricle_neck_len_cm: 0.15,
            vallecula_len_cm: 0.10,
            vallecula_area_cm2: 0.08,
            vallecula_tap_cm: 2.5,
            vallecula_damping: 0.5,
        },
        // Largest ventricle + longest vallecula + longest epilarynx
        LarynxExtConfig {
            epilarynx_len_scale: 1.35,
            epilarynx_area_scale: 1.60,
            ventricle_vol_cm3: 1.50,
            ventricle_neck_area_cm2: 0.05,
            ventricle_neck_len_cm: 0.80,
            vallecula_len_cm: 1.60,
            vallecula_area_cm2: 0.90,
            vallecula_tap_cm: 5.0,
            vallecula_damping: 5.0,
        },
        // Physiological bright singing configuration
        LarynxExtConfig {
            epilarynx_len_scale: 0.72,
            epilarynx_area_scale: 0.80,
            ventricle_vol_cm3: 0.40,
            ventricle_neck_area_cm2: 0.22,
            ventricle_neck_len_cm: 0.35,
            vallecula_len_cm: 0.85,
            vallecula_area_cm2: 0.35,
            vallecula_tap_cm: 3.4,
            vallecula_damping: 1.8,
        },
    ];
    let pf = Some(PiriformConfig {
        left_len_cm: 0.95,
        right_len_cm: 1.30,
        left_area_cm2: 0.25,
        right_area_cm2: 0.32,
        tap_cm: 2.2,
        damping: 2.5,
    });

    for body_name in [BodyName::Male, BodyName::Female, BodyName::Child] {
        let body = body_name.body();
        for fs_out in [8000.0, 16000.0, 22050.0, 32000.0, 44100.0, 48000.0, 96000.0] {
            let os = oversample_for(fs_out);
            for lex in corners {
                let mut air = HumanAirway::new_with_extensions(fs_out * os as f64, body, pf, Some(lex));
                air.apply(&NEUTRAL, 0.0);
                let cfl = air.net.check_cfl();
                assert!(cfl <= 0.971, "{body_name:?} fs_out={fs_out} os={os} lex={lex:?}: CFL {cfl:.3}");
            }
        }
    }

    // Time-domain voice stability at 16 kHz (Bluetooth) and 48 kHz with worst-case tiny ventricle + short vallecula
    for body_name in [BodyName::Female, BodyName::Child] {
        for &lex in &[corners[0], corners[2]] {
            let render_rms = |fs_out: f64| -> f64 {
                let mut v = HumanVoice::new_with_extensions(fs_out, body_name.body(), oversample_for(fs_out), pf, Some(lex));
                v.set_source(&SourcePatch::f0(380.0));
                v.set_gate(1.0);
                let mut out = vec![0.0f32; fs_out as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} at {fs_out} Hz produced NaN");
                let tail = &out[out.len() / 2..];
                (tail.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / tail.len() as f64).sqrt()
            };
            let r48 = render_rms(48000.0);
            let r16 = render_rms(16000.0);
            assert!(r48 > 0.01 && r16 > 0.5 * r48 && r16 < 2.0 * r48, "{body_name:?}: RMS 16k={r16:.4}, 48k={r48:.4}");
        }
    }

    // Block-size independence with both piriform + larynx_ext active
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_extensions(48000.0, BodyName::Female.body(), 2, pf, Some(corners[2]));
        v.set_source(&SourcePatch::f0(430.0));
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
        assert_eq!(diff, None, "larynx_ext block size {block} diverged at sample {diff:?}");
    }
}

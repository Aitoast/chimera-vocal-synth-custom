//! Paired asymmetric piriform fossae (Dang & Honda 1997): spectral-zero splitting, frequency
//! shifting, mucosal damping Q control, CFL stability across device sample rates, and block-size
//! independence.
use chimera::airway::frequency::transfer_function;
use chimera::anatomy::human::{BodyName, NEUTRAL};
use chimera::math::log10;
use chimera::voice::human_airway::{HumanAirway, PiriformConfig};
use chimera::voice::human_voice::{HumanVoice, SourcePatch, oversample_for};

fn transfer_db(air: &mut HumanAirway, freqs: &[f64]) -> Vec<f64> {
    air.apply(&NEUTRAL, 0.0);
    let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), freqs, &[air.glottis_port]);
    tf.mag.iter().map(|&m| 20.0 * log10(m.max(1e-12))).collect()
}

fn find_dips(freqs: &[f64], db: &[f64], lo: f64, hi: f64) -> Vec<(f64, f64)> {
    let mut dips = Vec::new();
    for i in 1..freqs.len() - 1 {
        if freqs[i] < lo || freqs[i] > hi {
            continue;
        }
        if db[i] < db[i - 1] && db[i] <= db[i + 1] {
            // Require a genuine local valley (>= 2 dB below surrounding ±300 Hz shoulders)
            let left_max = freqs
                .iter()
                .zip(db)
                .filter(|&(f, _)| *f >= freqs[i] - 350.0 && *f < freqs[i])
                .map(|(_, v)| *v)
                .fold(f64::NEG_INFINITY, f64::max);
            let right_max = freqs
                .iter()
                .zip(db)
                .filter(|&(f, _)| *f > freqs[i] && *f <= freqs[i] + 350.0)
                .map(|(_, v)| *v)
                .fold(f64::NEG_INFINITY, f64::max);
            let depth = left_max.min(right_max) - db[i];
            if depth >= 6.0 {
                dips.push((freqs[i], depth));
            }
        }
    }
    dips
}

#[test]
fn asymmetric_piriform_splits_anti_formant_and_shortening_lifts_presence_band() {
    let body = BodyName::Female.body();
    let freqs: Vec<f64> = (0..650).map(|i| 1500.0 + 10.0 * i as f64).collect();

    // Baseline single fossa (L = 2.0 * 0.9 = 1.80 cm, A = 0.729 cm²)
    let mut air_base = HumanAirway::new(96000.0, body);
    let db_base = transfer_db(&mut air_base, &freqs);
    let dips_base = find_dips(&freqs, &db_base, 2800.0, 6500.0);

    // Paired asymmetric fossae (Dang & Honda 1997: distinct left/right lengths)
    let asym = PiriformConfig {
        left_len_cm: 1.55,
        right_len_cm: 2.15,
        left_area_cm2: 0.35,
        right_area_cm2: 0.35,
        tap_cm: 2.4,
        damping: 1.0,
    };
    let mut air_asym = HumanAirway::new_with_piriform(96000.0, body, Some(asym));
    let db_asym = transfer_db(&mut air_asym, &freqs);
    let dips_asym = find_dips(&freqs, &db_asym, 2800.0, 6500.0);

    // Shorter fossae shift spectral zeros above 5 kHz, opening the 3.4-4.8 kHz presence band
    let short = PiriformConfig {
        left_len_cm: 1.05,
        right_len_cm: 1.25,
        left_area_cm2: 0.28,
        right_area_cm2: 0.32,
        tap_cm: 2.4,
        damping: 1.5,
    };
    let mut air_short = HumanAirway::new_with_piriform(96000.0, body, Some(short));
    let db_short = transfer_db(&mut air_short, &freqs);

    let band_mean = |db: &[f64], lo: f64, hi: f64| -> f64 {
        let mut s = 0.0;
        let mut c = 0usize;
        for (&f, &v) in freqs.iter().zip(db) {
            if f >= lo && f <= hi {
                s += v;
                c += 1;
            }
        }
        s / c as f64
    };
    let pres_base = band_mean(&db_base, 3400.0, 4800.0);
    let pres_short = band_mean(&db_short, 3400.0, 4800.0);

    println!("baseline deep dips (>=6 dB): {dips_base:?}");
    println!("asymmetric deep dips (>=6 dB): {dips_asym:?}");
    println!("3.4-4.8 kHz band: base={pres_base:.2} dB, short={pres_short:.2} dB");

    let max_base_depth = dips_base.iter().map(|d| d.1).fold(0.0f64, f64::max);
    let max_asym_depth = dips_asym.iter().map(|d| d.1).fold(0.0f64, f64::max);
    assert!(max_base_depth > 18.0, "baseline single fossa should create a deep anti-formant (>18 dB), got {dips_base:?}");
    assert!(dips_asym.len() >= 2, "asymmetric paired fossae should produce >=2 distinct anti-formant dips, got {dips_asym:?}");
    assert!(
        max_asym_depth < max_base_depth - 5.0,
        "splitting symmetric fossa into asymmetric L/R should soften peak notch depth ({max_base_depth:.2} dB -> {max_asym_depth:.2} dB)"
    );
    assert!(
        pres_short > pres_base + 3.0,
        "shorter paired fossae should lift 3.4-4.8 kHz presence band (base {pres_base:.2} dB, short {pres_short:.2} dB)"
    );
}

#[test]
fn piriform_damping_controls_anti_formant_depth() {
    let body = BodyName::Female.body();
    let freqs: Vec<f64> = (0..500).map(|i| 2000.0 + 10.0 * i as f64).collect();
    let make = |damping: f64| {
        let cfg = PiriformConfig {
            left_len_cm: 1.75,
            right_len_cm: 1.75,
            left_area_cm2: 0.36,
            right_area_cm2: 0.36,
            tap_cm: 2.3,
            damping,
        };
        let mut air = HumanAirway::new_with_piriform(96000.0, body, Some(cfg));
        let db = transfer_db(&mut air, &freqs);
        let dips = find_dips(&freqs, &db, 3500.0, 6000.0);
        *dips
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or_else(|| panic!("expected a deep anti-formant dip at damping={damping}"))
    };
    let (f_lo, d_lo) = make(0.7);
    let (f_hi, d_hi) = make(4.0);
    println!("damping 0.7 -> dip ({f_lo:.0} Hz, depth {d_lo:.2} dB); damping 4.0 -> dip ({f_hi:.0} Hz, depth {d_hi:.2} dB)");
    assert!(d_hi < d_lo - 3.0, "higher mucosal damping should soften notch depth: {d_lo:.2} dB -> {d_hi:.2} dB");
}

#[test]
fn paired_piriform_holds_cfl_and_stability_across_rates_and_extremes() {
    let extremes = [
        PiriformConfig { left_len_cm: 0.6, right_len_cm: 0.6, left_area_cm2: 0.08, right_area_cm2: 0.08, tap_cm: 1.5, damping: 0.5 },
        PiriformConfig { left_len_cm: 0.6, right_len_cm: 2.6, left_area_cm2: 1.20, right_area_cm2: 0.08, tap_cm: 3.5, damping: 6.0 },
        PiriformConfig { left_len_cm: 1.1, right_len_cm: 1.5, left_area_cm2: 0.35, right_area_cm2: 0.55, tap_cm: 2.6, damping: 1.5 },
        PiriformConfig { left_len_cm: 2.6, right_len_cm: 2.6, left_area_cm2: 1.20, right_area_cm2: 1.20, tap_cm: 2.2, damping: 0.5 },
    ];
    for body_name in [BodyName::Male, BodyName::Female, BodyName::Child] {
        let body = body_name.body();
        for fs_out in [8000.0, 16000.0, 22050.0, 32000.0, 44100.0, 48000.0, 96000.0] {
            let os = oversample_for(fs_out);
            for cfg in extremes {
                let mut air = HumanAirway::new_with_piriform(fs_out * os as f64, body, Some(cfg));
                air.apply(&NEUTRAL, 0.0);
                let cfl = air.net.check_cfl();
                assert!(cfl <= 0.971, "{body_name:?} fs_out={fs_out} os={os} cfg={cfg:?}: CFL {cfl:.3}");
            }
        }
    }

    // Time-domain voice stability check at 16 kHz (Bluetooth) and 48 kHz with shortest fossae
    for body_name in [BodyName::Female, BodyName::Child] {
        let cfg = extremes[0];
        let render_rms = |fs_out: f64| -> f64 {
            let mut v = HumanVoice::new_with_piriform(fs_out, body_name.body(), oversample_for(fs_out), Some(cfg));
            v.set_source(&SourcePatch::f0(220.0));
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

#[test]
fn paired_piriform_is_block_size_independent() {
    let cfg = PiriformConfig {
        left_len_cm: 1.15,
        right_len_cm: 1.65,
        left_area_cm2: 0.30,
        right_area_cm2: 0.45,
        tap_cm: 2.5,
        damping: 1.8,
    };
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_piriform(48000.0, BodyName::Female.body(), 2, Some(cfg));
        v.set_source(&SourcePatch::f0(420.0));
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
        assert_eq!(r128.len(), got.len());
        let diff = r128.iter().zip(&got).position(|(a, b)| a.to_bits() != b.to_bits());
        assert_eq!(diff, None, "block size {block} diverged at sample {diff:?}");
    }
}

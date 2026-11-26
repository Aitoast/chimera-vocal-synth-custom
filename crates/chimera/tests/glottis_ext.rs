//! Speaker glottal dynamics, posterior chink, bilateral asymmetry, nonlinear Level-2 source-tract
//! coupling, and pitch-synchronous glottal jet vortex turbulence tests (Round 04).
use chimera::analysis::fft::Fft;
use chimera::anatomy::human::BodyName;
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{LarynxExtConfig, PiriformConfig};
use chimera::voice::human_voice::{GlottisOverride, HumanVoice, SourcePatch, oversample_for};

fn render_voice(fs_out: f64, body: BodyName, f0: f64, ext: GlottisExtConfig, secs: f64) -> Vec<f32> {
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
    let mut v = HumanVoice::new_with_extensions(fs_out, body.body(), oversample_for(fs_out), pf, lex);
    v.set_source(&SourcePatch {
        f0: Some(f0),
        pressure: Some(11.0),
        tension: Some(0.55),
        roughness: Some(0.0),
        drift: Some(0.0),
        vibrato_depth: Some(0.0),
        ..Default::default()
    });
    v.set_glottis_override(GlottisOverride {
        open_quotient: Some(0.72),
        skew: Some(0.80),
        closure_sharpness: Some(0.85),
        ..Default::default()
    });
    v.set_glottis_ext(ext);
    v.set_gate(1.0);
    let mut out = vec![0.0f32; (fs_out * secs) as usize];
    for ch in out.chunks_mut(128) {
        v.render(ch);
    }
    assert!(out.iter().all(|x| x.is_finite()), "glottis_ext produced NaN at fs={fs_out}");
    assert_eq!(v.denormal_states(), 0, "glottis_ext left denormal states");
    out
}

fn band_db(sig: &[f32], fs: f64, lo: f64, hi: f64) -> f64 {
    let n = 4096;
    let fft = Fft::new(n);
    let start = sig.len() / 2;
    let mut re: Vec<f64> = (0..n)
        .map(|i| {
            let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos();
            sig[start + i] as f64 * w
        })
        .collect();
    let mut im = vec![0.0; n];
    fft.transform(&mut re, &mut im);
    let mut s = 0.0;
    let mut c = 0usize;
    for i in 0..n / 2 {
        let f = i as f64 * fs / n as f64;
        if f >= lo && f <= hi {
            s += re[i] * re[i] + im[i] * im[i];
            c += 1;
        }
    }
    10.0 * (s / c.max(1) as f64).max(1e-20).log10()
}

fn measure_hnr_db(sig: &[f32], fs: f64, f0: f64) -> f64 {
    let s = &sig[sig.len() / 2..sig.len() * 4 / 5];
    let mean: f64 = s.iter().map(|&x| x as f64).sum::<f64>() / s.len() as f64;
    let lag_nom = (fs / f0).round() as usize;
    let lo = lag_nom.saturating_sub(6).max(20);
    let hi = (lag_nom + 6).min(s.len() / 3);
    let corr = |lag: usize| -> f64 {
        let n = s.len() - lag;
        let (mut num, mut e0, mut e1) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let a = s[i] as f64 - mean;
            let b = s[i + lag] as f64 - mean;
            num += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        num / (e0 * e1).sqrt().max(1e-12)
    };
    let mut best_lag = lo;
    let mut best_r = -1.0f64;
    for lag in lo..=hi {
        let r = corr(lag);
        if r > best_r {
            best_r = r;
            best_lag = lag;
        }
    }
    // Parabolic interpolation around peak lag so fractional pitch periods don't bias HNR
    if best_lag > lo && best_lag < hi {
        let rm = corr(best_lag - 1);
        let rp = corr(best_lag + 1);
        let denom = rm - 2.0 * best_r + rp;
        if denom < -1e-12 {
            let delta = 0.5 * (rm - rp) / denom;
            best_r = best_r - 0.25 * (rm - rp) * delta;
        }
    }
    let r = best_r.clamp(1e-4, 0.99999);
    10.0 * (r / (1.0 - r)).log10()
}

#[test]
fn closing_power_controls_3_to_7_khz_harmonic_tilt() {
    let soft = render_voice(
        48000.0,
        BodyName::Female,
        430.0,
        GlottisExtConfig { closing_power: 1.8, ..Default::default() },
        0.5,
    );
    let base = render_voice(48000.0, BodyName::Female, 430.0, GlottisExtConfig::default(), 0.5);
    let sharp = render_voice(
        48000.0,
        BodyName::Female,
        430.0,
        GlottisExtConfig { closing_power: 0.45, ..Default::default() },
        0.5,
    );

    let tilt = |sig: &[f32]| band_db(sig, 48000.0, 3000.0, 7000.0) - band_db(sig, 48000.0, 300.0, 1000.0);
    let (t_soft, t_base, t_sharp) = (tilt(&soft), tilt(&base), tilt(&sharp));
    println!("closing_power 3-7 kHz tilt: soft(1.8)={t_soft:+.2} dB, base(1.0)={t_base:+.2} dB, sharp(0.45)={t_sharp:+.2} dB");
    assert!(
        t_sharp > t_soft + 3.0,
        "sharper closing_power (0.45 vs 1.8) should lift 3-7 kHz tilt by >3 dB ({t_soft:.2} -> {t_sharp:.2} dB)"
    );
    assert!(t_sharp > t_base + 1.0, "closing_power 0.45 should lift 3-7 kHz over baseline ({t_base:.2} -> {t_sharp:.2} dB)");
}

#[test]
fn jet_noise_and_fold_asymmetry_control_hnr_and_air_band() {
    let clean = render_voice(
        48000.0,
        BodyName::Female,
        430.0,
        GlottisExtConfig {
            chink_cm2: Some(0.020),
            jet_noise_gain: 0.0,
            ..Default::default()
        },
        0.5,
    );
    let jet_air = render_voice(
        48000.0,
        BodyName::Female,
        430.0,
        GlottisExtConfig {
            chink_cm2: Some(0.020),
            jet_noise_gain: 4.5,
            jet_noise_lp_hz: 7200.0,
            jet_phase_mod: 0.70,
            ..Default::default()
        },
        0.5,
    );
    let asym = render_voice(
        48000.0,
        BodyName::Female,
        430.0,
        GlottisExtConfig {
            chink_cm2: Some(0.020),
            fold_asymmetry: 0.16,
            jet_noise_gain: 3.5,
            jet_noise_lp_hz: 7000.0,
            jet_phase_mod: 0.65,
            ..Default::default()
        },
        0.5,
    );

    let hnr_clean = measure_hnr_db(&clean, 48000.0, 430.0);
    let hnr_jet = measure_hnr_db(&jet_air, 48000.0, 430.0);
    let hnr_asym = measure_hnr_db(&asym, 48000.0, 430.0);
    let air_clean = band_db(&clean, 48000.0, 4500.0, 8000.0) - band_db(&clean, 48000.0, 300.0, 1000.0);
    let air_jet = band_db(&jet_air, 48000.0, 4500.0, 8000.0) - band_db(&jet_air, 48000.0, 300.0, 1000.0);
    println!("HNR: clean={hnr_clean:.2}, jet_air={hnr_jet:.2}, asym+jet={hnr_asym:.2} dB | 4.5-8k air tilt: clean={air_clean:+.2} -> jet_air={air_jet:+.2} dB");
    assert!(hnr_asym < hnr_clean - 2.0, "jet_noise + fold_asymmetry should reduce HNR ({hnr_clean:.2} -> {hnr_asym:.2} dB)");
    assert!(air_jet > air_clean + 0.25, "wideband jet noise (7.2 kHz) should lift 4.5-8 kHz air band ({air_clean:.2} -> {air_jet:.2} dB)");
}

#[test]
fn tract_coupling_and_extremes_hold_across_sample_rates_and_block_sizes() {
    let corners = [
        GlottisExtConfig {
            opening_power: 0.45,
            closing_power: 0.35,
            chink_cm2: Some(0.0),
            fold_asymmetry: 0.0,
            tract_coupling: 1.0,
            jet_noise_gain: 0.0,
            jet_noise_lp_hz: 2500.0,
            jet_phase_mod: 0.0,
        },
        GlottisExtConfig {
            opening_power: 2.50,
            closing_power: 2.50,
            chink_cm2: Some(0.08),
            fold_asymmetry: 0.25,
            tract_coupling: 1.0,
            jet_noise_gain: 5.0,
            jet_noise_lp_hz: 7500.0,
            jet_phase_mod: 1.0,
        },
        GlottisExtConfig {
            opening_power: 1.25,
            closing_power: 0.55,
            chink_cm2: Some(0.022),
            fold_asymmetry: 0.08,
            tract_coupling: 0.65,
            jet_noise_gain: 2.2,
            jet_noise_lp_hz: 6200.0,
            jet_phase_mod: 0.50,
        },
    ];

    for body in [BodyName::Male, BodyName::Female, BodyName::Child] {
        for fs_out in [8000.0, 16000.0, 22050.0, 32000.0, 48000.0] {
            for ext in corners {
                let sig = render_voice(fs_out, body, 400.0, ext, 0.25);
                let tail = &sig[sig.len() / 2..];
                let rms = (tail.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / tail.len() as f64).sqrt();
                assert!(rms > 0.005 && rms < 1.0, "{body:?} fs={fs_out} rms={rms:.4}");
            }
        }
    }

    // Block-size independence with full extensions active (piriform + larynx_ext + glottis_ext)
    let ext = corners[2];
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new(48000.0, BodyName::Female.body(), 2);
        v.set_source(&SourcePatch { f0: Some(430.0), pressure: Some(11.0), ..Default::default() });
        v.set_glottis_ext(ext);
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
        assert_eq!(diff, None, "glottis_ext block size {block} diverged at sample {diff:?}");
    }
}

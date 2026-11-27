//! Spherical head baffle diffraction, lip radiation impedance scaling, and lip-nostril dual
//! radiation path-length delay tests (Morse & Ingard 1968; Flanagan 1972; Arnela et al. 2013 — Round 08).
use chimera::airway::frequency::{find_peaks, transfer_function};
use chimera::analysis::fft::Fft;
use chimera::anatomy::human::{BodyName, NEUTRAL};
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{
    AirwayExtensions, HumanAirway, LarynxExtConfig, OralAnatomyConfig, PiriformConfig, RadiationExtConfig, WallExtConfig,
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
fn spherical_head_baffle_lifts_high_frequency_radiation_by_3_to_6_db() {
    let render = |baffle_strength: f64| -> Vec<f32> {
        let rx = RadiationExtConfig {
            head_radius_cm: 8.5,
            baffle_strength,
            ..Default::default()
        };
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, AirwayExtensions { radiation_ext: Some(rx), ..Default::default() });
        v.set_source(&SourcePatch {
            f0: Some(220.0),
            pressure: Some(8.0),
            drift: Some(0.0),
            roughness: Some(0.0),
            ..Default::default()
        });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 24000];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        out
    };
    let s0 = render(0.0);
    let s1 = render(1.0);
    let tilt0 = band_db(&s0, 48000.0, 2500.0, 6000.0) - band_db(&s0, 48000.0, 100.0, 400.0);
    let tilt1 = band_db(&s1, 48000.0, 2500.0, 6000.0) - band_db(&s1, 48000.0, 100.0, 400.0);
    let lift = tilt1 - tilt0;
    println!("Head baffle (R=8.5 cm, g 0.0 -> 1.0): HF/LF tilt {tilt0:+.2} -> {tilt1:+.2} dB (lift {lift:+.2} dB)");
    assert!(
        (3.0..=6.5).contains(&lift),
        "spherical head baffle (g=1.0) should lift 2.5-6 kHz vs 100-400 Hz by +3..+6.5 dB, got {lift:+.2} dB"
    );
}

#[test]
fn lip_inertance_end_correction_shifts_upper_formants() {
    let peaks_for = |lr_scale: f64| -> Vec<f64> {
        let rx = RadiationExtConfig { lip_inertance_scale: lr_scale, ..Default::default() };
        let mut air = HumanAirway::new_with_config(96000.0, BodyName::Female.body(), AirwayExtensions { radiation_ext: Some(rx), ..Default::default() });
        air.apply(&NEUTRAL, 0.0);
        let freqs: Vec<f64> = (0..550).map(|i| 100.0 + 10.0 * i as f64).collect();
        let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), &freqs, &[air.glottis_port]);
        find_peaks(&freqs, &tf.mag, 150.0).into_iter().map(|p| p.freq).collect()
    };
    let p_lo = peaks_for(0.65);
    let p_hi = peaks_for(1.50);
    println!("lip_inertance_scale 1.50 -> 0.65: F1-4 {:?} -> {:?}", &p_hi[..4.min(p_hi.len())], &p_lo[..4.min(p_lo.len())]);
    assert!(p_lo.len() >= 4 && p_hi.len() >= 4);
    // Smaller radiation inertance (shorter end-correction ΔL) raises F2, F3, F4
    assert!(p_lo[1] > p_hi[1] + 20.0, "lower Lr should raise F2 ({:.0} -> {:.0} Hz)", p_hi[1], p_lo[1]);
    assert!(p_lo[2] > p_hi[2] + 30.0, "lower Lr should raise F3 ({:.0} -> {:.0} Hz)", p_hi[2], p_lo[2]);
    assert!(p_lo[3] > p_hi[3] + 40.0, "lower Lr should raise F4 ({:.0} -> {:.0} Hz)", p_hi[3], p_lo[3]);
}

#[test]
fn nostril_delay_and_gain_interfere_physically_and_default_is_bit_exact() {
    // 1) Verify radiation_ext = None and default RadiationExtConfig are 100% bit-identical
    let run_plain = |rx: Option<RadiationExtConfig>| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, AirwayExtensions { radiation_ext: rx, ..Default::default() });
        v.set_source(&SourcePatch::f0(350.0));
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 4800];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        out
    };
    let a = run_plain(None);
    let b = run_plain(Some(RadiationExtConfig::default()));
    assert_eq!(a.iter().zip(&b).position(|(x, y)| x.to_bits() != y.to_bits()), None, "default RadiationExtConfig must be bit-identical to None");

    // 2) Open velum (nasalized vowel): nostril delay + gain creates measurable high-frequency path interference
    let run_nasal = |delay_cm: f64, gain: f64| -> Vec<f32> {
        let rx = RadiationExtConfig {
            baffle_strength: 0.5,
            nostril_delay_cm: delay_cm,
            nostril_gain: gain,
            ..Default::default()
        };
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, AirwayExtensions { radiation_ext: Some(rx), ..Default::default() });
        v.set_source(&SourcePatch { f0: Some(300.0), pressure: Some(9.0), drift: Some(0.0), roughness: Some(0.0), ..Default::default() });
        v.set_resonance_bias(ResonanceBias { velum: 0.45, ..Default::default() });
        v.set_gate(1.0);
        let mut out = vec![0.0f32; 16384];
        for ch in out.chunks_mut(128) {
            v.render(ch);
        }
        assert!(out.iter().all(|x| x.is_finite()));
        assert_eq!(v.denormal_states(), 0);
        out
    };
    let s_nodelay = run_nasal(0.0, 1.0);
    let s_delayed = run_nasal(3.5, 1.6);
    let diff_hf = (band_db(&s_delayed, 48000.0, 2500.0, 6500.0) - band_db(&s_nodelay, 48000.0, 2500.0, 6500.0)).abs();
    println!("Nasalized vowel nostril delay/gain 2.5-6.5 kHz delta: {diff_hf:.2} dB");
    assert!(diff_hf > 0.4, "nostril delay + gain should create measurable HF path interference (got {diff_hf:.2} dB)");
}

#[test]
fn radiation_ext_with_all_6_extensions_holds_across_rates_extremes_and_block_sizes() {
    let corners = [
        RadiationExtConfig {
            lip_inertance_scale: 0.55,
            lip_resistance_scale: 0.50,
            head_radius_cm: 5.5,
            baffle_strength: 1.0,
            nostril_delay_cm: 4.5,
            nostril_gain: 2.0,
        },
        RadiationExtConfig {
            lip_inertance_scale: 1.60,
            lip_resistance_scale: 2.00,
            head_radius_cm: 12.0,
            baffle_strength: 1.0,
            nostril_delay_cm: 0.0,
            nostril_gain: 0.20,
        },
        RadiationExtConfig {
            lip_inertance_scale: 0.85,
            lip_resistance_scale: 1.15,
            head_radius_cm: 8.2,
            baffle_strength: 0.70,
            nostril_delay_cm: 2.0,
            nostril_gain: 0.75,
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
        radiation_ext: None,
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

    for body_name in [BodyName::Female, BodyName::Child] {
        for rx in corners {
            for fs_out in [16000.0, 48000.0, 96000.0] {
                let mut v = HumanVoice::new_with_config(
                    fs_out,
                    body_name.body(),
                    oversample_for(fs_out),
                    AirwayExtensions { radiation_ext: Some(rx), ..base_ext },
                );
                v.set_source(&SourcePatch { f0: Some(430.0), pressure: Some(11.0), ..Default::default() });
                v.set_resonance_bias(ResonanceBias { velum: 0.25, ..Default::default() });
                v.set_glottis_ext(gext);
                v.set_gate(1.0);
                let mut out = vec![0.0f32; (fs_out * 0.20) as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} rx={rx:?} produced NaN");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    // Block-size independence with ALL 6 extensions active simultaneously
    let ext_all = AirwayExtensions { radiation_ext: Some(corners[2]), ..base_ext };
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, ext_all);
        v.set_source(&SourcePatch { f0: Some(430.0), pressure: Some(11.0), ..Default::default() });
        v.set_resonance_bias(ResonanceBias { velum: 0.25, ..Default::default() });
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
        assert_eq!(diff, None, "radiation_ext block size {block} diverged at sample {diff:?}");
    }
}

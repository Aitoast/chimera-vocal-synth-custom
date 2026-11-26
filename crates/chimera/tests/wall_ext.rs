//! Regional wall impedance, skin radiation, and boundary-layer viscous-thermal damping tests
//! (Ishizaka, French & Flanagan 1975; Wakita & Fant 1978; Birkholz 2013 — Round 07).
use chimera::airway::frequency::{find_peaks, transfer_function};
use chimera::anatomy::human::{BodyName, NEUTRAL};
use chimera::math::log10;
use chimera::sources::glottis::GlottisExtConfig;
use chimera::voice::human_airway::{AirwayExtensions, HumanAirway, LarynxExtConfig, OralAnatomyConfig, PiriformConfig, WallExtConfig};
use chimera::voice::human_voice::{HumanVoice, SourcePatch, oversample_for};

fn formant_peaks_and_low_band(wx: Option<WallExtConfig>) -> (Vec<(f64, f64)>, f64) {
    let body = BodyName::Female.body();
    let mut air = HumanAirway::new_with_config(96000.0, body, AirwayExtensions { wall_ext: wx, ..Default::default() });
    air.apply(&NEUTRAL, 0.0);
    let freqs: Vec<f64> = (0..500).map(|i| 100.0 + 10.0 * i as f64).collect();
    let tf = transfer_function(&air.net.linear_elements(), air.pharynx.first_node(), &freqs, &[air.glottis_port]);
    let peaks: Vec<(f64, f64)> = find_peaks(&freqs, &tf.mag, 150.0).into_iter().map(|p| (p.freq, p.bw)).collect();
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for (&f, &m) in freqs.iter().zip(&tf.mag) {
        if (300.0..=1000.0).contains(&f) {
            sum += 20.0 * log10(m.max(1e-12));
            cnt += 1;
        }
    }
    (peaks, sum / cnt.max(1) as f64)
}

#[test]
fn regional_wall_impedance_and_viscous_damping_control_bandwidths_and_low_band() {
    let (pk_base, low_base) = formant_peaks_and_low_band(None);
    let (pk_damped, low_damped) = formant_peaks_and_low_band(Some(WallExtConfig {
        pharynx_mass_scale: 0.55,
        pharynx_res_scale: 2.80,
        pharynx_skin_rad: 0.05,
        oral_stiff_scale: 4.0,
        viscous_scale: 2.40,
        viscous_omega_hz: 2000.0,
        ..Default::default()
    }));
    let (pk_rigid, low_rigid) = formant_peaks_and_low_band(Some(WallExtConfig {
        pharynx_mass_scale: 2.20,
        pharynx_res_scale: 0.45,
        oral_stiff_scale: 5.0,
        viscous_scale: 0.45,
        viscous_omega_hz: 400.0,
        ..Default::default()
    }));

    println!("base   F1-3 (freq,bw): {:?} | 300-1k={low_base:.2} dB", &pk_base[..3.min(pk_base.len())]);
    println!("damped F1-3 (freq,bw): {:?} | 300-1k={low_damped:.2} dB", &pk_damped[..3.min(pk_damped.len())]);
    println!("rigid  F1-3 (freq,bw): {:?} | 300-1k={low_rigid:.2} dB", &pk_rigid[..3.min(pk_rigid.len())]);

    assert!(pk_base.len() >= 3 && pk_damped.len() >= 3 && pk_rigid.len() >= 3);
    // Damped wall + higher viscous-thermal loss widens B1-B3 and attenuates 300-1000 Hz peak energy
    assert!(
        pk_damped[0].1 > pk_base[0].1 + 25.0,
        "compliant/damped pharynx wall + viscosity should widen B1 ({:.1} -> {:.1} Hz)",
        pk_base[0].1,
        pk_damped[0].1
    );
    assert!(
        pk_damped[2].1 > pk_rigid[2].1 + 30.0,
        "higher viscous-thermal damping should substantially widen B3 ({:.1} -> {:.1} Hz)",
        pk_rigid[2].1,
        pk_damped[2].1
    );
    assert!(
        low_damped < low_base - 1.0,
        "pharynx wall loss + reduced skin rad should lower 300-1000 Hz excess ({low_base:.2} -> {low_damped:.2} dB)"
    );
}

#[test]
fn wall_ext_with_all_5_extensions_holds_across_rates_extremes_and_block_sizes() {
    let corners = [
        WallExtConfig {
            pharynx_mass_scale: 0.40,
            pharynx_res_scale: 0.35,
            pharynx_stiff_scale: 0.35,
            oral_mass_scale: 0.40,
            oral_res_scale: 0.35,
            oral_stiff_scale: 6.00,
            pharynx_skin_rad: 0.0,
            oral_skin_rad: 0.0,
            viscous_scale: 0.40,
            viscous_omega_hz: 300.0,
        },
        WallExtConfig {
            pharynx_mass_scale: 2.50,
            pharynx_res_scale: 3.50,
            pharynx_stiff_scale: 3.00,
            oral_mass_scale: 2.50,
            oral_res_scale: 3.50,
            oral_stiff_scale: 0.40,
            pharynx_skin_rad: 0.80,
            oral_skin_rad: 0.80,
            viscous_scale: 3.00,
            viscous_omega_hz: 3200.0,
        },
        WallExtConfig {
            pharynx_mass_scale: 0.65,
            pharynx_res_scale: 2.20,
            pharynx_stiff_scale: 0.85,
            oral_mass_scale: 1.30,
            oral_res_scale: 1.10,
            oral_stiff_scale: 3.50,
            pharynx_skin_rad: 0.12,
            oral_skin_rad: 0.18,
            viscous_scale: 1.65,
            viscous_omega_hz: 1600.0,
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
        wall_ext: None,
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

    for body_name in [BodyName::Male, BodyName::Female, BodyName::Child] {
        let body = body_name.body();
        for fs_out in [8000.0, 16000.0, 22050.0, 32000.0, 44100.0, 48000.0, 96000.0] {
            let os = oversample_for(fs_out);
            for wx in corners {
                let mut air = HumanAirway::new_with_config(
                    fs_out * os as f64,
                    body,
                    AirwayExtensions { wall_ext: Some(wx), ..base_ext },
                );
                air.apply(&NEUTRAL, 0.0);
                let cfl = air.net.check_cfl();
                assert!(cfl <= 0.971, "{body_name:?} fs_out={fs_out} os={os} wx={wx:?}: CFL {cfl:.3}");
            }
        }
    }

    // Time-domain multi-rate stability with ALL 5 extensions active simultaneously
    for body_name in [BodyName::Female, BodyName::Child] {
        for wx in corners {
            for fs_out in [16000.0, 48000.0] {
                let mut v = HumanVoice::new_with_config(
                    fs_out,
                    body_name.body(),
                    oversample_for(fs_out),
                    AirwayExtensions { wall_ext: Some(wx), ..base_ext },
                );
                v.set_source(&SourcePatch { f0: Some(430.0), pressure: Some(11.0), ..Default::default() });
                v.set_glottis_ext(gext);
                v.set_gate(1.0);
                let mut out = vec![0.0f32; (fs_out * 0.25) as usize];
                for ch in out.chunks_mut(128) {
                    v.render(ch);
                }
                assert!(out.iter().all(|x| x.is_finite()), "{body_name:?} fs={fs_out} wx={wx:?} produced NaN");
                assert_eq!(v.denormal_states(), 0, "{body_name:?} fs={fs_out} left denormals");
            }
        }
    }

    // Block-size independence with ALL 5 extensions active simultaneously
    let ext_all = AirwayExtensions { wall_ext: Some(corners[2]), ..base_ext };
    let run = |block: usize| -> Vec<f32> {
        let mut v = HumanVoice::new_with_config(48000.0, BodyName::Female.body(), 2, ext_all);
        v.set_source(&SourcePatch { f0: Some(430.0), pressure: Some(11.0), ..Default::default() });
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
        assert_eq!(diff, None, "wall_ext block size {block} diverged at sample {diff:?}");
    }
}

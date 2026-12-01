#!/usr/bin/env python3
"""
CHIMERA Physical Voice Cloning & Auto-Tuning Pipeline v3 (tune_voice.py)
------------------------------------------------------------------------
Given ANY clean human vocal sample (WAV/MP3/FLAC), automatically:
  1. Analyzes pitch (pYIN C2-C7), LPC formants (F1-F3), VTL, spectral band tilt,
     jitter/shimmer, flatness, and vibrato.
  2. Extracts 4-6 clean steady-vowel probes spanning the speaker's F0 range & vowel space,
     auto-classifying each probe into CHIMERA IPA vowels via VTL-normalized (F1, F2).
  3. Runs a closed-loop physical-engine auto-fitter against `chimera.exe render notes`
     across ALL 7 physical extensions (`piriform`, `larynx_ext`, `glottis_ext`,
     `oral_anatomy`, `wall_ext`, `radiation_ext`, `nasal_ext`) plus `body`/`resonance`/
     `glottis`/`source` using our 4-domain acoustic loss (MCD, MR-STFT, 5-band LTAS,
     LPC F1-F3/B1-B3, 3-5.5 kHz anti-formants, Iseli-Alwan glottal tilt, HNR/CPP,
     pitch-sync waveform correlation).
  4. Saves diagnostic comparison artifacts (`compare.png`, `metrics.json`,
     `target_probes.wav`, `synth_probes.wav`, `fitted_preset.json`) under gitignored
     `out/voice_match/auto_fit/<stem>/`.
  5. Outputs a 100% Web-UI & `auto_show.py` compatible preset JSON containing both
     legacy UI dials AND all 7 fitted physical extension blocks.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.optimize import minimize
from scipy.signal import find_peaks, lfilter, resample_poly, savgol_filter

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAS_MPL = True
except Exception:
    HAS_MPL = False


# =============================================================================
# 1. Constants & Reference Tables
# =============================================================================

BANDS = [
    ("80_300", 80.0, 300.0),
    ("300_1000", 300.0, 1000.0),
    ("1000_2500", 1000.0, 2500.0),
    ("2500_4500", 2500.0, 4500.0),
    ("4500_8000", 4500.0, 8000.0),
]

# Adult-female reference (F1, F2) centroids (Hz) for CHIMERA IPA vowel symbols
VOWEL_REF_F1F2: Dict[str, Tuple[float, float]] = {
    "i": (310.0, 2790.0),
    "e": (430.0, 2480.0),
    "ɛ": (610.0, 2330.0),
    "æ": (860.0, 2050.0),
    "a": (820.0, 1450.0),
    "ɑ": (850.0, 1220.0),
    "ɔ": (590.0, 920.0),
    "o": (460.0, 910.0),
    "u": (370.0, 950.0),
    "ʌ": (660.0, 1400.0),
}

PHYSICAL_EXT_KEYS = (
    "piriform",
    "larynx_ext",
    "glottis_ext",
    "oral_anatomy",
    "wall_ext",
    "radiation_ext",
    "nasal_ext",
    "register_ext",
    "tongue_ext",
    "artic_cal",
    "aero_loss",
    "tract_profile",
    "mucosal_wave",
)

_MEL_FB_CACHE: Dict[Tuple[int, int, int], np.ndarray] = {}


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(max(20.0, hz) / 440.0)


def safe_slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return s[:48] if s else f"voice_{int(time.time())}"


def find_chimera_exe(repo_root: Path) -> Optional[Path]:
    for c in [
        repo_root / "target" / "release" / "chimera.exe",
        repo_root / "target" / "release" / "chimera",
    ]:
        if c.exists():
            return c
    return None


def _mel_fb(sr: int, n_fft: int, n_mels: int = 64) -> np.ndarray:
    key = (sr, n_fft, n_mels)
    if key not in _MEL_FB_CACHE:
        _MEL_FB_CACHE[key] = librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=60.0, fmax=min(10000.0, sr * 0.48)
        )
    return _MEL_FB_CACHE[key]


def rms_normalize(x: np.ndarray, target_rms: float = 0.15) -> np.ndarray:
    r = float(np.sqrt(np.mean(x * x) + 1e-12))
    return (x * (target_rms / r)).astype(np.float64)


def fast_ds(y: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return y.astype(np.float64)
    if sr % target_sr == 0:
        return resample_poly(y, 1, sr // target_sr).astype(np.float64)
    g = math.gcd(sr, target_sr)
    return resample_poly(y, target_sr // g, sr // g).astype(np.float64)


def load_audio_48k(audio_path: Path, max_sec: float = 45.0) -> Tuple[np.ndarray, int]:
    """Load WAV/MP3/FLAC mono at 48 kHz (up to max_sec)."""
    try:
        info = sf.info(str(audio_path))
        frames = int(max_sec * info.samplerate) if max_sec > 0 else -1
        y, sr = sf.read(str(audio_path), frames=frames, always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        y = y.astype(np.float64)
        if sr != 48000:
            y = fast_ds(y, sr, 48000)
        return y, 48000
    except Exception:
        y, _ = librosa.load(str(audio_path), sr=48000, mono=True, duration=max_sec if max_sec > 0 else None)
        return y.astype(np.float64), 48000


# =============================================================================
# 2. 4-Domain Acoustic Analyzer (Consistent with CHIMERA Voice Match Suite)
# =============================================================================

def compute_ltas_curve(y: np.ndarray, sr: int, n_fft: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    n_fft_use = min(n_fft, max(512, 1 << (len(y) - 1).bit_length()))
    S = np.abs(librosa.stft(y.astype(np.float64), n_fft=n_fft_use, hop_length=n_fft_use // 4)) ** 2
    psd = np.mean(S, axis=1) + 1e-16
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft_use)
    mask = (freqs >= 80.0) & (freqs <= 8000.0)
    ref = float(np.mean(psd[mask])) + 1e-16
    return freqs, 10.0 * np.log10(psd / ref)


def compute_ltas_bands(freqs: np.ndarray, ltas_db: np.ndarray) -> Dict[str, float]:
    lin = 10.0 ** (ltas_db / 10.0)
    out: Dict[str, float] = {}
    for name, f0, f1 in BANDS:
        m = (freqs >= f0) & (freqs < f1)
        out[name] = float(10.0 * np.log10(np.mean(lin[m]) + 1e-12)) if np.any(m) else -60.0
    return out


def compute_mcep_24k(y24_norm: np.ndarray) -> np.ndarray:
    S = np.abs(librosa.stft(y24_norm, n_fft=1024, hop_length=256)) ** 2
    n_mels = 64
    fb = _mel_fb(24000, 1024, n_mels)
    mel = fb @ S
    log_amp = 0.5 * np.log(np.maximum(mel, 1e-10))
    c = dct(log_amp, type=2, axis=0) / (2.0 * n_mels)
    return c[1:17, :] * math.sqrt(2.0 * n_mels) / math.sqrt(16.0)


def compute_mr_stft_spectra_24k(y24_norm: np.ndarray) -> List[np.ndarray]:
    specs = []
    for n_fft in (256, 512, 1024, 2048):
        if len(y24_norm) < n_fft:
            y_pad = np.pad(y24_norm, (0, n_fft - len(y24_norm)))
        else:
            y_pad = y24_norm
        S = np.abs(librosa.stft(y_pad, n_fft=n_fft, hop_length=n_fft // 4)) + 1e-7
        specs.append(np.mean(S, axis=1))
    return specs


def estimate_formants_lpc_12k(y12: np.ndarray, f0_hint: float) -> Dict[str, List[float]]:
    sr_lpc = 12000
    if len(y12) < 400:
        return {"F": [550.0, 1650.0, 2750.0, 3800.0, 4800.0], "B": [80.0, 120.0, 180.0]}
    yp = np.append(y12[0], y12[1:] - 0.97 * y12[:-1])
    win = int(0.032 * sr_lpc)
    hop = win
    ham = np.hamming(win)
    all_f: List[List[float]] = []
    all_b: List[List[float]] = []
    f_lo_cut = max(180.0, min(300.0, f0_hint * 0.75))
    for p in range(0, max(1, len(yp) - win), hop):
        fr = yp[p : p + win] * ham
        if np.max(np.abs(fr)) < 1e-4:
            continue
        try:
            a = librosa.lpc(fr, order=14)
            roots = np.roots(a)
            roots = roots[np.imag(roots) > 0.005]
            freqs = np.arctan2(np.imag(roots), np.real(roots)) * (sr_lpc / (2.0 * np.pi))
            bws = -0.5 * (sr_lpc / (2.0 * np.pi)) * np.log(np.abs(roots) + 1e-12)
            pairs = sorted(
                [(float(f), float(b)) for f, b in zip(freqs, bws) if f_lo_cut < f < 5600.0 and 20.0 < b < 800.0]
            )
            if len(pairs) >= 3:
                f_row = [pairs[i][0] if i < len(pairs) else float("nan") for i in range(5)]
                b_row = [pairs[i][1] if i < len(pairs) else float("nan") for i in range(3)]
                all_f.append(f_row)
                all_b.append(b_row)
        except Exception:
            continue
    if not all_f:
        return {"F": [550.0, 1650.0, 2750.0, 3800.0, 4800.0], "B": [80.0, 120.0, 180.0]}
    f_arr = np.array(all_f, dtype=np.float64)
    b_arr = np.array(all_b, dtype=np.float64)
    f_med = [float(np.nanmedian(f_arr[:, i])) if np.any(~np.isnan(f_arr[:, i])) else 0.0 for i in range(5)]
    b_med = [float(np.nanmedian(b_arr[:, i])) if np.any(~np.isnan(b_arr[:, i])) else 0.0 for i in range(3)]
    return {"F": f_med, "B": b_med}


def _harmonic_envelope_db(freqs: np.ndarray, mag_db: np.ndarray, f0: float) -> Tuple[np.ndarray, np.ndarray]:
    grid = np.linspace(2400.0, 6000.0, 181)
    h_freqs, h_vals = [], []
    n_max = int(min(6200.0, freqs[-1] - 50.0) // max(60.0, f0))
    for k in range(max(1, int(2200.0 // max(60.0, f0))), n_max + 1):
        fk = k * f0
        win = max(35.0, 0.22 * f0)
        m = (freqs >= fk - win) & (freqs <= fk + win)
        if np.any(m):
            h_freqs.append(fk)
            h_vals.append(float(np.max(mag_db[m])))
    if len(h_freqs) < 4:
        env = np.interp(grid, freqs, mag_db)
    else:
        env = np.interp(grid, np.array(h_freqs), np.array(h_vals))
    if len(env) >= 11:
        env = savgol_filter(env, 11, 2)
    env = env - float(np.mean(env))
    return grid, env


def analyze_antiformant(y_norm: np.ndarray, sr: int, f0_hint: float) -> Dict[str, Any]:
    n_fft = min(4096, max(1024, 1 << (len(y_norm) - 1).bit_length()))
    S = np.abs(librosa.stft(y_norm, n_fft=n_fft, hop_length=n_fft // 4)) ** 2
    psd_db = 10.0 * np.log10(np.mean(S, axis=1) + 1e-16)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    grid, env = _harmonic_envelope_db(freqs, psd_db, f0_hint)
    zone = (grid >= 3000.0) & (grid <= 5500.0)
    z_freqs = grid[zone]
    z_env = env[zone]
    dips_idx, _ = find_peaks(-z_env, prominence=1.5, distance=10)
    if len(dips_idx) == 0:
        min_i = int(np.argmin(z_env))
        dip_freq = float(z_freqs[min_i])
        dip_depth = float(np.max(z_env) - z_env[min_i])
    else:
        best_i = dips_idx[int(np.argmin(z_env[dips_idx]))]
        dip_freq = float(z_freqs[best_i])
        left_pk = float(np.max(z_env[: max(1, best_i)]))
        right_pk = float(np.max(z_env[min(len(z_env) - 1, best_i + 1) :]))
        dip_depth = float(0.5 * (left_pk + right_pk) - z_env[best_i])
    return {"grid": grid, "env": env, "dip_freq_hz": dip_freq, "dip_depth_db": max(0.0, dip_depth)}


def _iseli_formant_correction_db(f_hz: float, fm_hz: float, bm_hz: float, sr: float) -> float:
    if fm_hz <= 0.0 or bm_hz <= 0.0:
        return 0.0
    r = math.exp(-math.pi * bm_hz / sr)
    w = 2.0 * math.pi * f_hz / sr
    wm = 2.0 * math.pi * fm_hz / sr
    num = (1.0 - 2.0 * r * math.cos(wm) + r * r) ** 2
    d1 = 1.0 - 2.0 * r * math.cos(w - wm) + r * r
    d2 = 1.0 - 2.0 * r * math.cos(w + wm) + r * r
    return -10.0 * math.log10(max(1e-12, num / max(1e-12, d1 * d2)))


def _measure_glottal_source(
    y_norm: np.ndarray, y12: np.ndarray, sr: int, f0_hint: float, formants: Dict[str, List[float]]
) -> Dict[str, float]:
    n_fft = min(4096, max(1024, 1 << (len(y_norm) - 1).bit_length()))
    S = np.abs(librosa.stft(y_norm, n_fft=n_fft, hop_length=n_fft // 4)) ** 2
    psd = np.mean(S, axis=1) + 1e-16
    psd_db = 10.0 * np.log10(psd)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    def peak_near(target_f: float, bw: float) -> float:
        m = (freqs >= max(40.0, target_f - bw)) & (freqs <= min(freqs[-1], target_f + bw))
        return float(np.max(psd_db[m])) if np.any(m) else -80.0

    f0 = max(60.0, f0_hint)
    h1 = peak_near(f0, max(25.0, 0.20 * f0))
    h2 = peak_near(2.0 * f0, max(35.0, 0.22 * f0))
    F = formants["F"]
    B = formants["B"]
    f1 = F[0] if F[0] > 150.0 else 600.0
    f2 = F[1] if F[1] > 600.0 else 1600.0
    f3 = F[2] if F[2] > 1600.0 else 2800.0
    b1 = B[0] if B[0] > 15.0 else 90.0
    b2 = B[1] if B[1] > 15.0 else 120.0
    b3 = B[2] if B[2] > 15.0 else 180.0

    a1 = peak_near(f1, max(120.0, 0.55 * f0))
    a3 = peak_near(f3, max(220.0, 0.85 * f0))

    corr_h1 = _iseli_formant_correction_db(f0, f1, b1, sr) + _iseli_formant_correction_db(f0, f2, b2, sr)
    corr_h2 = _iseli_formant_correction_db(2.0 * f0, f1, b1, sr) + _iseli_formant_correction_db(2.0 * f0, f2, b2, sr)
    corr_a1 = _iseli_formant_correction_db(f1, f1, b1, sr) + _iseli_formant_correction_db(f1, f2, b2, sr)
    corr_a3 = (
        _iseli_formant_correction_db(f3, f1, b1, sr)
        + _iseli_formant_correction_db(f3, f2, b2, sr)
        + _iseli_formant_correction_db(f3, f3, b3, sr)
    )

    h1_h2_star = (h1 - corr_h1) - (h2 - corr_h2)
    h1_a1_star = (h1 - corr_h1) - (a1 - corr_a1)
    h1_a3_star = (h1 - corr_h1) - (a3 - corr_a3)

    # HNR via autocorrelation peak around 1/f0
    n_ac = min(len(y_norm), int(0.18 * sr))
    yc = y_norm[:n_ac] - np.mean(y_norm[:n_ac])
    ac = np.correlate(yc, yc, mode="full")[n_ac - 1 :]
    ac0 = float(ac[0]) + 1e-12
    lag_lo = max(12, int(sr / (f0 * 1.25)))
    lag_hi = min(len(ac) - 1, int(sr / max(50.0, f0 * 0.75)))
    r_max = float(np.max(ac[lag_lo : lag_hi + 1]) / ac0) if lag_hi > lag_lo else 0.5
    r_max = clamp(r_max, 0.01, 0.999)
    hnr_db = 10.0 * math.log10(r_max / (1.0 - r_max))

    # CPP (Cepstral Peak Prominence)
    n_cpp = min(len(y12), 2048)
    win_c = y12[:n_cpp] * np.hanning(n_cpp)
    log_mag = np.log(np.abs(np.fft.rfft(win_c, n=2048)) + 1e-10)
    ceps = np.abs(np.fft.irfft(log_mag))
    q_lo = max(12, int(12000.0 / (f0 * 1.35)))
    q_hi = min(len(ceps) // 2, int(12000.0 / max(50.0, f0 * 0.65)))
    if q_hi > q_lo + 4:
        q_axis = np.arange(q_lo, q_hi, dtype=np.float64)
        q_db = 20.0 * np.log10(ceps[q_lo:q_hi] + 1e-12)
        p_idx = int(np.argmax(q_db))
        slope, intercept = np.polyfit(q_axis, q_db, 1)
        cpp_db = float(q_db[p_idx] - (slope * q_axis[p_idx] + intercept))
    else:
        cpp_db = 12.0

    return {
        "H1_H2_star_db": float(h1_h2_star),
        "H1_A1_star_db": float(h1_a1_star),
        "H1_A3_star_db": float(h1_a3_star),
        "HNR_db": float(hnr_db),
        "CPP_db": float(cpp_db),
    }


def _extract_pitch_sync_3cycles(y_norm: np.ndarray, sr: int, f0_hint: float) -> np.ndarray:
    period = max(24, int(round(sr / max(60.0, f0_hint))))
    length = 3 * period
    mid = len(y_norm) // 2
    s0 = max(0, mid - length // 2)
    seg = y_norm[s0 : s0 + length]
    if len(seg) < length:
        seg = np.pad(seg, (0, length - len(seg)))
    # Anchor start at maximum positive peak in the first period
    pk = int(np.argmax(seg[:period]))
    seg = np.roll(seg, -pk)
    x_old = np.linspace(0.0, 1.0, len(seg))
    x_new = np.linspace(0.0, 1.0, 360)
    w = np.interp(x_new, x_old, seg)
    w = w - np.mean(w)
    return w / (np.std(w) + 1e-12)


def _best_circular_waveform_corr(w_ref: np.ndarray, w_syn: np.ndarray) -> Tuple[float, np.ndarray]:
    n = len(w_ref)
    cc = np.fft.irfft(np.fft.rfft(w_ref) * np.conj(np.fft.rfft(w_syn)), n=n) / n
    best_pos = int(np.argmax(cc))
    best_neg = int(np.argmax(-cc))
    if cc[best_pos] >= -cc[best_neg]:
        return float(cc[best_pos]), np.roll(w_syn, best_pos)
    return float(-cc[best_neg]), -np.roll(w_syn, best_neg)


def analyze_segment(y: np.ndarray, sr: int, f0_hint: float) -> Dict[str, Any]:
    y_norm = rms_normalize(y)
    y24 = fast_ds(y_norm, sr, 24000)
    y12 = fast_ds(y24, 24000, 12000)
    ltas_f, ltas_db = compute_ltas_curve(y_norm, sr)
    ltas_bands = compute_ltas_bands(ltas_f, ltas_db)
    mcep = compute_mcep_24k(y24)
    mr_specs = compute_mr_stft_spectra_24k(y24)
    formants = estimate_formants_lpc_12k(y12, f0_hint)
    af = analyze_antiformant(y_norm, sr, f0_hint)
    glottal = _measure_glottal_source(y_norm, y12, sr, f0_hint, formants)
    w3 = _extract_pitch_sync_3cycles(y_norm, sr, f0_hint)
    # Envelope (10 ms RMS)
    hop_e = max(1, int(0.010 * sr))
    env = librosa.feature.rms(y=y_norm, frame_length=hop_e * 2, hop_length=hop_e)[0]
    env = (env - np.mean(env)) / (np.std(env) + 1e-12)
    return {
        "ltas_f": ltas_f,
        "ltas_db": ltas_db,
        "ltas_bands": ltas_bands,
        "mcep": mcep,
        "mr_specs": mr_specs,
        "formants": formants,
        "af": af,
        "glottal": glottal,
        "w3": w3,
        "env": env,
    }


def compare_analyzed_pair(ref: Dict[str, Any], syn: Dict[str, Any]) -> Dict[str, Any]:
    # 1. MCD (dB)
    rm = np.mean(ref["mcep"], axis=1)
    sm = np.mean(syn["mcep"], axis=1)
    mcd_db = float((10.0 * math.sqrt(2.0) / math.log(10.0)) * np.linalg.norm(rm - sm))

    # 2. MR-STFT Loss
    stft_terms = []
    for sr_spec, ss_spec in zip(ref["mr_specs"], syn["mr_specs"]):
        n = min(len(sr_spec), len(ss_spec))
        a, b = sr_spec[:n], ss_spec[:n]
        sc = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-8))
        lm = float(np.mean(np.abs(np.log(a + 1e-7) - np.log(b + 1e-7))))
        stft_terms.append(0.5 * (sc + lm))
    mr_stft = float(np.mean(stft_terms))

    # 3. LTAS 5-band MAE & signed err
    signed_ltas = {k: float(syn["ltas_bands"][k] - ref["ltas_bands"][k]) for k, _, _ in BANDS}
    ltas_mae = float(np.mean([abs(v) for v in signed_ltas.values()]))

    # 4. Formants F1-F3 % err & B1-B3 MAE
    f_errs = []
    for i in range(3):
        rf, sf_val = ref["formants"]["F"][i], syn["formants"]["F"][i]
        if rf > 100.0 and sf_val > 100.0:
            f_errs.append(abs(sf_val - rf) / rf * 100.0)
    f123_err = float(np.mean(f_errs)) if f_errs else 25.0
    b_errs = [abs(syn["formants"]["B"][i] - ref["formants"]["B"][i]) for i in range(3)]
    bw123_mae = float(np.mean(b_errs))

    # 5. Anti-Formant (3.0-5.5 kHz)
    af_env_mae = float(np.mean(np.abs(syn["af"]["env"] - ref["af"]["env"])))
    af_freq_err = abs(syn["af"]["dip_freq_hz"] - ref["af"]["dip_freq_hz"])
    af_depth_err = abs(syn["af"]["dip_depth_db"] - ref["af"]["dip_depth_db"])
    af_score = af_env_mae + 0.0012 * af_freq_err + 0.10 * af_depth_err

    # 6. Glottal source
    h1h2_err = abs(syn["glottal"]["H1_H2_star_db"] - ref["glottal"]["H1_H2_star_db"])
    h1a1_err = abs(syn["glottal"]["H1_A1_star_db"] - ref["glottal"]["H1_A1_star_db"])
    h1a3_err = abs(syn["glottal"]["H1_A3_star_db"] - ref["glottal"]["H1_A3_star_db"])
    glot_tilt_mae = float((h1h2_err + h1a1_err + h1a3_err) / 3.0)
    hnr_err = abs(syn["glottal"]["HNR_db"] - ref["glottal"]["HNR_db"])
    cpp_err = abs(syn["glottal"]["CPP_db"] - ref["glottal"]["CPP_db"])

    # 7. Waveform & envelope correlation
    wcorr, w_syn_aligned = _best_circular_waveform_corr(ref["w3"], syn["w3"])
    n_e = min(len(ref["env"]), len(syn["env"]))
    ecorr = float(np.dot(ref["env"][:n_e], syn["env"][:n_e]) / max(1, n_e))

    composite = (
        1.00 * mcd_db
        + 4.50 * mr_stft
        + 0.70 * ltas_mae
        + 0.18 * f123_err
        + 0.35 * af_score
        + 0.16 * glot_tilt_mae
        + 0.15 * hnr_err
        + 0.15 * cpp_err
        + 3.00 * (1.0 - max(0.0, wcorr))
    )

    return {
        "composite_loss": float(composite),
        "mcd_db": mcd_db,
        "mr_stft_loss": mr_stft,
        "ltas_band_mae_db": ltas_mae,
        "ltas_band_signed_err_db": signed_ltas,
        "formant_f123_pct_err": f123_err,
        "bw123_mae_hz": bw123_mae,
        "antiformant_score": af_score,
        "antiformant_env_mae_db": af_env_mae,
        "glottal_tilt_mae_db": glot_tilt_mae,
        "hnr_err_db": hnr_err,
        "cpp_err_db": cpp_err,
        "wave_corr": wcorr,
        "env_corr": ecorr,
        "_plot": {
            "ltas_freqs": ref["ltas_f"],
            "ref_ltas": ref["ltas_db"],
            "syn_ltas": syn["ltas_db"],
            "env_grid": ref["af"]["grid"],
            "ref_env": ref["af"]["env"],
            "syn_env": syn["af"]["env"],
            "w_ref": ref["w3"],
            "w_syn": w_syn_aligned,
        },
    }


def save_diagnostic_plot(
    out_png: Path,
    title: str,
    y_ref: np.ndarray,
    y_syn: np.ndarray,
    sr: int,
    rep_plot: Dict[str, Any],
    summary: Dict[str, Any],
) -> None:
    if not HAS_MPL:
        return
    try:
        plt.rcParams["font.sans-serif"] = ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=130)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # 1. Spectrogram comparison
    ax = axes[0, 0]
    S_ref = librosa.amplitude_to_db(np.abs(librosa.stft(y_ref, n_fft=1024, hop_length=256)), ref=np.max)
    S_syn = librosa.amplitude_to_db(np.abs(librosa.stft(y_syn, n_fft=1024, hop_length=256)), ref=np.max)
    k_max = int(8000.0 / (sr / 1024.0))
    n_t = min(S_ref.shape[1], S_syn.shape[1])
    stacked = np.vstack([S_syn[:k_max, :n_t], S_ref[:k_max, :n_t]])
    ax.imshow(stacked, origin="lower", aspect="auto", cmap="magma", vmin=-70, vmax=0)
    ax.axhline(k_max, color="cyan", lw=0.8, ls="--")
    ax.set_title("Spectrogram (Top: Target | Bottom: CHIMERA, 0-8 kHz)")
    ax.set_xlabel("Frame")
    ax.set_ylabel("Bin (0-8 kHz each)")

    # 2. LTAS Overlay
    ax = axes[0, 1]
    f = rep_plot["ltas_freqs"]
    m = (f >= 80.0) & (f <= 8000.0)
    ax.plot(f[m], rep_plot["ref_ltas"][m], label="Target", lw=1.6)
    ax.plot(f[m], rep_plot["syn_ltas"][m], label="CHIMERA Auto-Fit", lw=1.4, alpha=0.9)
    for b in (300, 1000, 2500, 4500):
        ax.axvline(b, color="gray", ls=":", lw=0.8, alpha=0.6)
    ax.set_xlim(80, 8000)
    ax.set_ylim(-50, 20)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    ax.set_title(
        f"LTAS | MCD={summary['mcd_db']:.2f} dB, STFT={summary['mr_stft_loss']:.3f}, Loss={summary['composite_loss']:.2f}"
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative Power (dB)")

    # 3. High-Band Formant / Anti-Formant (2.4-6 kHz)
    ax = axes[1, 0]
    ax.plot(rep_plot["env_grid"], rep_plot["ref_env"], label="Target Env", lw=1.7)
    ax.plot(rep_plot["env_grid"], rep_plot["syn_env"], label="CHIMERA Env", lw=1.5)
    ax.axvspan(3000, 5500, color="gold", alpha=0.14, label="Anti-Formant Zone (3-5.5k)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title(
        f"High-Band Env | AF-MAE={summary['antiformant_env_mae_db']:.2f} dB, F1-3={summary['formant_f123_pct_err']:.1f}%"
    )
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Env (dB)")

    # 4. 3-Cycle Pitch-Synchronous Waveform
    ax = axes[1, 1]
    t_cyc = np.linspace(0.0, 3.0, len(rep_plot["w_ref"]))
    ax.plot(t_cyc, rep_plot["w_ref"], label="Target 3-Cycle", lw=1.5)
    ax.plot(t_cyc, rep_plot["w_syn"], label="CHIMERA 3-Cycle (Aligned)", lw=1.3, alpha=0.9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title(f"3-Cycle Waveform | Corr={summary['wave_corr']:.3f}, TiltErr={summary['glottal_tilt_mae_db']:.1f} dB")
    ax.set_xlabel("Glottal Cycles")
    ax.set_ylabel("RMS-Normalized Amp")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png))
    plt.close(fig)


# =============================================================================
# 3. Automatic Speaker Analysis & Steady-Vowel Probe Extractor
# =============================================================================

def estimate_lpc_formants_22k(y: np.ndarray, sr: int, valid_frames: np.ndarray, hop: int) -> Tuple[float, float, float]:
    sr_lpc = 10000
    y_ds = fast_ds(y, sr, sr_lpc)
    y_pe = np.append(y_ds[0], y_ds[1:] - 0.97 * y_ds[:-1])
    hop_ds = max(1, int(round(hop * sr_lpc / sr)))
    win = int(0.032 * sr_lpc)
    ham = np.hamming(win)

    f1s, f2s, f3s = [], [], []
    voiced_indices = np.where(valid_frames)[0]
    step = max(1, len(voiced_indices) // 60)

    for idx in voiced_indices[::step]:
        c = idx * hop_ds
        if c + win > len(y_pe):
            break
        frame = y_pe[c : c + win] * ham
        if np.max(np.abs(frame)) < 1e-4:
            continue
        try:
            a = librosa.lpc(frame, order=12)
            roots = np.roots(a)
            roots = roots[np.imag(roots) >= 0.01]
            freqs = np.arctan2(np.imag(roots), np.real(roots)) * (sr_lpc / (2.0 * np.pi))
            bws = -0.5 * (sr_lpc / (2.0 * np.pi)) * np.log(np.abs(roots) + 1e-12)
            formants = sorted(f for f, bw in zip(freqs, bws) if 220 < f < 4200 and bw < 500)
            if len(formants) >= 3:
                f1s.append(formants[0])
                f2s.append(formants[1])
                f3s.append(formants[2])
        except Exception:
            continue

    f1 = float(np.median(f1s)) if f1s else 550.0
    f2 = float(np.median(f2s)) if f2s else 1650.0
    f3 = float(np.median(f3s)) if f3s else 2750.0
    return f1, f2, f3


def classify_vowel_ipa(f1_hz: float, f2_hz: float, vtl_ratio: float) -> str:
    """Normalize speaker (F1, F2) to reference adult-female scale and map to nearest CHIMERA IPA vowel."""
    scale = clamp(vtl_ratio, 0.70, 1.35)
    nf1 = f1_hz / scale
    nf2 = f2_hz / scale
    best_v = "a"
    best_d = 1e9
    for ipa, (rf1, rf2) in VOWEL_REF_F1F2.items():
        # Log-frequency perceptual distance (F1 slightly more weighted for open/close height)
        d1 = math.log2(max(120.0, nf1) / rf1)
        d2 = math.log2(max(400.0, nf2) / rf2)
        d = 1.25 * (d1 * d1) + 1.00 * (d2 * d2)
        if d < best_d:
            best_d = d
            best_v = ipa
    return best_v


def extract_steady_vowel_probes(
    y48: np.ndarray,
    sr48: int,
    f0_22: np.ndarray,
    rms_22: np.ndarray,
    flatness_22: np.ndarray,
    valid_mask_22: np.ndarray,
    sr22: int,
    hop22: int,
    vtl_ratio: float,
    n_probes: int = 5,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
    """Automatically find `n_probes` steady voiced vowel windows spanning F0 & vowel diversity."""
    frame_dur = hop22 / float(sr22)
    win_dur_s = 0.26
    win_frames = max(8, int(round(win_dur_s / frame_dur)))

    # Fallback shorter window for very short clips
    candidates: List[Dict[str, Any]] = []
    for dur_try in (0.26, 0.20, 0.14):
        wf = max(6, int(round(dur_try / frame_dur)))
        stride = max(2, wf // 3)
        rms_med = float(np.median(rms_22[valid_mask_22]))
        cands_try = []
        for i0 in range(0, max(1, len(valid_mask_22) - wf), stride):
            i1 = i0 + wf
            if np.mean(valid_mask_22[i0:i1]) < 0.90:
                continue
            seg_f0 = f0_22[i0:i1]
            seg_f0 = seg_f0[~np.isnan(seg_f0)]
            if len(seg_f0) < wf * 0.8:
                continue
            seg_midi = librosa.hz_to_midi(seg_f0)
            pitch_std = float(np.std(seg_midi))
            pitch_span = float(np.max(seg_midi) - np.min(seg_midi))
            if pitch_std > 0.65 or pitch_span > 2.2:
                continue
            mean_rms = float(np.mean(rms_22[i0:i1]))
            if mean_rms < rms_med * 0.45:
                continue
            mean_flat = float(np.mean(flatness_22[i0:i1]))
            t0 = i0 * frame_dur
            t1 = t0 + dur_try
            s0 = int(round(t0 * sr48))
            s1 = min(len(y48), int(round(t1 * sr48)))
            if s1 - s0 < int(0.12 * sr48):
                continue
            seg48 = y48[s0:s1]
            f0_med = float(np.median(seg_f0))
            y12 = fast_ds(rms_normalize(seg48), sr48, 12000)
            fm = estimate_formants_lpc_12k(y12, f0_med)
            f1, f2, f3 = fm["F"][0], fm["F"][1], fm["F"][2]
            if f1 < 180.0 or f2 < 500.0:
                continue
            ipa = classify_vowel_ipa(f1, f2, vtl_ratio)
            # Clean steady quality score (higher is cleaner)
            quality = (mean_rms / (rms_med + 1e-6)) - 1.8 * pitch_std - 8.0 * mean_flat
            cands_try.append(
                {
                    "t0": round(t0, 3),
                    "t1": round(t1, 3),
                    "dur_s": round(dur_try, 3),
                    "f0_hz": round(f0_med, 2),
                    "f1_hz": round(f1, 1),
                    "f2_hz": round(f2, 1),
                    "f3_hz": round(f3, 1),
                    "vowel_ipa": ipa,
                    "quality": quality,
                    "_seg": seg48,
                }
            )
        if len(cands_try) >= max(2, min(n_probes, 3)):
            candidates = cands_try
            break
        elif cands_try and not candidates:
            candidates = cands_try

    if not candidates:
        # Emergency fallback: pick top-RMS voiced frames
        v_idx = np.where(valid_mask_22)[0]
        if len(v_idx) == 0:
            return [], []
        best_i = int(v_idx[int(np.argmax(rms_22[v_idx]))])
        t0 = max(0.0, best_i * frame_dur - 0.08)
        t1 = min(len(y48) / sr48, t0 + 0.22)
        seg48 = y48[int(t0 * sr48) : int(t1 * sr48)]
        f0_med = float(np.nanmedian(f0_22[v_idx]))
        candidates = [
            {
                "t0": round(t0, 3),
                "t1": round(t1, 3),
                "dur_s": round(t1 - t0, 3),
                "f0_hz": round(f0_med, 2),
                "f1_hz": 650.0,
                "f2_hz": 1500.0,
                "f3_hz": 2700.0,
                "vowel_ipa": "a",
                "quality": 1.0,
                "_seg": seg48,
            }
        ]

    # Greedy diverse selection: prefer distinct vowels + spread across F0 quartiles + non-overlapping
    candidates.sort(key=lambda c: c["quality"], reverse=True)
    # Keep top pool for diversity selection
    pool = candidates[: min(len(candidates), 40)]
    selected: List[Dict[str, Any]] = []
    f0_vals = np.array([c["f0_hz"] for c in pool])
    f0_lo, f0_hi = float(np.percentile(f0_vals, 15)), float(np.percentile(f0_vals, 85))
    f0_span = max(30.0, f0_hi - f0_lo)

    for _ in range(min(n_probes, len(pool))):
        best_c = None
        best_score = -1e9
        used_vowels = {s["vowel_ipa"] for s in selected}
        for c in pool:
            # Prevent temporal overlap with already selected probes
            if any(not (c["t1"] <= s["t0"] - 0.05 or c["t0"] >= s["t1"] + 0.05) for s in selected):
                continue
            v_bonus = 1.2 if c["vowel_ipa"] not in used_vowels else 0.0
            if selected:
                min_f0_dist = min(abs(c["f0_hz"] - s["f0_hz"]) for s in selected) / f0_span
            else:
                # First probe: prefer near speaker median F0
                min_f0_dist = 1.0 - abs(c["f0_hz"] - float(np.median(f0_vals))) / f0_span
            score = 0.65 * c["quality"] + v_bonus + 0.90 * min(1.0, min_f0_dist)
            if score > best_score:
                best_score = score
                best_c = c
        if best_c is None:
            break
        selected.append(best_c)

    selected.sort(key=lambda c: c["f0_hz"])
    probes_meta: List[Dict[str, Any]] = []
    probes_segs: List[np.ndarray] = []
    for idx, c in enumerate(selected, start=1):
        seg = c.pop("_seg")
        c.pop("quality", None)
        c["id"] = f"p{idx}_{c['vowel_ipa']}"
        probes_meta.append(c)
        probes_segs.append(seg)
    return probes_meta, probes_segs


def analyze_target_voice(audio_path: Path, max_sec: float = 45.0, n_probes: int = 5) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[np.ndarray], np.ndarray]:
    y48, sr48 = load_audio_48k(audio_path, max_sec=max_sec)
    sr = 22050
    y = fast_ds(y48, sr48, sr)

    hop = 256
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms_thresh = max(0.010, float(np.percentile(rms, 60)) * 0.42)

    # 1. Pitch (F0) via pYIN up to C7
    f0, _, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        hop_length=hop,
    )
    n_fr = min(len(f0), len(rms))
    f0, rms = f0[:n_fr], rms[:n_fr]
    valid_mask = (~np.isnan(f0)) & (rms > rms_thresh)
    valid_f0 = f0[valid_mask]
    if len(valid_f0) < 8:
        raise RuntimeError("Could not detect enough voiced frames in the audio sample.")

    median_f0 = float(np.median(valid_f0))
    p10_f0 = float(np.percentile(valid_f0, 10))
    p90_f0 = float(np.percentile(valid_f0, 90))
    median_midi = float(librosa.hz_to_midi(median_f0))

    # 2. LPC Formants -> Vocal Tract Length (VTL) scale factor
    f1, f2, f3 = estimate_lpc_formants_22k(y, sr, valid_mask, hop)
    vtl_ratio = (f1 / 550.0) * 0.25 + (f2 / 1650.0) * 0.35 + (f3 / 2750.0) * 0.40

    # 3. Spectral band energy balance
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
    S = S[:, :n_fr]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    S_voiced = S[:, valid_mask]

    def band_db(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(m):
            return -80.0
        return 10.0 * math.log10(float(np.mean(S_voiced[m, :])) + 1e-12)

    low_db = band_db(80, 500)
    mid_db = band_db(500, 2000)
    pres_db = band_db(2000, 4000)
    air_db = band_db(4000, 8000)
    tilt_pres = pres_db - low_db
    tilt_air = air_db - mid_db

    # 4. Flatness, jitter, shimmer
    flatness_all = librosa.feature.spectral_flatness(S=np.sqrt(S + 1e-12))[0][:n_fr]
    mean_flatness = float(np.median(flatness_all[valid_mask]))

    midi_track = np.where(valid_mask, librosa.hz_to_midi(np.nan_to_num(f0, nan=median_f0)), np.nan)
    diffs = np.abs(np.diff(midi_track))
    diffs = diffs[~np.isnan(diffs)]
    diffs = diffs[diffs < 2.0]
    jitter_semitones = float(np.median(diffs)) if len(diffs) > 5 else 0.05

    voiced_rms = rms[valid_mask]
    if len(voiced_rms) > 10:
        rms_rel = np.abs(np.diff(voiced_rms)) / (voiced_rms[:-1] + 1e-6)
        rms_rel = rms_rel[rms_rel < 0.5]
        shimmer_ratio = float(np.median(rms_rel)) if len(rms_rel) > 5 else 0.035
    else:
        shimmer_ratio = 0.035

    nasal_db = band_db(220, 450)
    oral_mid_db = band_db(600, 1400)
    ring_band_db = band_db(2500, 3800)

    # 5. Vibrato estimation
    frame_rate = sr / hop
    vib_rates, vib_depths_cents = [], []
    run_start = None
    for i, ok in enumerate(valid_mask):
        if ok and run_start is None:
            run_start = i
        elif not ok and run_start is not None:
            if i - run_start >= int(0.45 * frame_rate):
                seg = midi_track[run_start:i]
                seg = seg - np.linspace(seg[0], seg[-1], len(seg))
                spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
                f_axis = np.fft.rfftfreq(len(seg), d=1.0 / frame_rate)
                v_mask = (f_axis >= 4.0) & (f_axis <= 8.0)
                if np.any(v_mask):
                    idx = int(np.argmax(spec[v_mask]))
                    vib_rates.append(float(f_axis[v_mask][idx]))
                    vib_depths_cents.append(float(np.std(seg) * 141.4))
            run_start = None

    vib_rate_hz = round(float(np.median(vib_rates)), 2) if vib_rates else 5.5
    vib_depth_cents = int(round(clamp(float(np.median(vib_depths_cents)) if vib_depths_cents else 20.0, 0, 80)))

    # 6. Body blend & analytical initial physical parameters
    pitch_score = clamp((median_f0 - 110.0) / 240.0, 0.0, 1.3)
    formant_score = clamp((vtl_ratio - 0.80) / 0.35, 0.0, 1.3)
    combined = 0.55 * pitch_score + 0.45 * formant_score

    if combined < 0.40:
        female_w = clamp(combined * 1.1, 0.0, 0.40)
        child_w = 0.0
    elif combined < 0.82:
        female_w = clamp(0.45 + (combined - 0.40) * 1.3, 0.45, 1.0)
        child_w = clamp((combined - 0.55) * 1.1, 0.0, 0.45)
    else:
        child_w = clamp(0.45 + (combined - 0.82) * 1.4, 0.45, 1.0)
        female_w = clamp(1.0 - child_w * 0.65, 0.15, 0.70)

    if child_w >= 0.45:
        cli_body = "child"
    elif female_w >= 0.45:
        cli_body = "female"
    else:
        cli_body = "male"

    energy_rms = float(np.percentile(rms[valid_mask], 80))
    pressure_val = round(clamp(8.5 + energy_rms * 28.0 + (tilt_pres + 18.0) * 0.10, 6.5, 16.0), 2)
    breathy_pct = int(round(clamp((tilt_air + 32.0) * 1.9 + mean_flatness * 160.0, 5, 85)))
    pressed_pct = int(round(clamp((tilt_pres + 22.0) * 2.5, 15, 92)))
    twang_pct = int(round(clamp((pres_db - mid_db + 20.0) * 3.0 + (vtl_ratio - 1.0) * 80.0, 10, 95)))
    rough_pct = int(round(clamp((jitter_semitones - 0.035) * 300.0, 0, 75)))
    fry_pct = int(round(clamp((130.0 - p10_f0) * 0.9, 0, 45))) if p10_f0 < 130 else 0
    larynx_pct = int(round(clamp(50.0 + (vtl_ratio - 1.0) * 110.0 + (median_f0 - 210.0) * 0.08, 10, 95)))
    ring_pct = int(round(clamp((pres_db - low_db + 18.0) * 2.6, 5, 90)))

    body_scale = round(clamp(0.90 / max(0.65, vtl_ratio), 0.66, 1.15), 3)
    body_pharynx = round(clamp(0.92 / (0.55 + 0.45 * max(0.65, vtl_ratio)), 0.72, 1.18), 3)
    body_tongue_r = round(clamp(2.15 + (body_scale - 0.74) * 0.38, 2.05, 2.35), 3)
    body_lip_w = round(clamp(4.0 + (body_scale - 0.74) * 2.3, 3.8, 4.9), 2)
    body_fold_len = round(clamp((115.0 / max(75.0, median_f0)) ** 0.72, 0.32, 1.20), 3)
    body_open_phase = round(
        clamp(0.02 + (breathy_pct / 100.0) * 0.22 + max(0.0, (median_f0 - 160.0) / 1500.0), 0.0, 0.30),
        3,
    )
    custom_body = {
        "scale": body_scale,
        "pharynx": body_pharynx,
        "tongue_radius": body_tongue_r,
        "lip_width": body_lip_w,
        "fold_length": body_fold_len,
        "open_phase": body_open_phase,
    }

    nasal_cue = nasal_db - oral_mid_db
    velum_bias = round(clamp(0.02 + (nasal_cue + 6.0) * 0.012, 0.0, 0.22), 3)
    larynx_bias = round(clamp((larynx_pct - 50.0) / 50.0 * 0.85, -0.9, 0.9), 2)
    epilarynx_bias = round(clamp((ring_band_db - mid_db + 22.0) * 0.025 + (twang_pct / 100.0) * 0.25, 0.10, 0.72), 2)
    ventricular_bias = round(clamp((rough_pct / 100.0) * 0.28 + max(0.0, (160.0 - median_f0) / 300.0), 0.0, 0.45), 2)
    lip_width_bias = round(clamp((vtl_ratio - 1.0) * 0.65 + (ring_band_db - low_db + 15.0) * 0.008, -0.25, 0.30), 2)
    resonance_bias = {
        "velum": velum_bias,
        "larynx": larynx_bias,
        "epilarynx": epilarynx_bias,
        "ventricular": ventricular_bias,
        "lip_width": lip_width_bias,
    }

    brightness_val = round(clamp(0.45 + (tilt_pres + 18.0) * 0.018 + (vtl_ratio - 1.0) * 0.35, 0.15, 0.92), 3)
    glottis_override = {
        "open_quotient": round(
            clamp(0.56 + (breathy_pct / 100.0) * 0.26 - (pressed_pct / 100.0) * 0.12 + body_open_phase * 0.35, 0.44, 0.88),
            3,
        ),
        "skew": round(clamp(0.58 + (pressed_pct / 100.0) * 0.18 + (brightness_val - 0.5) * 0.22, 0.48, 0.86), 3),
        "closure_sharpness": round(clamp(0.25 + (pressed_pct / 100.0) * 0.45 + (brightness_val - 0.5) * 0.50, 0.10, 0.95), 3),
        "jitter": round(clamp(0.003 + jitter_semitones * 0.045, 0.003, 0.016), 4),
        "shimmer": round(clamp(0.022 + shimmer_ratio * 0.35, 0.020, 0.095), 4),
        "drift": round(clamp(4.0 + jitter_semitones * 35.0, 3.0, 12.0), 1),
    }

    source_patch = {
        "pressure": pressure_val,
        "tension": round(pressed_pct / 100.0, 3),
        "breathiness": round(breathy_pct / 100.0, 3),
        "roughness": round(rough_pct / 100.0, 3),
        "fry": round(fry_pct / 100.0, 3),
        "vibrato_rate": vib_rate_hz,
        "glide": 0.045,
        "brightness": brightness_val,
        "drift": glottis_override["drift"],
    }

    # Initial speaker-scaled physical extension blocks (all 7 kept CHIMERA engine extensions)
    k = body_scale
    piriform_init = {
        "left_len_cm": round(clamp(1.65 * k, 0.70, 2.30), 3),
        "right_len_cm": round(clamp(1.50 * k, 0.70, 2.30), 3),
        "left_area_cm2": round(clamp(0.38 * k * k, 0.10, 0.95), 3),
        "right_area_cm2": round(clamp(0.45 * k * k, 0.10, 0.95), 3),
        "tap_cm": round(clamp(2.45 * k, 1.60, 3.30), 3),
        "damping": 2.2,
    }
    larynx_ext_init = {
        "epilarynx_len_scale": round(clamp(0.95 - (twang_pct - 45.0) * 0.003, 0.70, 1.15), 3),
        "epilarynx_area_scale": 0.90,
        "ventricle_vol_cm3": 0.18,
        "ventricle_neck_area_cm2": 0.25,
        "ventricle_neck_len_cm": 0.38,
        "vallecula_len_cm": round(clamp(0.85 * k, 0.30, 1.30), 3),
        "vallecula_area_cm2": 0.32,
        "vallecula_tap_cm": round(clamp(3.60 * k, 2.60, 4.80), 3),
        "vallecula_damping": 2.2,
    }
    glottis_ext_init = {
        "opening_power": 1.35,
        "closing_power": 1.00,
        "chink_cm2": round(clamp(0.004 + (breathy_pct / 100.0) * 0.025, 0.0, 0.05), 4),
        "fold_asymmetry": 0.015,
        "tract_coupling": 0.18,
        "jet_noise_gain": round(clamp(1.0 + (breathy_pct / 100.0) * 1.8, 0.6, 3.2), 3),
        "jet_noise_lp_hz": round(clamp(4200.0 + (air_db - mid_db + 25.0) * 120.0, 3200.0, 7400.0), 1),
        "jet_phase_mod": 0.65,
    }
    oral_anatomy_init = {
        "oral_len_scale": 1.00,
        "palate_height_cm": 0.00,
        "oral_area_scale": 1.00,
        "pharynx_area_scale": 1.00,
        "tongue_x_bias": 0.00,
        "tongue_y_bias": 0.00,
        "jaw_bias": 0.00,
        "vowel_space_scale": 1.00,
        "f0_jaw_tuning": round(clamp((median_f0 - 300.0) / 200.0, 0.0, 0.85), 3),
        "vestibule_vol_cm3": 0.15,
    }
    wall_ext_init = {
        "pharynx_mass_scale": 1.00,
        "pharynx_res_scale": 1.15,
        "pharynx_stiff_scale": 1.15,
        "oral_mass_scale": 1.00,
        "oral_res_scale": 1.25,
        "oral_stiff_scale": 1.30,
        "pharynx_skin_rad": 0.18,
        "oral_skin_rad": 0.18,
        "viscous_scale": 1.10,
        "viscous_omega_hz": 750.0,
    }
    radiation_ext_init = {
        "lip_inertance_scale": 1.00,
        "lip_resistance_scale": 1.00,
        "head_radius_cm": round(clamp(8.8 * k, 6.2, 10.5), 2),
        "baffle_strength": round(clamp(0.10 + max(0.0, (tilt_pres + 12.0) * 0.015), 0.0, 0.45), 3),
        "nostril_delay_cm": 0.0,
        "nostril_gain": 1.0,
    }
    nasal_ext_init = {
        "nasal_len_scale": 1.00,
        "nasal_area_scale": 1.00,
        "nasal_damping": 1.00,
        "maxillary_vol_scale": 1.00,
        "maxillary_neck_scale": 1.00,
        "sphenoid_vol_cm3": 0.00,
        "sphenoid_neck_area_cm2": 0.12,
        "frontal_vol_cm3": 0.00,
        "frontal_neck_area_cm2": 0.10,
    }
    passaggio_est = round(clamp(float(np.percentile(valid_f0, 70)), 220.0, 560.0), 1)
    register_ext_init = {
        "return_phase_ta": 0.00,
        "passaggio_hz": passaggio_est,
        "transition_st": 3.5,
        "reg_ta_add": 0.00,
        "reg_oq_shift": 0.00,
        "reg_skew_shift": 0.00,
        "reg_chink_add": 0.00,
        "reg_pressure_scale": 0.00,
        "reg_epilarynx_shift": 0.00,
        "reg_larynx_shift": 0.00,
    }
    tongue_ext_init = {
        "aspect_x": 1.00,
        "aspect_y": 1.00,
        "back_bulge_cm": 0.00,
        "front_bulge_cm": 0.00,
        "blade_lift_cm": 0.00,
        "root_bias_cm": 0.00,
        "oral_area_beta": 1.40,
        "pharynx_area_beta": 1.40,
        "sublingual_vol_cm3": 0.00,
        "sublingual_neck_area_cm2": 0.30,
    }
    artic_cal_init = {
        "tb_x_scale": 1.00,
        "tb_y_scale": 1.00,
        "jaw_scale": 1.00,
        "lip_ap_scale": 1.00,
        "lip_ap_bias": 0.00,
        "lip_prot_scale": 1.00,
        "lip_prot_bias": 0.00,
        "jaw_to_tb_x": 0.00,
        "back_to_tb_y": 0.00,
        "back_to_lip_prot": 0.00,
        "back_to_lip_ap": 0.00,
        "open_to_epilarynx": 0.00,
        "f0_tune_start_hz": 330.0,
        "f0_tune_tb_y": 0.00,
        "f0_tune_lip_prot": 0.00,
        "f0_tune_lip_ap": 0.00,
        "f0_tune_larynx": 0.00,
    }
    aero_loss_init = {
        "hf_visc_gain": 0.00,
        "hf_visc_hz": 2200.0,
        "epi_inlet_scale": 1.00,
        "epi_taper": 0.00,
        "epi_flare_frac": 0.10,
        "glottis_thickness_scale": 1.00,
        "glottis_kin": 0.37,
        "glottis_kex": 1.00,
        "glottis_slit_scale": 1.00,
    }
    tract_profile_init = {
        "c1": 0.00,
        "c2": 0.00,
        "c3": 0.00,
        "c4": 0.00,
        "c5": 0.00,
        "c6": 0.00,
        "c7": 0.00,
        "c8": 0.00,
        "s1": 0.00,
        "s2": 0.00,
        "lip_area_scale": 1.00,
    }
    mucosal_wave_init = {
        "mucosal_phase_lag": 0.00,
        "upper_amp_ratio": 1.00,
        "margin_smooth_eps": 0.02,
        "return_knee_ratio": 0.14,
        "return_c1_blend": 0.00,
        "cover_harm2_amp": 0.00,
        "cover_harm2_phase": 0.00,
        "conv_div_kex_mod": 0.00,
    }
    expression_init = {
        "breath_attack_s": 0.036,
        "breath_release_s": 0.065,
        "pitch_glide_s": 0.048,
        "legato_gap_s": 0.16,
    }

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)[:, :n_fr][:, valid_mask]
    mfcc_mean = np.mean(mfcc[1:], axis=1)

    probes_meta, probes_segs = extract_steady_vowel_probes(
        y48=y48,
        sr48=sr48,
        f0_22=f0,
        rms_22=rms,
        flatness_22=flatness_all,
        valid_mask_22=valid_mask,
        sr22=sr,
        hop22=hop,
        vtl_ratio=vtl_ratio,
        n_probes=n_probes,
    )

    result: Dict[str, Any] = {
        "source_file": str(audio_path),
        "acoustics": {
            "median_f0_hz": round(median_f0, 1),
            "median_midi": round(median_midi, 1),
            "f0_range_hz": [round(p10_f0, 1), round(p90_f0, 1)],
            "formants_hz": {"F1": round(f1, 0), "F2": round(f2, 0), "F3": round(f3, 0)},
            "vtl_ratio": round(vtl_ratio, 3),
            "bands_db": {
                "80_500hz": round(low_db, 1),
                "500_2000hz": round(mid_db, 1),
                "2000_4000hz": round(pres_db, 1),
                "4000_8000hz": round(air_db, 1),
            },
            "jitter_semitones": round(jitter_semitones, 4),
            "spectral_flatness": round(mean_flatness, 4),
        },
        "chimera_preset": {
            "cli_body": cli_body,
            "body_blend": {
                "male": round(max(0.0, 1.0 - max(female_w, child_w)), 2),
                "female": round(female_w, 2),
                "child": round(child_w, 2),
            },
            "custom_body": custom_body,
            "resonance": resonance_bias,
            "glottis": glottis_override,
            "source": source_patch,
            "piriform": piriform_init,
            "larynx_ext": larynx_ext_init,
            "glottis_ext": glottis_ext_init,
            "oral_anatomy": oral_anatomy_init,
            "wall_ext": wall_ext_init,
            "radiation_ext": radiation_ext_init,
            "nasal_ext": nasal_ext_init,
            "register_ext": register_ext_init,
            "tongue_ext": tongue_ext_init,
            "artic_cal": artic_cal_init,
            "aero_loss": aero_loss_init,
            "tract_profile": tract_profile_init,
            "mucosal_wave": mucosal_wave_init,
            "expression": expression_init,
            "play_voice": {
                "pitch_hz": round(median_f0, 1),
                "pressed_pct": pressed_pct,
                "vibrato_cents": vib_depth_cents,
            },
            "play_tone": {
                "breathy_pct": breathy_pct,
                "rough_pct": rough_pct,
                "fry_pct": fry_pct,
            },
            "play_throat_larynx": {
                "larynx_pct": larynx_pct,
                "twang_pct": twang_pct,
            },
            "sing_encoders": {
                "vibrato_depth_cents": vib_depth_cents,
                "vibrato_rate_hz": vib_rate_hz,
                "breathy_pct": breathy_pct,
                "ring_pct": ring_pct,
            },
        },
    }
    return result, probes_meta, probes_segs, mfcc_mean.astype(np.float32)


# =============================================================================
# 4. Closed-Loop Physical Engine Auto-Fitter (All 7 CHIMERA Extensions)
# =============================================================================

FAST_FIT_SPACE: List[Tuple[str, float, float]] = [
    ("body.scale", 0.68, 1.12),
    ("body.pharynx", 0.72, 1.24),
    ("oral_anatomy.oral_len_scale", 0.76, 1.22),
    ("oral_anatomy.oral_area_scale", 0.65, 1.40),
    ("oral_anatomy.pharynx_area_scale", 0.65, 1.40),
    ("oral_anatomy.tongue_x_bias", -0.55, 0.65),
    ("oral_anatomy.tongue_y_bias", -0.55, 0.45),
    ("oral_anatomy.jaw_bias", -0.25, 0.75),
    ("oral_anatomy.f0_jaw_tuning", 0.00, 1.00),
    ("tongue_ext.back_bulge_cm", -0.45, 0.45),
    ("tongue_ext.front_bulge_cm", -0.45, 0.45),
    ("tongue_ext.oral_area_beta", 1.12, 1.75),
    ("tongue_ext.sublingual_vol_cm3", 0.0, 1.8),
    ("artic_cal.back_to_tb_y", -0.75, 0.45),
    ("artic_cal.lip_ap_bias", -0.50, 0.65),
    ("artic_cal.lip_prot_scale", 0.10, 1.80),
    ("artic_cal.jaw_scale", 0.50, 1.60),
    ("artic_cal.f0_tune_lip_prot", -0.45, 0.65),
    ("aero_loss.epi_inlet_scale", 0.55, 1.80),
    ("aero_loss.epi_taper", -0.50, 0.70),
    ("aero_loss.epi_flare_frac", 0.06, 0.40),
    ("aero_loss.glottis_thickness_scale", 0.45, 2.00),
    ("aero_loss.glottis_kex", 0.45, 1.45),
    ("aero_loss.hf_visc_gain", 0.00, 2.80),
    ("tract_profile.c2", -0.35, 0.35),
    ("tract_profile.c4", -0.35, 0.35),
    ("tract_profile.c6", -0.35, 0.35),
    ("tract_profile.s1", -0.35, 0.35),
    ("mucosal_wave.mucosal_phase_lag", 0.00, 0.30),
    ("mucosal_wave.return_c1_blend", 0.00, 1.00),
    ("mucosal_wave.cover_harm2_amp", -0.22, 0.22),
    ("mucosal_wave.conv_div_kex_mod", -0.40, 0.40),
    ("larynx_ext.epilarynx_len_scale", 0.58, 1.25),
    ("larynx_ext.epilarynx_area_scale", 0.45, 1.45),
    ("piriform.left_len_cm", 0.70, 2.25),
    ("piriform.right_len_cm", 0.70, 2.25),
    ("piriform.damping", 0.80, 5.50),
    ("glottis.open_quotient", 0.45, 0.90),
    ("glottis.skew", 0.50, 0.88),
    ("glottis.closure_sharpness", 0.15, 0.98),
    ("glottis_ext.closing_power", 0.45, 1.90),
    ("glottis_ext.opening_power", 0.80, 2.40),
    ("glottis_ext.chink_cm2", 0.000, 0.045),
    ("glottis_ext.jet_noise_gain", 0.40, 3.20),
    ("register_ext.return_phase_ta", 0.00, 0.12),
    ("register_ext.reg_oq_shift", -0.18, 0.20),
    ("register_ext.reg_pressure_scale", -0.35, 0.45),
    ("radiation_ext.baffle_strength", 0.00, 0.65),
    ("radiation_ext.lip_inertance_scale", 0.60, 1.45),
    ("radiation_ext.lip_resistance_scale", 0.55, 1.80),
    ("wall_ext.pharynx_res_scale", 0.45, 3.00),
    ("wall_ext.viscous_scale", 0.50, 2.30),
    ("resonance.larynx", -0.80, 1.00),
    ("resonance.epilarynx", 0.05, 0.82),
    ("glottis_ext.jet_noise_lp_hz", 3200.0, 7600.0),
    ("source.pressure", 7.0, 16.0),
    ("source.breathiness", 0.04, 0.55),
]

DEEP_EXTRA_SPACE: List[Tuple[str, float, float]] = [
    ("oral_anatomy.palate_height_cm", -0.45, 0.45),
    ("oral_anatomy.vowel_space_scale", 0.72, 1.30),
    ("oral_anatomy.vestibule_vol_cm3", 0.00, 1.40),
    ("tongue_ext.aspect_x", 0.80, 1.25),
    ("tongue_ext.aspect_y", 0.80, 1.25),
    ("tongue_ext.blade_lift_cm", -0.38, 0.45),
    ("tongue_ext.root_bias_cm", -0.50, 0.50),
    ("tongue_ext.pharynx_area_beta", 1.12, 1.75),
    ("register_ext.reg_ta_add", -0.08, 0.14),
    ("register_ext.reg_skew_shift", -0.22, 0.12),
    ("register_ext.reg_epilarynx_shift", -0.35, 0.35),
    ("register_ext.reg_larynx_shift", -0.45, 0.45),
    ("larynx_ext.ventricle_vol_cm3", 0.00, 0.85),
    ("larynx_ext.vallecula_len_cm", 0.00, 1.35),
    ("glottis_ext.tract_coupling", 0.00, 0.55),
    ("wall_ext.pharynx_mass_scale", 0.45, 2.00),
    ("wall_ext.oral_res_scale", 0.45, 3.00),
    ("radiation_ext.head_radius_cm", 6.0, 11.5),
    ("resonance.velum", 0.00, 0.28),
    ("nasal_ext.maxillary_vol_scale", 0.35, 2.00),
    ("nasal_ext.nasal_damping", 0.60, 2.60),
    ("artic_cal.tb_x_scale", 0.55, 1.65),
    ("artic_cal.tb_y_scale", 0.55, 1.65),
    ("artic_cal.jaw_to_tb_x", -0.60, 0.60),
    ("artic_cal.back_to_lip_prot", -0.65, 0.65),
    ("artic_cal.back_to_lip_ap", -0.65, 0.65),
    ("artic_cal.open_to_epilarynx", -0.45, 0.45),
    ("artic_cal.f0_tune_tb_y", -0.60, 0.60),
    ("aero_loss.hf_visc_hz", 900.0, 4800.0),
    ("aero_loss.glottis_kin", 0.12, 1.05),
    ("aero_loss.glottis_slit_scale", 0.55, 1.85),
    ("tract_profile.c1", -0.35, 0.35),
    ("tract_profile.c3", -0.35, 0.35),
    ("tract_profile.c5", -0.35, 0.35),
    ("tract_profile.c7", -0.35, 0.35),
    ("tract_profile.c8", -0.35, 0.35),
    ("tract_profile.s2", -0.35, 0.35),
    ("tract_profile.lip_area_scale", 0.55, 1.70),
    ("mucosal_wave.upper_amp_ratio", 0.60, 1.30),
    ("mucosal_wave.return_knee_ratio", 0.04, 0.32),
    ("mucosal_wave.cover_harm2_phase", -3.14, 3.14),
]


def _get_nested(d: Dict[str, Any], path: str) -> float:
    cur: Any = d
    for part in path.split("."):
        cur = cur[part]
    return float(cur)


def _set_nested(d: Dict[str, Any], path: str, val: float) -> None:
    parts = path.split(".")
    cur: Any = d
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = round(float(val), 5)


def _preset_to_render_dict(chimera_preset: Dict[str, Any]) -> Dict[str, Any]:
    """Convert Web-UI `chimera_preset` schema (`custom_body`) into `chimera.exe render notes` schema (`body`)."""
    out: Dict[str, Any] = {
        "cli_body": chimera_preset.get("cli_body", "female"),
        "vibrato": 0.0,
        "body": copy.deepcopy(chimera_preset["custom_body"]),
        "resonance": copy.deepcopy(chimera_preset["resonance"]),
        "glottis": copy.deepcopy(chimera_preset["glottis"]),
        "source": copy.deepcopy(chimera_preset["source"]),
    }
    for k in PHYSICAL_EXT_KEYS:
        if chimera_preset.get(k):
            out[k] = copy.deepcopy(chimera_preset[k])
    return out


def _render_probes_chimera(
    chimera_exe: Path,
    repo_root: Path,
    probes: List[Dict[str, Any]],
    render_preset: Dict[str, Any],
    work_dir: Path,
) -> List[np.ndarray]:
    t0 = 0.14
    bpm = 120.0
    beat_s = 0.50
    note_beats = 0.92  # 0.46 s
    rest_beats = 0.28  # 0.14 s

    notes = []
    syllables = []
    windows: List[Tuple[float, float]] = []
    t = t0
    for idx, p in enumerate(probes):
        dur_p = float(p.get("dur_s", 0.26))
        midi = hz_to_midi(float(p["f0_hz"]))
        notes.append([round(midi, 4), note_beats])
        syllables.append(
            {
                "text": p["vowel_ipa"],
                "onset": [],
                "nucleus": {"ipa": p["vowel_ipa"]},
                "coda": [],
            }
        )
        # Steady center matching target probe duration
        w0 = t + 0.12
        w1 = w0 + min(0.28, max(0.14, dur_p))
        windows.append((w0, w1))
        t += note_beats * beat_s
        if idx < len(probes) - 1:
            notes.append([0.0, rest_beats])
            t += rest_beats * beat_s

    doc: Dict[str, Any] = {
        "bpm": bpm,
        "t0": t0,
        "vibrato": 0.0,
        "notes": notes,
        "syllables": syllables,
    }
    for k, v in render_preset.items():
        if k not in ("cli_body", "vibrato", "notes", "syllables", "bpm", "t0"):
            doc[k] = v

    in_json = work_dir / "fit_notes.json"
    out_stem = work_dir / "fit_out"
    in_json.write_text(json.dumps(doc), encoding="utf-8")
    body_name = render_preset.get("cli_body", "female")
    res = subprocess.run(
        [str(chimera_exe), "render", "notes", str(in_json), str(out_stem), body_name],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"chimera render notes failed: {res.stderr or res.stdout}")
    y, sr = sf.read(str(out_stem.with_suffix(".wav")))
    segs: List[np.ndarray] = []
    for w0, w1 in windows:
        s0 = int(round(w0 * sr))
        s1 = int(round(w1 * sr))
        if s1 > len(y):
            seg = np.pad(y[s0:], (0, s1 - len(y)))
        else:
            seg = y[s0:s1]
        segs.append(seg.astype(np.float64))
    return segs


def _evaluate_render_preset(
    chimera_exe: Path,
    repo_root: Path,
    probes: List[Dict[str, Any]],
    ref_analyzed: List[Dict[str, Any]],
    render_preset: Dict[str, Any],
    sr: int,
    work_dir: Path,
    keep_audio: bool = False,
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    syn_segs = _render_probes_chimera(chimera_exe, repo_root, probes, render_preset, work_dir)
    for seg in syn_segs:
        if not np.all(np.isfinite(seg)) or float(np.sqrt(np.mean(seg * seg))) < 1e-4:
            return {"summary": {"composite_loss": 999.0}, "diverged": True}, syn_segs

    per_probe = []
    plots = []
    for p, ra, s in zip(probes, ref_analyzed, syn_segs):
        sa = analyze_segment(s, sr, float(p["f0_hz"]))
        m = compare_analyzed_pair(ra, sa)
        plots.append(m.pop("_plot"))
        m["probe_id"] = p["id"]
        m["vowel_ipa"] = p["vowel_ipa"]
        m["f0_hz"] = p["f0_hz"]
        per_probe.append(m)

    scalar_keys = [
        "composite_loss",
        "mcd_db",
        "mr_stft_loss",
        "ltas_band_mae_db",
        "formant_f123_pct_err",
        "bw123_mae_hz",
        "antiformant_score",
        "antiformant_env_mae_db",
        "glottal_tilt_mae_db",
        "hnr_err_db",
        "cpp_err_db",
        "wave_corr",
        "env_corr",
    ]
    summary: Dict[str, Any] = {k: round(float(np.mean([m[k] for m in per_probe])), 4) for k in scalar_keys}
    summary["ltas_band_signed_err_db"] = {
        bk: round(float(np.mean([m["ltas_band_signed_err_db"][bk] for m in per_probe])), 2) for bk, _, _ in BANDS
    }

    rep_plot = None
    if keep_audio and plots:
        rep_i = min(len(plots) - 1, len(plots) // 2)
        min_ltas = min(len(pl["ref_ltas"]) for pl in plots)
        rep_plot = {
            "ltas_freqs": plots[0]["ltas_freqs"][:min_ltas],
            "ref_ltas": np.mean([pl["ref_ltas"][:min_ltas] for pl in plots], axis=0),
            "syn_ltas": np.mean([pl["syn_ltas"][:min_ltas] for pl in plots], axis=0),
            "env_grid": plots[0]["env_grid"],
            "ref_env": np.mean([pl["ref_env"] for pl in plots], axis=0),
            "syn_env": np.mean([pl["syn_env"] for pl in plots], axis=0),
            "w_ref": plots[rep_i]["w_ref"],
            "w_syn": plots[rep_i]["w_syn"],
        }
    return {"summary": summary, "per_probe": per_probe, "_rep_plot": rep_plot}, syn_segs


def fit_physical_voice(
    chimera_exe: Path,
    repo_root: Path,
    result: Dict[str, Any],
    probes: List[Dict[str, Any]],
    ref_segs: List[np.ndarray],
    max_evals: int = 65,
    artifact_dir: Optional[Path] = None,
    workers: int = 6,
) -> Dict[str, Any]:
    """Closed-loop parallel physical-engine auto-fitter over all 11 kept CHIMERA physical extensions."""
    t_start = time.time()
    sr = 48000
    n_workers = max(1, min(12, int(workers)))
    ref_analyzed = [analyze_segment(s, sr, float(p["f0_hz"])) for p, s in zip(probes, ref_segs)]
    cp = result["chimera_preset"]
    best_preset = _preset_to_render_dict(cp)

    space = list(FAST_FIT_SPACE)
    if max_evals >= 110:
        space.extend(DEEP_EXTRA_SPACE)

    # Ensure every parameter in search space starts within its search bounds
    for path, lo, hi in space:
        v = _get_nested(best_preset, path)
        _set_nested(best_preset, path, clamp(v, lo, hi))

    with tempfile.TemporaryDirectory() as td:
        work_dir = Path(td)
        evals = 0
        sub_counter = [0]

        def _eval_one(cand_preset: Dict[str, Any], slot: int) -> Dict[str, Any]:
            wdir = work_dir / f"w_{slot}"
            wdir.mkdir(exist_ok=True)
            r, _ = _evaluate_render_preset(chimera_exe, repo_root, probes, ref_analyzed, cand_preset, sr, wdir)
            return r

        def _eval_batch(cands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            nonlocal evals
            if not cands:
                return []
            if n_workers == 1 or len(cands) == 1:
                out = [_eval_one(c, 0) for c in cands]
            else:
                base_id = sub_counter[0]
                sub_counter[0] += len(cands)
                with ThreadPoolExecutor(max_workers=min(n_workers, len(cands))) as ex:
                    futs = [ex.submit(_eval_one, c, (base_id + i) % (n_workers * 2)) for i, c in enumerate(cands)]
                    out = [f.result() for f in futs]
            evals += len(cands)
            return out

        # 1. Evaluate initial analytical preset
        init_res = _eval_batch([best_preset])[0]
        init_summary = copy.deepcopy(init_res["summary"])
        best_loss = init_summary["composite_loss"]
        print(
            f"[Auto-Fit] Init ({best_preset['cli_body']}, workers={n_workers}): loss={best_loss:.4f} "
            f"(MCD={init_summary['mcd_db']:.2f} dB, STFT={init_summary['mr_stft_loss']:.3f}, "
            f"LTAS={init_summary['ltas_band_mae_db']:.2f} dB, F1-3={init_summary['formant_f123_pct_err']:.1f}%, "
            f"WCorr={init_summary['wave_corr']:.3f})",
            flush=True,
        )

        # Quick parallel check of physiologically consistent base body candidates
        med_f0 = float(result["acoustics"]["median_f0_hz"])
        if med_f0 >= 250.0:
            body_pool = ("female", "child")
        elif med_f0 <= 165.0:
            body_pool = ("male", "female")
        else:
            body_pool = ("female", "male", "child")
        alt_bodies = [b for b in body_pool if b != best_preset["cli_body"]]
        if max_evals >= 25 and alt_bodies and evals + len(alt_bodies) <= max_evals:
            body_cands = []
            for bname in alt_bodies:
                cand = copy.deepcopy(best_preset)
                cand["cli_body"] = bname
                body_cands.append(cand)
            body_res = _eval_batch(body_cands)
            for bname, cand, r in zip(alt_bodies, body_cands, body_res):
                l = r["summary"]["composite_loss"]
                if l < best_loss - 1e-3:
                    best_loss = l
                    best_preset = cand
                    print(f"  [body={bname}] eval={evals:3d} -> loss={l:.4f}", flush=True)

        # 2. Parallel Hooke-Jeeves pattern search (batch +/- steps + simultaneous multi-param jump)
        step_fracs = [0.22, 0.10, 0.045] if max_evals >= 80 else [0.20, 0.08]
        improved_params: List[Tuple[str, float, float]] = []
        chunk_params = max(1, n_workers // 2)

        for s_frac in step_fracs:
            if evals >= max_evals:
                break
            any_imp = False
            for c0 in range(0, len(space), chunk_params):
                if evals >= max_evals:
                    break
                p_slice = space[c0 : c0 + chunk_params]
                probe_cands: List[Dict[str, Any]] = []
                probe_meta: List[Tuple[str, float, float, float]] = []
                for path, lo, hi in p_slice:
                    cur = _get_nested(best_preset, path)
                    step = (hi - lo) * s_frac
                    for sign in (+1.0, -1.0):
                        if evals + len(probe_cands) >= max_evals:
                            break
                        nv = clamp(cur + sign * step, lo, hi)
                        if abs(nv - cur) < 1e-6:
                            continue
                        cand = copy.deepcopy(best_preset)
                        _set_nested(cand, path, nv)
                        probe_cands.append(cand)
                        probe_meta.append((path, lo, hi, nv))
                if not probe_cands:
                    continue
                res_batch = _eval_batch(probe_cands)

                impr_map: Dict[str, Tuple[float, float, float, float, Dict[str, Any], Dict[str, Any]]] = {}
                for (path, lo, hi, nv), cand, r in zip(probe_meta, probe_cands, res_batch):
                    l = r["summary"]["composite_loss"]
                    if l < best_loss - 1e-4:
                        if path not in impr_map or l < impr_map[path][0]:
                            impr_map[path] = (l, lo, hi, nv, cand, r["summary"])

                if not impr_map:
                    continue

                best_p = min(impr_map, key=lambda k: impr_map[k][0])
                bs_loss, bs_lo, bs_hi, bs_nv, bs_cand, bs_summ = impr_map[best_p]

                if len(impr_map) >= 2 and evals + 2 <= max_evals:
                    comb1 = copy.deepcopy(best_preset)
                    comb2 = copy.deepcopy(best_preset)
                    for path, (_, lo, hi, nv, _, _) in impr_map.items():
                        cur = _get_nested(best_preset, path)
                        _set_nested(comb1, path, nv)
                        _set_nested(comb2, path, clamp(cur + 1.5 * (nv - cur), lo, hi))
                    comb_res = _eval_batch([comb1, comb2])
                    winner_cand, winner_loss, winner_summ, tag = bs_cand, bs_loss, bs_summ, f"{best_p}={bs_nv:.4f}"
                    for cc, cr in ((comb1, comb_res[0]), (comb2, comb_res[1])):
                        cl = cr["summary"]["composite_loss"]
                        if cl < winner_loss - 1e-4:
                            winner_cand, winner_loss, winner_summ = cc, cl, cr["summary"]
                            tag = f"HJ-joint({len(impr_map)}p)"
                else:
                    winner_cand, winner_loss, winner_summ, tag = bs_cand, bs_loss, bs_summ, f"{best_p}={bs_nv:.4f}"

                best_preset = winner_cand
                best_loss = winner_loss
                any_imp = True
                for path, (_, lo, hi, _, _, _) in impr_map.items():
                    if (path, lo, hi) not in improved_params:
                        improved_params.append((path, lo, hi))
                print(
                    f"  [hj s={s_frac:.2f}] eval={evals:3d} {tag} "
                    f"-> loss={best_loss:.4f} (MCD={winner_summ['mcd_db']:.2f}, LTAS={winner_summ['ltas_band_mae_db']:.2f}, "
                    f"F1-3={winner_summ['formant_f123_pct_err']:.1f}%)",
                    flush=True,
                )
            if not any_imp:
                break

        # 3. Nelder-Mead local joint polish on the top active parameters if eval budget remains
        rem = max_evals - evals
        nm_space = improved_params[: min(10, len(improved_params))] if improved_params else space[:8]
        if rem >= len(nm_space) + 4 and len(nm_space) >= 2:
            x0 = np.array([(_get_nested(best_preset, p) - lo) / (hi - lo) for p, lo, hi in nm_space], dtype=np.float64)

            def nm_obj(u: np.ndarray) -> float:
                nonlocal evals, best_loss, best_preset
                if evals >= max_evals:
                    return best_loss + 10.0
                uc = np.clip(u, 0.0, 1.0)
                cand = copy.deepcopy(best_preset)
                for val_u, (p, lo, hi) in zip(uc, nm_space):
                    _set_nested(cand, p, lo + val_u * (hi - lo))
                r, _ = _evaluate_render_preset(chimera_exe, repo_root, probes, ref_analyzed, cand, sr, work_dir)
                evals += 1
                l = r["summary"]["composite_loss"]
                if l < best_loss - 1e-4:
                    best_loss = l
                    best_preset = cand
                    s = r["summary"]
                    print(
                        f"  [nm] eval={evals:3d} -> loss={l:.4f} (MCD={s['mcd_db']:.2f}, STFT={s['mr_stft_loss']:.3f}, WCorr={s['wave_corr']:.3f})",
                        flush=True,
                    )
                return l

            minimize(nm_obj, x0, method="Nelder-Mead", options={"maxfev": rem, "xatol": 0.02, "fatol": 0.02})

        # 4. Final full diagnostic evaluation
        final_res, syn_segs = _evaluate_render_preset(
            chimera_exe, repo_root, probes, ref_analyzed, best_preset, sr, work_dir, keep_audio=True
        )
        final_summary = final_res["summary"]
        elapsed = round(time.time() - t_start, 1)
        print(
            f"[Auto-Fit] DONE in {elapsed}s ({evals} evals): "
            f"Loss {init_summary['composite_loss']:.4f} -> {final_summary['composite_loss']:.4f} "
            f"(MCD {init_summary['mcd_db']:.2f} -> {final_summary['mcd_db']:.2f} dB, "
            f"LTAS {init_summary['ltas_band_mae_db']:.2f} -> {final_summary['ltas_band_mae_db']:.2f} dB, "
            f"F1-3 {init_summary['formant_f123_pct_err']:.1f}% -> {final_summary['formant_f123_pct_err']:.1f}%)",
            flush=True,
        )

        # Save diagnostic artifacts into gitignored directory
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            gap = np.zeros(int(0.12 * sr))
            y_ref_cat = np.concatenate([np.concatenate([rms_normalize(s), gap]) for s in ref_segs])
            y_syn_cat = np.concatenate([np.concatenate([rms_normalize(s), gap]) for s in syn_segs])
            sf.write(str(artifact_dir / "target_probes.wav"), y_ref_cat, sr)
            sf.write(str(artifact_dir / "synth_probes.wav"), y_syn_cat, sr)
            rep_plot = final_res.pop("_rep_plot", None)
            if rep_plot is not None:
                save_diagnostic_plot(
                    artifact_dir / "compare.png",
                    f"CHIMERA Auto-Fit — {Path(result['source_file']).name}",
                    y_ref_cat,
                    y_syn_cat,
                    sr,
                    rep_plot,
                    final_summary,
                )
            (artifact_dir / "fitted_preset.json").write_text(
                json.dumps(best_preset, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            diag_metrics = {
                "source_file": result["source_file"],
                "elapsed_sec": elapsed,
                "evals": evals,
                "probes": probes,
                "init_summary": init_summary,
                "fitted_summary": final_summary,
                "per_probe": final_res["per_probe"],
            }
            (artifact_dir / "metrics.json").write_text(
                json.dumps(diag_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    # Write fitted parameters back into backward-compatible `chimera_preset`
    cp["cli_body"] = best_preset["cli_body"]
    cp["cli_body_by_timbre"] = best_preset["cli_body"]
    cp["custom_body"] = best_preset["body"]
    cp["resonance"] = best_preset["resonance"]
    cp["glottis"] = best_preset["glottis"]
    cp["source"] = best_preset["source"]
    for k in PHYSICAL_EXT_KEYS:
        if k in best_preset:
            cp[k] = best_preset[k]

    # Sync Web UI summary dials with fitted physical values
    cp["play_tone"]["breathy_pct"] = int(round(clamp(cp["source"]["breathiness"] * 100.0, 0, 100)))
    cp["play_voice"]["pressed_pct"] = int(round(clamp(cp["source"]["tension"] * 100.0, 0, 100)))
    cp["play_throat_larynx"]["larynx_pct"] = int(round(clamp(50.0 + cp["resonance"]["larynx"] * 50.0, 0, 100)))
    cp["play_throat_larynx"]["twang_pct"] = int(round(clamp(cp["resonance"]["epilarynx"] * 120.0, 0, 100)))
    cp["sing_encoders"]["breathy_pct"] = cp["play_tone"]["breathy_pct"]
    cp["sing_encoders"]["ring_pct"] = cp["play_throat_larynx"]["twang_pct"]

    result["acoustics"]["auto_fit"] = {
        "enabled": True,
        "evals": evals,
        "elapsed_sec": elapsed,
        "n_probes": len(probes),
        "probes": probes,
        "init_loss": init_summary["composite_loss"],
        "fitted_loss": final_summary["composite_loss"],
        "mcd_db": final_summary["mcd_db"],
        "mr_stft_loss": final_summary["mr_stft_loss"],
        "ltas_band_mae_db": final_summary["ltas_band_mae_db"],
        "formant_f123_pct_err": final_summary["formant_f123_pct_err"],
        "wave_corr": final_summary["wave_corr"],
        "artifact_dir": str(artifact_dir) if artifact_dir is not None else "",
    }
    return result


def compare_against_chimera_bodies(chimera_exe: Path, target_mfcc: np.ndarray) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    with tempfile.TemporaryDirectory() as td:
        for body in ("male", "female", "child"):
            out_stem = Path(td) / f"vowels_{body}"
            res = subprocess.run(
                [str(chimera_exe), "render", "vowels", body, str(out_stem)],
                capture_output=True,
                text=True,
            )
            wav_path = out_stem.with_suffix(".wav")
            if res.returncode == 0 and wav_path.exists():
                y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
                mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
                cand = np.mean(mfcc[1:], axis=1)
                scores[body] = round(float(np.linalg.norm(target_mfcc - cand)), 2)
    return scores


# =============================================================================
# 5. CLI Entry Point (Compatible with vite.config.ts & Direct CLI Usage)
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a clean vocal sample and auto-fit all 7 CHIMERA physical voice extensions."
    )
    parser.add_argument("--audio", required=True, help="Path to clean vocal audio file (WAV/MP3/FLAC)")
    parser.add_argument("--max-sec", type=float, default=45.0, help="Max seconds to analyze (default: 45)")
    parser.add_argument("--out", default="", help="Optional path to save preset JSON")
    parser.add_argument("--compare-chimera", action="store_true", help="Compare MFCC distance and run physical auto-fit")
    parser.add_argument(
        "--fit-evals",
        type=int,
        default=65,
        help="Closed-loop physical optimizer evaluations (0 disables fitting; default: 65, high-precision: 140+)",
    )
    parser.add_argument("--no-fit", action="store_true", help="Disable closed-loop physical fitting (analytical only)")
    parser.add_argument("--workers", type=int, default=6, help="Parallel chimera.exe workers for auto-fitting (default: 6)")
    parser.add_argument("--n-probes", type=int, default=5, help="Number of steady vowel probes to extract (default: 5)")
    parser.add_argument(
        "--artifact-dir",
        default="",
        help="Optional directory for diagnostic artifacts (default: out/voice_match/auto_fit/<stem>)",
    )
    args = parser.parse_args()

    audio_path = Path(args.audio).resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    repo_root = Path.cwd()
    result, probes_meta, probes_segs, target_mfcc = analyze_target_voice(
        audio_path, max_sec=args.max_sec, n_probes=max(1, min(8, args.n_probes))
    )

    exe = find_chimera_exe(repo_root)
    if args.compare_chimera and exe is not None:
        scores = compare_against_chimera_bodies(exe, target_mfcc)
        if scores:
            result["chimera_mfcc_distance"] = scores
            result["chimera_preset"]["cli_body_by_timbre"] = min(scores, key=scores.get)

    do_fit = (not args.no_fit) and (args.fit_evals > 0) and (exe is not None) and len(probes_meta) > 0
    if do_fit:
        if args.artifact_dir:
            art_dir = Path(args.artifact_dir)
        else:
            art_dir = repo_root / "out" / "voice_match" / "auto_fit" / safe_slug(audio_path.stem)
        result = fit_physical_voice(
            chimera_exe=exe,
            repo_root=repo_root,
            result=result,
            probes=probes_meta,
            ref_segs=probes_segs,
            max_evals=args.fit_evals,
            artifact_dir=art_dir,
            workers=args.workers,
        )

    p = result["chimera_preset"]
    ac = result["acoustics"]
    print("\n================ CHIMERA VOICE PRESET v3 (Physical Auto-Fit) ================")
    print(f"Target Audio : {audio_path.name}")
    print(f"Pitch / VTL  : {ac['median_f0_hz']} Hz (MIDI {ac['median_midi']}) | Formants {ac['formants_hz']} (VTL={ac['vtl_ratio']})")
    print(f"Body Blend   : {p['body_blend']} (CLI: {p['cli_body']})")
    print(f"CustomBody   : {p['custom_body']}")
    print(f"Resonance    : {p['resonance']}")
    print(f"Glottis      : {p['glottis']}")
    print(f"SourcePatch  : {p['source']}")
    print(f"Piriform     : {p['piriform']}")
    print(f"LarynxExt    : {p['larynx_ext']}")
    print(f"GlottisExt   : {p['glottis_ext']}")
    print(f"OralAnatomy  : {p['oral_anatomy']}")
    print(f"WallExt      : {p['wall_ext']}")
    print(f"RadiationExt : {p['radiation_ext']}")
    print(f"NasalExt     : {p['nasal_ext']}")
    print(f"RegisterExt  : {p['register_ext']}")
    print(f"TongueExt    : {p['tongue_ext']}")
    print(f"ArticCal     : {p['artic_cal']}")
    print(f"AeroLoss     : {p['aero_loss']}")
    print(f"TractProfile : {p['tract_profile']}")
    print(f"MucosalWave  : {p['mucosal_wave']}")
    print(f"Expression   : {p['expression']}")
    if "auto_fit" in ac:
        af = ac["auto_fit"]
        print(
            f"Auto-Fit     : Loss {af['init_loss']:.4f} -> {af['fitted_loss']:.4f} "
            f"(MCD={af['mcd_db']:.2f} dB, LTAS={af['ltas_band_mae_db']:.2f} dB, "
            f"F1-3={af['formant_f123_pct_err']:.1f}%, WCorr={af['wave_corr']:.3f}, {af['elapsed_sec']}s)"
        )
        print(f"Artifacts    : {af['artifact_dir']}")
    print("=============================================================================\n")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

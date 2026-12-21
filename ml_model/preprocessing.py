"""
Audio and image preprocessing, quality scoring, deduplication, and spectrogram generation.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import noisereduce as nr
import numpy as np
from PIL import Image
from scipy.signal import butter, resample_poly, sosfiltfilt, stft
import soundfile as sf


TARGET_SR = 16000


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_image_phash(image_path: str | Path) -> Optional[str]:
    """Compute perceptual hash (pHash) hex string for an image."""
    try:
        with Image.open(image_path) as img:
            return str(imagehash.phash(img.convert("RGB")))
    except Exception:
        return None


def phash_distance(h1: str, h2: str) -> int:
    """Hamming distance between two pHash hex strings."""
    return imagehash.hex_to_hash(h1) - imagehash.hex_to_hash(h2)


def _bandpass_filter(
    y: np.ndarray, sr: int, lowcut: float = 100.0, highcut: float = 7500.0, order: int = 4
) -> np.ndarray:
    """Apply zero-phase Butterworth band-pass filter (100–7500 Hz)."""
    nyq = 0.5 * sr
    low = max(1e-3, lowcut / nyq)
    high = min(0.98, highcut / nyq)
    if low >= high or len(y) < 32:
        return y
    sos = butter(order, [low, high], btype="band", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def preprocess_audio(
    audio_path: str | Path,
    sr: int = TARGET_SR,
    window_sec: float = 5.0,
    hop_sec: float = 2.5,
) -> Dict[str, Any]:
    """
    Load, band-pass (100-7500 Hz), conservatively denoise (prop_decrease=0.6),
    compute quality/clipping/RMS metrics, and slice into 5s windows (2.5s hop).
    """
    try:
        y_raw, orig_sr = sf.read(str(audio_path), dtype="float32")
        if y_raw.ndim > 1:
            y_raw = np.mean(y_raw, axis=1)
        if orig_sr != sr and len(y_raw) > 0:
            gcd = int(np.gcd(orig_sr, sr))
            y_raw = resample_poly(y_raw, sr // gcd, orig_sr // gcd).astype(np.float32)
    except Exception:
        import librosa
        y_raw, orig_sr = librosa.load(str(audio_path), sr=sr, mono=True)
    if y_raw is None or len(y_raw) == 0:
        raise ValueError("Empty or unreadable audio file.")

    y_raw = y_raw.astype(np.float32)
    duration_s = float(len(y_raw) / sr)

    # Quality metrics on raw signal
    peak = float(np.max(np.abs(y_raw)))
    rms_raw = float(np.sqrt(np.mean(y_raw ** 2)))
    clipping_ratio = float(np.mean(np.abs(y_raw) >= 0.99))

    # Band-pass 100 - 7500 Hz
    y_bp = _bandpass_filter(y_raw, sr, lowcut=100.0, highcut=7500.0)

    # Conservative noise reduction
    try:
        if len(y_bp) > int(0.5 * sr) and rms_raw > 1e-6:
            y_denoised = nr.reduce_noise(
                y=y_bp,
                sr=sr,
                prop_decrease=0.6,
                stationary=True,
                n_jobs=1,
            ).astype(np.float32)
        else:
            y_denoised = y_bp
    except Exception:
        y_denoised = y_bp

    rms_clean = float(np.sqrt(np.mean(y_denoised ** 2)))
    noise_floor = float(np.sqrt(np.mean((y_bp - y_denoised) ** 2)) + 1e-8)
    snr_est_db = float(20.0 * np.log10((rms_clean + 1e-8) / noise_floor))

    # Quality score heuristic (0..1)
    rms_score = float(np.clip(rms_raw / 0.05, 0.0, 1.0))
    clip_penalty = float(np.clip(1.0 - clipping_ratio * 10.0, 0.0, 1.0))
    dur_score = float(np.clip(duration_s / 1.5, 0.2, 1.0))
    snr_score = float(np.clip((snr_est_db + 5.0) / 25.0, 0.1, 1.0))
    audio_quality_score = round(
        float(0.35 * rms_score + 0.25 * clip_penalty + 0.20 * dur_score + 0.20 * snr_score),
        4,
    )

    # 5s windowed slicing with 2.5s hop
    win_samples = int(window_sec * sr)
    hop_samples = int(hop_sec * sr)
    windows: List[Dict[str, Any]] = []

    if len(y_denoised) <= win_samples:
        windows.append(
            {
                "window_index": 0,
                "start_sec": 0.0,
                "end_sec": round(duration_s, 2),
                "samples": y_denoised,
            }
        )
    else:
        idx = 0
        start = 0
        while start < len(y_denoised):
            end = min(start + win_samples, len(y_denoised))
            seg = y_denoised[start:end]
            if len(seg) >= int(0.75 * sr) or idx == 0:
                windows.append(
                    {
                        "window_index": idx,
                        "start_sec": round(start / sr, 2),
                        "end_sec": round(end / sr, 2),
                        "samples": seg,
                    }
                )
                idx += 1
            if end == len(y_denoised):
                break
            start += hop_samples

    return {
        "sr": sr,
        "duration_s": round(duration_s, 3),
        "y_raw": y_raw,
        "y_denoised": y_denoised,
        "windows": windows,
        "metrics": {
            "peak_amplitude": round(peak, 4),
            "rms_raw": round(rms_raw, 5),
            "rms_denoised": round(rms_clean, 5),
            "clipping_ratio": round(clipping_ratio, 5),
            "snr_est_db": round(snr_est_db, 2),
            "quality_score": audio_quality_score,
            "num_windows": len(windows),
        },
    }


def _mel_filterbank(sr: int, n_fft: int = 1024, n_mels: int = 128, fmin: float = 80.0, fmax: float = 7800.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build a triangular mel filterbank matrix (n_mels, n_fft//2 + 1) and center freqs."""
    fmax = min(fmax, sr / 2.0)
    hz_to_mel = lambda hz: 2595.0 * np.log10(1.0 + hz / 700.0)
    mel_to_hz = lambda mel: 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(mels)
    fft_freqs = np.linspace(0, sr / 2.0, n_fft // 2 + 1)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (fft_freqs - left) / max(1e-6, center - left)
        down = (right - fft_freqs) / max(1e-6, right - center)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb, hz_pts[1:-1]


def generate_spectrograms(
    y_raw: np.ndarray,
    y_denoised: np.ndarray,
    sr: int,
    raw_out_path: str | Path,
    denoised_out_path: str | Path,
) -> Dict[str, Any]:
    """
    Generate raw and denoised mel-spectrogram PNGs and return high-energy
    frequency-time region summary for XAI.
    """
    raw_out = Path(raw_out_path)
    den_out = Path(denoised_out_path)
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    den_out.parent.mkdir(parents=True, exist_ok=True)

    n_fft = 1024
    hop = 256
    fb, mel_freqs = _mel_filterbank(sr, n_fft=n_fft, n_mels=128, fmin=80.0, fmax=min(7800.0, sr / 2.0))

    def _save_mel(y: np.ndarray, out_path: Path, title: str) -> np.ndarray:
        _, _, Zxx = stft(y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
        power = np.abs(Zxx) ** 2
        S = fb @ power
        S_db = 10.0 * np.log10(np.maximum(S, 1e-10))
        S_db = S_db - np.max(S_db)
        S_db = np.clip(S_db, -80.0, 0.0)

        dur = max(0.1, len(y) / sr)
        fig, ax = plt.subplots(figsize=(7.5, 3.0), dpi=130)
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")
        img = ax.imshow(
            S_db,
            origin="lower",
            aspect="auto",
            extent=[0.0, dur, float(mel_freqs[0]), float(mel_freqs[-1])],
            cmap="magma",
            vmin=-80.0,
            vmax=0.0,
        )
        ax.set_title(title, color="#e2e8f0", fontsize=10, pad=8)
        ax.set_xlabel("Time (s)", color="#94a3b8", fontsize=8)
        ax.set_ylabel("Frequency (Hz)", color="#94a3b8", fontsize=8)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
        cbar.ax.tick_params(colors="#94a3b8", labelsize=7)
        plt.tight_layout()
        fig.savefig(out_path, facecolor=fig.get_facecolor())
        plt.close(fig)
        return S_db

    _save_mel(y_raw, raw_out, "Raw Audio Mel-Spectrogram")
    S_den_db = _save_mel(y_denoised, den_out, "Denoised Mel-Spectrogram (100–7500 Hz, prop=0.6)")

    # High-energy frequency-time region summary
    mean_energy_per_band = np.mean(S_den_db, axis=1)
    peak_band_idx = int(np.argmax(mean_energy_per_band))
    peak_freq_hz = float(mel_freqs[peak_band_idx])

    # Active time frames (above -35 dB relative to peak)
    frame_max = np.max(S_den_db, axis=0)
    active_frames = np.where(frame_max > -35.0)[0]
    total_frames = max(1, S_den_db.shape[1])
    duration_s = len(y_denoised) / sr
    if len(active_frames) > 0:
        active_start_s = round(float(active_frames[0] / total_frames * duration_s), 2)
        active_end_s = round(float(active_frames[-1] / total_frames * duration_s), 2)
        active_ratio = round(float(len(active_frames) / total_frames), 3)
    else:
        active_start_s, active_end_s, active_ratio = 0.0, 0.0, 0.0

    return {
        "raw_spectrogram_path": str(raw_out),
        "denoised_spectrogram_path": str(den_out),
        "peak_frequency_hz": round(peak_freq_hz, 1),
        "active_time_window_sec": [active_start_s, active_end_s],
        "active_frame_ratio": active_ratio,
    }


def preprocess_image(
    image_path: str | Path,
    enhanced_out_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Validate image, compute brightness/contrast/blur quality metrics,
    and apply CLAHE low-light enhancement.
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Corrupt or unreadable image file.")

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray)) / 255.0
    contrast = float(np.std(gray)) / 128.0
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # CLAHE enhancement in LAB color space
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    lab_enh = cv2.merge((l_enh, a_ch, b_ch))
    enh_bgr = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2BGR)

    if enhanced_out_path is not None:
        out_p = Path(enhanced_out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_p), enh_bgr)

    # Quality score heuristic (0..1)
    bright_score = float(1.0 - abs(brightness - 0.48) * 1.4)
    bright_score = float(np.clip(bright_score, 0.1, 1.0))
    contrast_score = float(np.clip(contrast / 0.5, 0.1, 1.0))
    blur_score = float(np.clip(blur_var / 150.0, 0.1, 1.0))
    image_quality_score = round(
        float(0.35 * bright_score + 0.30 * contrast_score + 0.35 * blur_score),
        4,
    )

    enh_rgb = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB)
    pil_enhanced = Image.fromarray(enh_rgb)

    return {
        "pil_enhanced": pil_enhanced,
        "enhanced_path": str(enhanced_out_path) if enhanced_out_path else None,
        "width": int(img_bgr.shape[1]),
        "height": int(img_bgr.shape[0]),
        "metrics": {
            "brightness": round(brightness, 4),
            "contrast": round(contrast, 4),
            "blur_laplacian_var": round(blur_var, 2),
            "quality_score": image_quality_score,
        },
    }

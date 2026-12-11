# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Deterministic 48 kHz Audio-to-Physio DSP extractor & NEG-AV83-01/02 verifier."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from synapse.audio_physio.contracts import (
    MAX_BREATH_ZERO_CROSSING_ERR_MS,
    MAX_CLOCK_DRIFT_MS,
    MAX_RESPIRATION_HZ,
    MIN_RESPIRATION_HZ,
    MIN_VOICING_SEPARABILITY_AUC,
    STANDARD_AUDIO_SAMPLE_RATE_HZ,
    AudioClockSpec,
    AudioPhysioExtractionConfig,
    AudioPhysioVerificationReport,
    AutonomicPhysioFrame,
    AutonomicPhysioTrack,
)
from synapse.errors import AssetNotFoundError, ContractValidationError, QualityGateError


def load_wav_mono(path: str | Path) -> tuple[NDArray[np.float32], int]:
    """Load an uncompressed PCM WAV file as normalized mono float32 in ``[-1, 1]``."""
    src = Path(path)
    if not src.is_file():
        raise AssetNotFoundError(
            f"Audio WAV file not found: {src}",
            agent_fix_hint="Provide an existing 16/24/32-bit PCM WAV file.",
        )
    try:
        with wave.open(str(src), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise ContractValidationError(
            f"Failed to parse WAV file {src}: {exc}",
            agent_fix_hint="Provide a valid uncompressed PCM WAV file.",
        ) from exc

    if n_frames <= 0 or sr <= 0 or n_channels <= 0:
        raise ContractValidationError(
            f"Empty or malformed WAV stream at {src}.",
            agent_fix_hint="Provide a non-empty WAV recording with valid sample rate.",
        )

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= (1 << 23), signed - (1 << 24), signed)
        arr = signed.astype(np.float32) / float(1 << 23)
    else:
        raise ContractValidationError(
            f"Unsupported WAV sample width {sampwidth} bytes in {src}.",
            agent_fix_hint="Convert audio to 16-bit or 24-bit PCM WAV.",
        )

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(arr, dtype=np.float32), int(sr)


def save_wav_mono(
    path: str | Path,
    waveform: NDArray[np.float32],
    sample_rate_hz: int = STANDARD_AUDIO_SAMPLE_RATE_HZ,
) -> Path:
    """Write mono float32 waveform in ``[-1, 1]`` to a 16-bit PCM WAV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate_hz))
        wf.writeframes(pcm16.tobytes())
    return out


def resample_to_target_rate(
    waveform: NDArray[np.float32],
    src_sr: int,
    dst_sr: int = STANDARD_AUDIO_SAMPLE_RATE_HZ,
) -> tuple[NDArray[np.float32], int, int]:
    """Anti-aliased FFT-bandlimited resampling with exact RationalTime ratio."""
    wav = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if wav.size == 0 or not np.all(np.isfinite(wav)):
        raise ContractValidationError(
            "Input waveform must be non-empty and finite.",
            agent_fix_hint="Sanitize NaN/Inf samples before calling resample_to_target_rate.",
        )
    if src_sr <= 0 or dst_sr <= 0:
        raise ContractValidationError(
            f"Sample rates must be positive (src={src_sr}, dst={dst_sr}).",
            agent_fix_hint="Pass valid positive sample rates in Hz.",
        )
    g = math.gcd(int(dst_sr), int(src_sr))
    r_num = int(dst_sr) // g
    r_den = int(src_sr) // g
    if src_sr == dst_sr:
        return np.ascontiguousarray(wav, dtype=np.float32), r_num, r_den

    n_src = wav.size
    n_dst = max(1, round(n_src * (float(dst_sr) / float(src_sr))))
    spec = np.fft.rfft(wav)
    out_spec = np.zeros(n_dst // 2 + 1, dtype=np.complex128)
    copy_bins = min(spec.size, out_spec.size)
    out_spec[:copy_bins] = spec[:copy_bins]
    if copy_bins > 2:
        # Cosine roll-off over top 3% of Nyquist bins to suppress Gibbs ringing
        taper_n = max(2, round(0.03 * copy_bins))
        taper = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, taper_n)))
        out_spec[copy_bins - taper_n : copy_bins] *= taper
    resampled = np.fft.irfft(out_spec, n=n_dst) * (float(n_dst) / float(n_src))
    return np.ascontiguousarray(resampled, dtype=np.float32), r_num, r_den


def _estimate_f0_and_hnr(
    frame: NDArray[np.float64],
    sr: int,
    f0_min_hz: float,
    f0_max_hz: float,
) -> tuple[float, float, float]:
    """Estimate F0 (Hz), HNR (dB), and normalized periodic peak via autocorrelation."""
    centered = frame - float(np.mean(frame))
    energy = float(np.dot(centered, centered))
    if energy < 1e-10:
        return 0.0, -20.0, 0.0

    n = centered.size
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(centered, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n]
    r0 = float(acf[0])
    if r0 <= 1e-12:
        return 0.0, -20.0, 0.0

    min_lag = max(2, math.floor(sr / f0_max_hz))
    max_lag = min(n - 2, math.ceil(sr / f0_min_hz))
    if max_lag <= min_lag:
        return 0.0, -20.0, 0.0

    # Windowed-signal autocorrelation normalization compensates triangular bias
    lag_range = np.arange(min_lag, max_lag + 1, dtype=np.float64)
    norm_acf = (acf[min_lag : max_lag + 1] / r0) * (n / np.maximum(n - lag_range, 1.0))
    norm_acf = np.clip(norm_acf, -1.0, 0.9995)

    peak_offset = int(np.argmax(norm_acf))
    peak_val = float(norm_acf[peak_offset])
    lag = min_lag + peak_offset

    # Parabolic interpolation around peak for sub-sample pitch precision
    if 0 < peak_offset < norm_acf.size - 1:
        y0 = float(norm_acf[peak_offset - 1])
        y1 = peak_val
        y2 = float(norm_acf[peak_offset + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            lag_f = float(lag) + float(np.clip(delta, -0.5, 0.5))
        else:
            lag_f = float(lag)
    else:
        lag_f = float(lag)

    clamped_r = float(np.clip(peak_val, 1e-4, 0.999))
    hnr_db = float(np.clip(10.0 * math.log10(clamped_r / (1.0 - clamped_r)), -25.0, 40.0))
    f0_hz = float(sr / lag_f) if peak_val >= 0.35 else 0.0
    return f0_hz, hnr_db, peak_val


def _smooth_moving_avg(arr: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    """Zero-phase boxcar smoothing preserving array length."""
    if radius <= 0 or arr.size <= 2:
        return arr.copy()
    k = 2 * radius + 1
    kernel = np.ones(k, dtype=np.float64) / float(k)
    padded = np.pad(arr, radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _detect_envelope_zero_crossings(
    env: NDArray[np.float64],
    times_sec: NDArray[np.float64],
    min_gap_sec: float = 0.16,
) -> list[float]:
    """Detect rising midpoint-crossings of the aerodynamic breath envelope."""
    if env.size < 4:
        return []
    # Zero-phase smoothing suppresses carrier window jitter while preserving <= 2.5 Hz phase
    fps_est = 1.0 / max(float(np.median(np.diff(times_sec))), 1e-4)
    smooth = _smooth_moving_avg(env, max(1, round(fps_est * 0.03)))
    hi_val = float(np.percentile(smooth, 98))
    lo_val = float(np.percentile(smooth, 2))
    span = hi_val - lo_val
    if span < 1e-4:
        return []
    # Envelope midpoint is invariant to non-integer cycle truncation (e.g. 0.35 Hz over 4s)
    baseline = 0.5 * (hi_val + lo_val)
    centered = smooth - baseline
    crossings: list[float] = []
    for i in range(1, centered.size):
        prev_v = float(centered[i - 1])
        curr_v = float(centered[i])
        if prev_v <= 0.0 < curr_v:
            frac = (-prev_v) / max(curr_v - prev_v, 1e-12)
            t_cross = float(times_sec[i - 1] + frac * (times_sec[i] - times_sec[i - 1]))
            if not crossings or (t_cross - crossings[-1]) >= min_gap_sec:
                crossings.append(t_cross)
    return crossings


def extract_audio_physio_track(
    waveform: NDArray[np.float32],
    sample_rate_hz: int = STANDARD_AUDIO_SAMPLE_RATE_HZ,
    config: AudioPhysioExtractionConfig | None = None,
) -> AutonomicPhysioTrack:
    """Extract clock-locked respiratory, vocal-effort, laryngeal, and tremor curves.

    Enforces ``NEG-AV83-01`` fail-closed clock lock rejection (``ExitCode.CIRCUIT_BREAKER = 40``)
    when ``config.require_clock_lock`` is True and ``config.clock_locked`` is False.
    """
    cfg = config or AudioPhysioExtractionConfig()
    if cfg.require_clock_lock and not cfg.clock_locked:
        raise QualityGateError(
            "NEG-AV83-01 violation: AudioSampleClock is unlocked (clock_locked=False).",
            agent_fix_hint="Lock the 48 kHz AudioSampleClock before running Audio-to-Physio extraction.",
            details={"rule_id": "NEG-AV83-01", "clock_locked": False},
        )
    if cfg.require_clock_lock and cfg.assumed_sync_drift_ms > MAX_CLOCK_DRIFT_MS:
        raise QualityGateError(
            f"NEG-AV83-01 violation: sync_drift_ms={cfg.assumed_sync_drift_ms:.3f} exceeds {MAX_CLOCK_DRIFT_MS:.1f} ms.",
            agent_fix_hint="Resync audio timestamps to 48 kHz sample clock.",
            details={"rule_id": "NEG-AV83-01", "sync_drift_ms": cfg.assumed_sync_drift_ms},
        )

    wav_48k, r_num, r_den = resample_to_target_rate(
        waveform, src_sr=int(sample_rate_hz), dst_sr=cfg.target_sample_rate_hz
    )
    sr = cfg.target_sample_rate_hz
    n_samples = int(wav_48k.size)
    duration_sec = float(n_samples) / float(sr)
    n_frames = max(1, math.floor(duration_sec * cfg.output_fps))

    win_len = max(64, round((cfg.window_ms / 1000.0) * sr))
    if win_len % 2 == 1:
        win_len += 1
    half_win = win_len // 2
    hann = np.hanning(win_len).astype(np.float64)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))
    low_band = (freqs >= 80.0) & (freqs <= 1200.0)
    air_band = (freqs >= 2000.0) & (freqs <= 8000.0)
    full_band = freqs >= 80.0

    sample_indices = np.zeros(n_frames, dtype=np.int64)
    times_sec = np.zeros(n_frames, dtype=np.float64)
    rms_arr = np.zeros(n_frames, dtype=np.float64)
    air_energy = np.zeros(n_frames, dtype=np.float64)
    low_energy = np.zeros(n_frames, dtype=np.float64)
    flatness_arr = np.zeros(n_frames, dtype=np.float64)
    f0_arr = np.zeros(n_frames, dtype=np.float64)
    hnr_arr = np.zeros(n_frames, dtype=np.float64)
    periodicity_arr = np.zeros(n_frames, dtype=np.float64)

    wav64 = wav_48k.astype(np.float64)
    max_quant_drift_ms = 0.0

    for i in range(n_frames):
        exact_sample = (float(i) / cfg.output_fps) * float(sr)
        center = min(n_samples - 1, round(exact_sample))
        drift_ms = abs(float(center) - exact_sample) * 1000.0 / float(sr)
        if drift_ms > max_quant_drift_ms:
            max_quant_drift_ms = drift_ms
        sample_indices[i] = center
        times_sec[i] = float(center) / float(sr)

        start = center - half_win
        end = start + win_len
        seg = np.zeros(win_len, dtype=np.float64)
        src_s = max(0, start)
        src_e = min(n_samples, end)
        dst_s = src_s - start
        dst_e = dst_s + (src_e - src_s)
        if src_e > src_s:
            seg[dst_s:dst_e] = wav64[src_s:src_e]

        rms_arr[i] = float(math.sqrt(float(np.mean(seg * seg)) + 1e-12))
        wseg = seg * hann
        power = np.abs(np.fft.rfft(wseg)) ** 2 + 1e-18
        air_e = float(np.sum(power[air_band]))
        low_e = float(np.sum(power[low_band]))
        tot_e = float(np.sum(power[full_band])) + 1e-18
        air_energy[i] = math.sqrt(air_e)
        low_energy[i] = math.sqrt(low_e)

        p_air = power[air_band]
        geo = float(math.exp(float(np.mean(np.log(p_air)))))
        arith = float(np.mean(p_air)) + 1e-18
        flatness_arr[i] = float(np.clip(geo / arith, 0.0, 1.0))

        f0_hz, hnr_db, peak_r = _estimate_f0_and_hnr(wseg, sr, cfg.f0_min_hz, cfg.f0_max_hz)
        # Penalize noise-dominated windows so broadband hiss does not mimic high HNR
        harmonic_ratio = low_e / tot_e
        if harmonic_ratio < 0.25 and flatness_arr[i] > 0.35:
            hnr_db = min(hnr_db, -4.0)
            f0_hz = 0.0
            peak_r = min(peak_r, 0.2)
        f0_arr[i] = f0_hz
        hnr_arr[i] = hnr_db
        periodicity_arr[i] = peak_r

    # Normalized respiratory airflow envelope: broadband RMS ensures breath phase
    # zero-crossings remain invariant across voiced/unvoiced timbre switches
    rms_peak = max(float(np.percentile(rms_arr, 98)), 1e-6)
    rms_norm = np.clip(rms_arr / rms_peak, 0.0, 1.0)
    airflow_env = rms_norm

    # Zero-crossings of breath airflow envelope
    zero_crossings = _detect_envelope_zero_crossings(airflow_env, times_sec)

    # Estimate instantaneous respiration rate from crossing intervals
    if len(zero_crossings) >= 2:
        periods = np.diff(np.asarray(zero_crossings, dtype=np.float64))
        med_period = float(np.median(periods))
        base_resp_hz = float(
            np.clip(1.0 / max(med_period, 1e-3), MIN_RESPIRATION_HZ, MAX_RESPIRATION_HZ)
        )
    else:
        base_resp_hz = 0.28

    # Smooth envelope derivative determines inhale vs exhale phase
    env_smooth = _smooth_moving_avg(airflow_env, max(1, round(cfg.output_fps * 0.03)))
    env_mean = float(np.mean(env_smooth))
    is_inhale_arr = env_smooth >= env_mean
    inhale_duty = float(np.clip(np.mean(is_inhale_arr), 0.15, 0.85))

    # Voicing effort: combines HNR sigmoid + harmonic low-band ratio + amplitude
    hnr_prob = 1.0 / (1.0 + np.exp(-(hnr_arr - 2.5) / 2.2))
    harm_share = low_energy / (low_energy + air_energy + 1e-9)
    vocal_effort = np.clip(
        hnr_prob * (0.35 + 0.65 * harm_share) * np.sqrt(np.clip(rms_norm, 0.0, 1.0)),
        0.0,
        1.0,
    )

    # F0 jitter & RMS shimmer -> autonomic tremor intensity
    f0_ref = float(np.median(f0_arr[f0_arr > 0.0])) if np.any(f0_arr > 0.0) else 150.0
    frames: list[AutonomicPhysioFrame] = []
    for i in range(n_frames):
        # Local respiration rate from nearest zero-crossing interval
        if len(zero_crossings) >= 2:
            t_cur = float(times_sec[i])
            local_hz = base_resp_hz
            for k in range(len(zero_crossings) - 1):
                if zero_crossings[k] <= t_cur <= zero_crossings[k + 1]:
                    local_hz = float(
                        np.clip(
                            1.0 / max(zero_crossings[k + 1] - zero_crossings[k], 1e-3),
                            MIN_RESPIRATION_HZ,
                            MAX_RESPIRATION_HZ,
                        )
                    )
                    break
        else:
            local_hz = base_resp_hz

        depth = float(np.clip(env_smooth[i], 0.0, 1.0))
        sternum_lift = float(np.clip(depth * 0.024, 0.0, 0.045))
        diaphragm = float(np.clip(depth * (1.0 - 0.18 * (local_hz / MAX_RESPIRATION_HZ)), 0.0, 1.0))

        # Larynx shifts up with high pitch / effort, drops slightly on low-pitch sigh
        ve = float(vocal_effort[i])
        f0_i = float(f0_arr[i])
        pitch_norm = (f0_i - f0_ref) / max(f0_ref, 50.0) if f0_i > 0.0 else 0.0
        larynx_mm = float(
            np.clip(pitch_norm * 7.5 + ve * 3.0 - (1.0 - ve) * depth * 1.5, -10.0, 14.0)
        )
        scm_tension = float(
            np.clip(
                0.45 * ve + 0.35 * depth + 0.20 * (local_hz / MAX_RESPIRATION_HZ),
                0.0,
                1.0,
            )
        )
        jaw_open = float(np.clip(0.55 * depth + 0.45 * ve, 0.0, 1.0))

        # Local jitter/shimmer tremor over 5-frame neighborhood
        lo = max(0, i - 2)
        hi = min(n_frames, i + 3)
        rms_win = rms_norm[lo:hi]
        shimmer = float(np.std(rms_win) / (float(np.mean(rms_win)) + 0.05))
        f0_win = f0_arr[lo:hi]
        voiced_win = f0_win[f0_win > 0.0]
        jitter = (
            float(np.std(voiced_win) / (float(np.mean(voiced_win)) + 1.0))
            if voiced_win.size >= 2
            else 0.0
        )
        tremor = float(np.clip(1.6 * jitter + 0.65 * shimmer, 0.0, 1.0))

        frames.append(
            AutonomicPhysioFrame(
                frame_index=i,
                sample_index=int(sample_indices[i]),
                time_sec=float(times_sec[i]),
                respiration_rate_hz=local_hz,
                inhale_duty_ratio=inhale_duty,
                breath_depth=depth,
                thoracic_sternum_lift_m=sternum_lift,
                abdominal_diaphragm_expand=diaphragm,
                f0_hz=f0_i,
                hnr_db=float(hnr_arr[i]),
                vocal_effort=ve,
                larynx_vertical_shift_mm=larynx_mm,
                scm_neck_tension=scm_tension,
                jaw_breath_aperture=jaw_open,
                tremor_intensity=tremor,
                airflow_envelope=float(airflow_env[i]),
                is_inhale=bool(is_inhale_arr[i]),
            )
        )

    clock = AudioClockSpec(
        sample_rate_hz=sr,
        source_sample_rate_hz=int(sample_rate_hz),
        num_samples=n_samples,
        fps=cfg.output_fps,
        clock_locked=cfg.clock_locked,
        sync_drift_ms=max(cfg.assumed_sync_drift_ms, max_quant_drift_ms),
        rational_num=r_num,
        rational_den=r_den,
    )
    return AutonomicPhysioTrack(
        character_id=cfg.character_id,
        clock=clock,
        frames=frames,
        detected_zero_crossings_sec=zero_crossings,
    )


def compute_roc_auc(scores: NDArray[np.float64], labels: NDArray[np.bool_]) -> float:
    """Compute exact Mann-Whitney ROC-AUC in ``[0, 1]`` with tie averaging."""
    pos = scores[labels]
    neg = scores[~labels]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0)) + 0.5 * float(np.sum(diff == 0.0))
    return wins / float(pos.size * neg.size)


def verify_audio_physio_track(
    track: AutonomicPhysioTrack,
    *,
    gt_zero_crossings_sec: list[float] | None = None,
    gt_voiced_mask: list[bool] | None = None,
    raise_on_fail: bool = False,
) -> AudioPhysioVerificationReport:
    """Verify NEG-AV83-01 (lock + breath phase <= 12 ms) and NEG-AV83-02 (AUC >= 0.92)."""
    violations: list[str] = []

    if not track.clock.clock_locked:
        violations.append("NEG-AV83-01: AudioSampleClock is unlocked (clock_locked=False).")
    if track.clock.sync_drift_ms > MAX_CLOCK_DRIFT_MS:
        violations.append(
            f"NEG-AV83-01: sync_drift_ms={track.clock.sync_drift_ms:.3f} > {MAX_CLOCK_DRIFT_MS:.1f} ms."
        )
    if not track.frames:
        violations.append("NEG-AV83-01: track contains zero frames.")

    zc_err_ms: float | None = None
    if gt_zero_crossings_sec is not None and len(gt_zero_crossings_sec) > 0:
        det = np.asarray(track.detected_zero_crossings_sec, dtype=np.float64)
        if det.size == 0:
            zc_err_ms = 999.0
            violations.append("NEG-AV83-01: no breath zero-crossings detected.")
        else:
            errs = [float(np.min(np.abs(det - gt_t))) * 1000.0 for gt_t in gt_zero_crossings_sec]
            zc_err_ms = float(np.mean(errs))
            if zc_err_ms > MAX_BREATH_ZERO_CROSSING_ERR_MS:
                violations.append(
                    f"NEG-AV83-01: breath zero-crossing error {zc_err_ms:.2f} ms > "
                    f"{MAX_BREATH_ZERO_CROSSING_ERR_MS:.1f} ms."
                )

    ve_arr = np.array([f.vocal_effort for f in track.frames], dtype=np.float64)
    ve_std = float(np.std(ve_arr)) if ve_arr.size else 0.0
    resp_mean = (
        float(np.mean([f.respiration_rate_hz for f in track.frames])) if track.frames else 0.0
    )

    auc_val: float | None = None
    if gt_voiced_mask is not None:
        if len(gt_voiced_mask) != len(track.frames):
            raise ContractValidationError(
                f"gt_voiced_mask length ({len(gt_voiced_mask)}) != track frames ({len(track.frames)}).",
                agent_fix_hint="Provide one boolean voicing ground-truth label per track frame.",
            )
        labels = np.asarray(gt_voiced_mask, dtype=np.bool_)
        if np.any(labels) and np.any(~labels):
            auc_val = compute_roc_auc(ve_arr, labels)
            if ve_std < 1e-4:
                violations.append(
                    "NEG-AV83-02: constant vocal_effort output detected (degenerate extractor)."
                )
            if auc_val < MIN_VOICING_SEPARABILITY_AUC:
                violations.append(
                    f"NEG-AV83-02: voicing separability AUC {auc_val:.4f} < "
                    f"{MIN_VOICING_SEPARABILITY_AUC:.2f}."
                )

    report = AudioPhysioVerificationReport(
        passed=len(violations) == 0,
        clock_locked=track.clock.clock_locked,
        sync_drift_ms=track.clock.sync_drift_ms,
        breath_zero_crossing_err_ms=zc_err_ms,
        voicing_separability_auc=auc_val,
        mean_respiration_rate_hz=resp_mean,
        vocal_effort_std=ve_std,
        violations=violations,
    )
    if raise_on_fail and not report.passed:
        raise QualityGateError(
            "; ".join(violations),
            agent_fix_hint="Inspect AudioSampleClock lock, breath envelope SNR, and F0/HNR thresholds.",
            details=report.model_dump(mode="json"),
        )
    return report


def synthesize_deterministic_dsp_probe(
    kind: Literal["breath_slow", "pant_fast", "voiced_sigh", "mixed_breath_vocal"],
    *,
    duration_sec: float = 4.0,
    breath_hz: float = 0.5,
    f0_hz: float = 165.0,
    sample_rate_hz: int = STANDARD_AUDIO_SAMPLE_RATE_HZ,
    seed: int = 42,
) -> tuple[NDArray[np.float32], list[float], list[bool]]:
    """Generate deterministic acoustic test signals for unit tests & CPU bench probes.

    Returns ``(waveform_float32, gt_rising_zero_crossings_sec, gt_voiced_mask_at_60fps)``.
    Strictly for offline DSP benchmarking — never used as a serving model mock.
    """
    sr = int(sample_rate_hz)
    n = max(1, round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(seed)

    # Create bandpass 2.5-6.5 kHz aerodynamic turbulence noise via FFT filter
    white = rng.standard_normal(n)
    w_spec = np.fft.rfft(white)
    w_freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    bp = (w_freqs >= 2400.0) & (w_freqs <= 6800.0)
    air_noise = np.fft.irfft(w_spec * bp, n=n)
    air_noise = air_noise / (float(np.std(air_noise)) + 1e-9)

    # Periodic respiratory envelope with known rising mid-level crossings at t = k / breath_hz
    phase = 2.0 * math.pi * breath_hz * t
    env = 0.12 + 0.88 * (0.5 + 0.5 * np.sin(phase))
    # Rising mean-crossing of sin(2*pi*f*t) occurs at t = k / f for k >= 1
    k_max = math.floor((duration_sec - 0.15) * breath_hz)
    gt_zc = [float(k) / float(breath_hz) for k in range(1, k_max + 1)]

    # Harmonic vocal fold excitation (glottal pulse train approximation, unit RMS)
    harm = (
        0.55 * np.sin(2.0 * math.pi * f0_hz * t)
        + 0.28 * np.sin(2.0 * math.pi * 2.0 * f0_hz * t)
        + 0.14 * np.sin(2.0 * math.pi * 3.0 * f0_hz * t)
        + 0.06 * np.sin(2.0 * math.pi * 4.0 * f0_hz * t)
    )
    harm = harm / (float(np.std(harm)) + 1e-9)

    n_frames_60 = max(1, math.floor(duration_sec * 60.0))
    frame_t = np.arange(n_frames_60, dtype=np.float64) / 60.0

    if kind in ("breath_slow", "pant_fast"):
        sig = 0.35 * env * air_noise
        gt_voiced = [False] * n_frames_60
    elif kind == "voiced_sigh":
        sig = 0.35 * env * (0.95 * harm + 0.15 * air_noise)
        gt_voiced = [True] * n_frames_60
    else:
        # Alternating unvoiced breath cycles & voiced vocal cycles with matched carrier RMS
        voiced_gate = (np.sin(2.0 * math.pi * 0.5 * breath_hz * t) < 0.0).astype(np.float64)
        voiced_carrier = 0.96 * harm + 0.12 * air_noise
        voiced_carrier = voiced_carrier / (float(np.std(voiced_carrier)) + 1e-9)
        sig = 0.35 * env * ((1.0 - voiced_gate) * air_noise + voiced_gate * voiced_carrier)
        gt_voiced = [bool(math.sin(2.0 * math.pi * 0.5 * breath_hz * ft) < 0.0) for ft in frame_t]

    peak = max(float(np.max(np.abs(sig))), 1e-6)
    wav = np.ascontiguousarray((0.85 * sig / peak), dtype=np.float32)
    return wav, gt_zc, gt_voiced


__all__ = [
    "compute_roc_auc",
    "extract_audio_physio_track",
    "load_wav_mono",
    "resample_to_target_rate",
    "save_wav_mono",
    "synthesize_deterministic_dsp_probe",
    "verify_audio_physio_track",
]

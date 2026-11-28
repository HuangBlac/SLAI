from __future__ import annotations

import audioop
import math
from pathlib import Path
import wave


def analyze_wav(path: Path) -> dict:
    """Return transparent waveform measurements for a PCM WAV recording."""
    try:
        with wave.open(str(path), "rb") as wav:
            channels, width, rate, frames = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
            compressed = wav.getcomptype() != "NONE"
            raw = wav.readframes(frames)
        if compressed:
            raise ValueError("compressed WAV is unsupported")
        mono = audioop.tomono(raw, width, 0.5, 0.5) if channels > 1 else raw
        rms = audioop.rms(mono, width)
        peak = audioop.max(mono, width)
        full_scale = float((1 << (8 * width - 1)) - 1)
        duration = frames / rate if rate else 0.0
        frame_size = max(1, int(rate * 0.02)) * width
        energies = [audioop.rms(mono[offset:offset + frame_size], width) for offset in range(0, len(mono), frame_size)]
        active = sum(value > max(1, peak * 0.04) for value in energies)
        zcr = audioop.cross(mono, width) / max(1, frames - 1)
        rms_dbfs = 20 * math.log10(max(rms, 1) / full_scale)
        dynamic_db = 20 * math.log10(max(energies, default=1) / max(min((x for x in energies if x > 0), default=1), 1))
        evidence = (f"时长 {duration:.2f}s；RMS {rms_dbfs:.1f} dBFS；峰值 {peak / full_scale:.2f}；"
                    f"活跃帧 {active / max(1, len(energies)):.0%}；零交叉率 {zcr:.3f}；能量动态范围 {dynamic_db:.1f} dB。")
        return {"status": "ok", "duration_seconds": round(duration, 3), "sample_rate_hz": rate,
                "channels": channels, "rms_dbfs": round(rms_dbfs, 2), "peak_ratio": round(peak / full_scale, 4),
                "active_frame_ratio": round(active / max(1, len(energies)), 4), "zero_crossing_rate": round(zcr, 4),
                "energy_dynamic_range_db": round(dynamic_db, 2), "description": evidence}
    except (OSError, EOFError, ValueError, wave.Error) as exc:
        return {"status": "unavailable", "reason": str(exc)}

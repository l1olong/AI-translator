"""Windows audio device enumeration (WASAPI loopback capture & output playback)."""

from __future__ import annotations

import logging

from voxflow.models import AudioDeviceInfo

logger = logging.getLogger(__name__)


def _strip_loopback_suffix(name: str) -> str:
    return name.replace(" [Loopback]", "").strip()


def list_loopback_devices() -> list[AudioDeviceInfo]:
    """List Windows WASAPI loopback devices (capture system output audio, NOT mic)."""
    devices: list[AudioDeviceInfo] = []
    try:
        import pyaudiowpatch as pyaudio
    except ImportError:
        logger.error("PyAudioWPatch is not installed.")
        return devices

    pa = pyaudio.PyAudio()
    try:
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            logger.warning("WASAPI host API not available.")
            return devices

        default_out_idx = wasapi_info.get("defaultOutputDevice", -1)
        default_out_name = ""
        if default_out_idx >= 0:
            try:
                default_out_name = pa.get_device_info_by_index(default_out_idx).get("name", "")
            except Exception:
                pass

        for idx in range(pa.get_device_count()):
            try:
                info = pa.get_device_info_by_index(idx)
            except Exception:
                continue
            if not info.get("isLoopbackDevice", False):
                continue
            name = str(info.get("name", f"Loopback {idx}"))
            clean_name = _strip_loopback_suffix(name)
            is_default = bool(default_out_name) and clean_name == default_out_name.strip()
            devices.append(
                AudioDeviceInfo(
                    id=f"loopback:{idx}:{name}",
                    name=clean_name,
                    kind="loopback",
                    sample_rate=int(info.get("defaultSampleRate", 48000)),
                    channels=max(1, int(info.get("maxInputChannels", 2))),
                    is_default=is_default,
                    hostapi_name="WASAPI Loopback",
                    index=idx,
                )
            )
    finally:
        pa.terminate()
    return devices


def list_output_devices() -> list[AudioDeviceInfo]:
    """List Windows output playback devices (headphones/speakers) for TTS via sounddevice."""
    devices: list[AudioDeviceInfo] = []
    try:
        import sounddevice as sd
    except ImportError:
        logger.error("sounddevice is not installed.")
        return devices

    try:
        hostapis = sd.query_hostapis()
        all_devs = sd.query_devices()
        default_out = sd.default.device[1] if isinstance(sd.default.device, (list, tuple)) else -1

        # Prefer WASAPI output devices to match loopback naming cleanly; fall back to MME/DirectSound
        wasapi_indices = [i for i, h in enumerate(hostapis) if "WASAPI" in h.get("name", "").upper()]
        preferred_api = wasapi_indices[0] if wasapi_indices else None
        api_default_out = (
            int(hostapis[preferred_api].get("default_output_device", -1))
            if preferred_api is not None
            else default_out
        )
        effective_default = api_default_out if api_default_out >= 0 else default_out

        seen_names: set[str] = set()
        for api_filter in ([preferred_api, None] if preferred_api is not None else [None]):
            for idx, dev in enumerate(all_devs):
                if int(dev.get("max_output_channels", 0)) <= 0:
                    continue
                if api_filter is not None and dev.get("hostapi") != api_filter:
                    continue
                name = str(dev.get("name", f"Output {idx}")).strip()
                if name in seen_names:
                    continue
                seen_names.add(name)
                api_name = hostapis[dev["hostapi"]]["name"] if 0 <= dev["hostapi"] < len(hostapis) else ""
                is_default = idx == effective_default
                devices.append(
                    AudioDeviceInfo(
                        id=f"output:{idx}:{name}",
                        name=name,
                        kind="output",
                        sample_rate=int(dev.get("default_samplerate", 48000)),
                        channels=int(dev.get("max_output_channels", 2)),
                        is_default=is_default,
                        hostapi_name=api_name,
                        index=idx,
                    )
                )
            if devices:
                break
    except Exception as exc:
        logger.error("Failed to enumerate output devices: %s", exc)
    return devices


def find_loopback_by_name(name: str) -> AudioDeviceInfo | None:
    devs = list_loopback_devices()
    if not devs:
        return None
    if not name:
        for d in devs:
            if d.is_default:
                return d
        return devs[0]
    target = _strip_loopback_suffix(name).lower()
    for d in devs:
        if _strip_loopback_suffix(d.name).lower() == target:
            return d
    for d in devs:
        if target in d.name.lower():
            return d
    for d in devs:
        if d.is_default:
            return d
    return devs[0]


def find_output_by_name(name: str) -> AudioDeviceInfo | None:
    devs = list_output_devices()
    if not devs:
        return None
    if not name:
        for d in devs:
            if d.is_default:
                return d
        return devs[0]
    target = name.strip().lower()
    for d in devs:
        if d.name.strip().lower() == target:
            return d
    for d in devs:
        if target in d.name.lower():
            return d
    for d in devs:
        if d.is_default:
            return d
    return devs[0]


def is_same_physical_device(capture_name: str, playback_name: str) -> bool:
    """Heuristic check if WASAPI loopback and TTS playback point to the same endpoint."""
    cap = find_loopback_by_name(capture_name)
    out = find_output_by_name(playback_name)
    if cap is None or out is None:
        return True
    a = _strip_loopback_suffix(cap.name).lower()
    b = out.name.strip().lower()
    return a == b or a in b or b in a

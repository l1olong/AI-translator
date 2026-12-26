"""Verify Windows WASAPI loopback capture & output device enumeration."""

from __future__ import annotations

import time

from voxflow.audio.capture import WasapiLoopbackCapture
from voxflow.audio.devices import is_same_physical_device, list_loopback_devices, list_output_devices


def main() -> None:
    loopbacks = list_loopback_devices()
    outputs = list_output_devices()
    print(f"Found {len(loopbacks)} WASAPI loopback device(s):")
    for d in loopbacks:
        print(f"  - [{d.index}] {d.name} | {d.sample_rate}Hz {d.channels}ch | default={d.is_default}")
    print(f"Found {len(outputs)} output device(s):")
    for d in outputs:
        print(f"  - [{d.index}] {d.name} | {d.sample_rate}Hz {d.channels}ch | api={d.hostapi_name} | default={d.is_default}")

    if not loopbacks:
        print("WARN: No WASAPI loopback devices found (expected if no audio endpoints active).")
        return

    print(f"Same default physical device? {is_same_physical_device('', '')}")

    levels: list[float] = []
    errors: list[str] = []
    cap = WasapiLoopbackCapture(on_level=lambda l: levels.append(l), on_error=lambda e: errors.append(e))
    cap.start()
    time.sleep(0.6)
    frames_received = cap.frame_queue.qsize()
    active = cap.active_device
    cap.stop()
    print(f"Loopback active={active.name if active else None} | frames_received={frames_received} | errors={errors}")
    assert not errors, f"Capture errors: {errors}"
    print("OK: WASAPI loopback test passed.")


if __name__ == "__main__":
    main()

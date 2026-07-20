"""Render raw waveform JSON as a diagnostic image bundle for Qwen-VL.

Input format:
{
  "channels": [
    {"name": "ECG_II", "values": [0.1, 0.2], "sample_rate_hz": 500,
     "unit": "mV", "y_min": -2.5, "y_max": 2.5}
  ],
  "trend_channels": [
    {"name": "MAP", "values": [70, 62], "sample_rate_hz": 1,
     "unit": "mmHg", "y_min": 20, "y_max": 140}
  ]
}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from waveqa.rendering import WaveformChannel, render_diagnostic_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--short-window-sec", type=float, default=10.0)
    parser.add_argument("--long-window-sec", type=float, default=60.0)
    parser.add_argument("--trend-window-sec", type=float, default=600.0)
    parser.add_argument("--theme", choices=["light", "monitor"], default="light")
    args = parser.parse_args()
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    channels = [WaveformChannel(**channel) for channel in payload["channels"]]
    trend_channels = [
        WaveformChannel(**channel) for channel in payload.get("trend_channels", [])
    ]
    bundle = render_diagnostic_bundle(
        channels,
        args.output_prefix,
        trend_channels=trend_channels,
        short_window_sec=args.short_window_sec,
        context_window_sec=args.long_window_sec,
        trend_window_sec=args.trend_window_sec,
        theme=args.theme,
    )
    print(
        json.dumps(
            {
                "short_waveform": str(bundle.short_waveform),
                "context_waveform": str(bundle.context_waveform),
                "numeric_trend": str(bundle.numeric_trend) if bundle.numeric_trend else None,
            }
        )
    )


if __name__ == "__main__":
    main()

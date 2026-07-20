from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class WaveformChannel:
    name: str
    values: Sequence[float | None]
    sample_rate_hz: float
    unit: str = ""
    y_min: float | None = None
    y_max: float | None = None

    def tail(self, duration_sec: float) -> "WaveformChannel":
        count = max(1, round(duration_sec * self.sample_rate_hz))
        return WaveformChannel(
            name=self.name,
            values=self.values[-count:],
            sample_rate_hz=self.sample_rate_hz,
            unit=self.unit,
            y_min=self.y_min,
            y_max=self.y_max,
        )


@dataclass(frozen=True)
class DiagnosticImageBundle:
    short_waveform: Path
    context_waveform: Path
    numeric_trend: Path | None = None


def _finite(values: Sequence[float | None]) -> list[float]:
    return [float(value) for value in values if value is not None and math.isfinite(float(value))]


def _range(channel: WaveformChannel) -> tuple[float, float]:
    valid = sorted(_finite(channel.values))
    if channel.y_min is not None and channel.y_max is not None:
        return channel.y_min, channel.y_max
    if not valid:
        return 0.0, 1.0
    low = valid[int(0.01 * (len(valid) - 1))]
    high = valid[int(0.99 * (len(valid) - 1))]
    if channel.y_min is not None:
        low = channel.y_min
    if channel.y_max is not None:
        high = channel.y_max
    if high <= low:
        padding = max(abs(low) * 0.05, 1.0)
        low, high = low - padding, high + padding
    else:
        padding = (high - low) * 0.05
        low, high = low - padding, high + padding
    return low, high


def _envelope_points(
    values: Sequence[float | None],
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    low: float,
    high: float,
) -> list[tuple[int, int, int]]:
    width = max(1, x1 - x0)
    bins: list[list[float]] = [[] for _ in range(width)]
    length = max(1, len(values))
    for index, value in enumerate(values):
        if value is None or not math.isfinite(float(value)):
            continue
        pixel = min(width - 1, int(index * width / length))
        bins[pixel].append(float(value))

    def y(value: float) -> int:
        clipped = min(high, max(low, value))
        return round(y1 - (clipped - low) / (high - low) * (y1 - y0))

    points = []
    for offset, bucket in enumerate(bins):
        if bucket:
            points.append((x0 + offset, y(min(bucket)), y(max(bucket))))
    return points


def render_waveform(
    channels: Sequence[WaveformChannel],
    output_path: str | Path,
    *,
    width: int = 1600,
    panel_height: int = 300,
    theme: str = "light",
    title: str | None = None,
) -> Path:
    if not channels:
        raise ValueError("at least one waveform channel is required")
    if theme not in {"light", "monitor"}:
        raise ValueError("theme must be 'light' or 'monitor'")
    margin_left, margin_right, margin_top, margin_bottom = 110, 35, 55, 45
    header = 45 if title else 0
    height = header + len(channels) * panel_height
    background = "white" if theme == "light" else "black"
    foreground = "#202020" if theme == "light" else "#e8e8e8"
    grid = "#dddddd" if theme == "light" else "#333333"
    colors = ["#1479c9", "#d33f49", "#1b9e77", "#f0ad00"] if theme == "light" else [
        "#38e54d",
        "#ff4d4d",
        "#4dd7ff",
        "#ffd43b",
    ]
    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    if title:
        draw.text((margin_left, 14), title, fill=foreground)
    for panel_index, channel in enumerate(channels):
        top = header + panel_index * panel_height
        x0, x1 = margin_left, width - margin_right
        y0, y1 = top + margin_top, top + panel_height - margin_bottom
        low, high = _range(channel)
        for tick in range(6):
            x = round(x0 + (x1 - x0) * tick / 5)
            draw.line((x, y0, x, y1), fill=grid, width=1)
        for tick in range(5):
            y = round(y0 + (y1 - y0) * tick / 4)
            draw.line((x0, y, x1, y), fill=grid, width=1)
        draw.rectangle((x0, y0, x1, y1), outline=foreground, width=1)
        duration = len(channel.values) / channel.sample_rate_hz if channel.sample_rate_hz else 0
        label = f"{channel.name}  [{channel.unit}]  {channel.sample_rate_hz:g} Hz"
        draw.text((x0, top + 18), label, fill=foreground)
        draw.text((8, y0), f"{high:.2f}", fill=foreground)
        draw.text((8, y1 - 10), f"{low:.2f}", fill=foreground)
        draw.text((x0, y1 + 14), f"-{duration:.1f} s", fill=foreground)
        draw.text((x1 - 30, y1 + 14), "0 s", fill=foreground)
        envelope = _envelope_points(channel.values, x0, x1, y0, y1, low, high)
        color = colors[panel_index % len(colors)]
        previous: tuple[int, int] | None = None
        for x, y_low, y_high in envelope:
            draw.line((x, y_low, x, y_high), fill=color, width=1)
            current = (x, round((y_low + y_high) / 2))
            if previous is not None:
                draw.line((*previous, *current), fill=color, width=2)
            previous = current
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG", optimize=True)
    return target


def render_multiscale(
    channels: Sequence[WaveformChannel],
    output_prefix: str | Path,
    *,
    short_window_sec: float = 10.0,
    long_window_sec: float = 60.0,
    theme: str = "light",
) -> tuple[Path, Path]:
    prefix = Path(output_prefix)
    short_path = prefix.with_name(prefix.name + "_short.png")
    long_path = prefix.with_name(prefix.name + "_long.png")
    render_waveform(
        [channel.tail(short_window_sec) for channel in channels],
        short_path,
        theme=theme,
        title=f"Diagnostic short window: T0-{short_window_sec:g} s to T0",
    )
    render_waveform(
        [channel.tail(long_window_sec) for channel in channels],
        long_path,
        theme=theme,
        title=f"Diagnostic context window: T0-{long_window_sec:g} s to T0",
    )
    return short_path, long_path


def render_diagnostic_bundle(
    waveform_channels: Sequence[WaveformChannel],
    output_prefix: str | Path,
    *,
    trend_channels: Sequence[WaveformChannel] = (),
    short_window_sec: float = 10.0,
    context_window_sec: float = 60.0,
    trend_window_sec: float = 600.0,
    theme: str = "light",
) -> DiagnosticImageBundle:
    """Render the standard pre-T0 image bundle consumed by Qwen-VL."""

    short_path, context_path = render_multiscale(
        waveform_channels,
        output_prefix,
        short_window_sec=short_window_sec,
        long_window_sec=context_window_sec,
        theme=theme,
    )
    trend_path: Path | None = None
    if trend_channels:
        prefix = Path(output_prefix)
        trend_path = prefix.with_name(prefix.name + "_trend.png")
        render_waveform(
            [channel.tail(trend_window_sec) for channel in trend_channels],
            trend_path,
            panel_height=220,
            theme=theme,
            title=f"Numeric trend: T0-{trend_window_sec:g} s to T0",
        )
    return DiagnosticImageBundle(
        short_waveform=short_path,
        context_waveform=context_path,
        numeric_trend=trend_path,
    )

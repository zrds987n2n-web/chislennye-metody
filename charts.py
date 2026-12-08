"""Построение статических SVG-графиков средствами стандартной библиотеки."""

from html import escape
from math import log10
from pathlib import Path

COLORS = ("#1868ad", "#bb4508", "#16835c")


def chart(path: Path, title, labels, x_ticks, y_ticks, series, *, bars=False):
    left, top, width, height = 88, 55, 640, 275
    right, bottom = left + width, top + height

    def x(value):
        return left + width * (value - x_ticks[0][0]) / (x_ticks[-1][0] - x_ticks[0][0])

    def y(value):
        return bottom - height * (value - y_ticks[0][0]) / (y_ticks[-1][0] - y_ticks[0][0])

    def label(px, py, value, anchor="middle"):
        return f'<text x="{px}" y="{py}" text-anchor="{anchor}">{escape(value)}</text>'

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="420" viewBox="0 0 760 420" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="760" height="420" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#192d3e">',
        '<g font-size="18" font-weight="bold">',
        label(380, 28, title),
        "</g>",
    ]
    for value, name in x_ticks:
        px = x(value)
        svg.append(f'<path d="M {px} {top} V {bottom}" stroke="#e1e8ed"/>')
        svg.append(label(px, bottom + 19, name))
    for value, name in y_ticks:
        py = y(value)
        svg.append(f'<path d="M {left} {py} H {right}" stroke="#e1e8ed"/>')
        svg.append(label(left - 9, py + 4, name, "end"))
    svg.extend([
        f'<path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#516578"/>',
        label((left + right) / 2, 376, labels[0]),
        f'<g transform="translate(22 {(top + bottom) / 2}) rotate(-90)">',
        label(0, 0, labels[1]),
        "</g>",
    ])
    for index, (name, points) in enumerate(series):
        color = COLORS[index]
        if bars:
            for xv, yv in points:
                px, py = x(xv), min(bottom - 1, y(yv))
                svg.append(f'<rect x="{px - 4}" y="{py}" width="8" height="{bottom - py}" fill="{color}"/>')
            continue
        mapped = [(x(xv), y(yv)) for xv, yv in points]
        coords = " ".join(f"{px:.2f},{py:.2f}" for px, py in mapped)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        for px, py in mapped:
            svg.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3" fill="{color}"/>')
        if name:
            lx = 146 + 185 * index
            svg.append(f'<path d="M {lx} 400 h 22" stroke="{color}" stroke-width="3"/>')
            svg.append(label(lx + 29, 404, name, "start"))
    svg.extend(["</g>", "</svg>"])
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def make_charts(directory, full, distribution, shares):
    directory.mkdir(exist_ok=True)
    series = [
        (f"count_{name}", [(log10(b), log10(t)) for b, t in points])
        for name, points in full.items()
    ]
    y_min = int(min(v for _, points in series for _, v in points) // 1)
    y_max = int(max(v for _, points in series for _, v in points) // 1) + 1
    chart(directory / "time.svg", "Время подсчёта по полному диапазону",
          ("Модуль b · лог. шкала", "Время, с · лог. шкала"),
          [(log10(b), str(b)) for b, _ in next(iter(full.values()))],
          [(n, f"{10**n:g}") for n in range(y_min, y_max + 1)], series)
    chart(directory / "distribution.svg", "Распределение числа решений при b ≤ 50",
          ("Число решений N", "Число точек · лог. шкала"),
          [(-1, "")] + [(n, str(n)) for n in range(0, 51, 5)] + [(51, "")],
          [(n, str(10**n)) for n in range(6)],
          [("", [(n, log10(count)) for n, count in sorted(distribution.items())])],
          bars=True)
    chart(directory / "changes.svg", "Доля точек, чувствительных к возмущению",
          ("Модуль b", "Доля точек, %"),
          [(n, str(n)) for n in [2, *range(10, 51, 10)]],
          [(n, str(n)) for n in range(0, 101, 20)],
          [("", [(b, 100 * share) for b, share in shares.items()])])

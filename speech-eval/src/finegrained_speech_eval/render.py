from __future__ import annotations

from html import escape
from pathlib import Path


def write_confusion_csv(path: Path, labels: list[str], matrix: list[list[int]]) -> None:
    rows = [",".join(["true\\pred"] + labels)]
    rows += [",".join([labels[row]] + [str(value) for value in matrix[row]]) for row in range(len(labels))]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_confusion_svg(path: Path, labels: list[str], matrix: list[list[int]]) -> None:
    cell, margin = 90, 150
    size = margin + cell * len(labels) + 30
    maximum = max((value for row in matrix for value in row), default=1) or 1
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
             '<rect width="100%" height="100%" fill="white"/><style>text{font:12px sans-serif;fill:#18212f}</style>',
             f'<text x="{margin}" y="24">Confusion matrix (rows=true, columns=predicted)</text>']
    for index, label in enumerate(labels):
        x, y = margin + index * cell + cell / 2, margin - 10
        parts.append(f'<text x="{x}" y="{y}" text-anchor="middle">{escape(label)}</text>')
        parts.append(f'<text x="{margin - 8}" y="{margin + index * cell + cell / 2}" text-anchor="end">{escape(label)}</text>')
    for row, values in enumerate(matrix):
        for col, value in enumerate(values):
            intensity = int(245 - 165 * value / maximum)
            x, y = margin + col * cell, margin + row * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="rgb({intensity},{intensity + min(10, 255-intensity)},{255})" stroke="#fff"/>')
            parts.append(f'<text x="{x + cell/2}" y="{y + cell/2 + 4}" text-anchor="middle">{value}</text>')
    parts.append('</svg>')
    path.write_text("".join(parts), encoding="utf-8")

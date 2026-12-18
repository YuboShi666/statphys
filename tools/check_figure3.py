"""Check the 48 teaching rows against Fig. 3 in the publisher PDF (optional PyMuPDF)."""
import argparse
import csv
import math
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "docs/_data/glauber_fig3.csv"
DOI = "10.1038/s41567-026-03317-0"
# RGB stroke colors distinguish the plotted methods from one another.
COLORS = {"constrained": (40, 120, 181), "langevin": (200, 36, 35), "selfish": (107, 190, 146)}
# Coordinates in PDF points, measured from the top left of journal p. 1354.
# Each tuple gives x at T/J = 0.3, 0.9, then y at zero and the top labeled tick.
AXES = {"m": (79.0530, 135.6975, 127.8004, 65.1541, .9),
        "cv": (210.8705, 267.5150, 127.8004, 58.1934, 15)}


def curves(pdf):
    import pymupdf

    with pymupdf.open(pdf) as document:
        page = document[4]
        if DOI not in page.get_text() or "1354" not in page.get_text():
            raise ValueError("Expected the publisher PDF with Fig. 3 on page 1354")
        drawings = page.get_drawings()
    def tick(axis, position):
        # Find each tick at full PDF precision. The two panels share y = 0.
        ticks = [getattr(item["rect"], axis) for item in drawings
                 if len(item["items"]) == 1 and item["items"][0][0] == "l"
                 and 2.5 < max(item["rect"].width, item["rect"].height) < 2.52
                 and abs(getattr(item["rect"], axis) - position) < .001]
        if len(set(ticks)) != 1:
            raise ValueError("Could not calibrate the expected PDF axes")
        return ticks[0]

    found = {}
    for line in drawings:
        segments = line["items"]
        if len(segments) != 59 or any(item[0] != "l" for item in segments):
            continue
        rgb = tuple(round(255 * c) for c in line["color"] or ())
        if rgb not in COLORS.values():
            continue
        method = next(k for k, color in COLORS.items() if color == rgb)
        quantity = "m" if line["rect"].x0 < 170 else "cv"
        x1, x2, bottom, top, high = AXES[quantity]
        x1, x2 = tick("x0", x1), tick("x0", x2)
        bottom, top = tick("y0", bottom), tick("y0", top)
        if (method, quantity) in found:
            raise ValueError("Ambiguous curve in Fig. 3")
        points = [segments[0][1]] + [item[2] for item in segments]
        found[method, quantity] = [
            (.3 + .6 * (x - x1) / (x2 - x1), high * (y - bottom) / (top - bottom))
            for x, y in points
        ]
    if len(found) != 6:
        raise ValueError("Expected six vector curves in the original publisher layout")
    return found


def compare(rows, paths):
    errors = dict(temperature=0., m=0., cv=0.)
    temperatures = {name: set() for name in COLORS}
    for row in rows:
        method, t = row["method"], float(row["temperature"])
        if row["side"] != "100" or not math.isfinite(t) or t in temperatures[method]:
            raise ValueError("Invalid or duplicate reference row")
        temperatures[method].add(t)
        for quantity in AXES:
            value = float(row[quantity])
            if not math.isfinite(value):
                raise ValueError("Non-finite reference value")
            matches = [(x, y) for x, y in paths[method, quantity] if abs(x - t) < 6e-6]
            if len(matches) != 1:
                raise ValueError(f"No unique temperature match for {method} at {t}")
            x, y = matches[0]
            errors["temperature"] = max(errors["temperature"], abs(x - t))
            errors[quantity] = max(errors[quantity], abs(y - value))
    if any(len(ts) != 16 or ts != temperatures["constrained"] for ts in temperatures.values()):
        raise ValueError("Expected the same 16 temperatures for all three methods")
    if errors["m"] >= 4.85e-5 or errors["cv"] >= 5.86e-4:
        raise ValueError(f"Outside the documented transcription bounds: {errors}")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Local copy of the journal PDF")
    with REFERENCE.open(encoding="utf-8", newline="") as stream:
        print("Maximum absolute differences", compare(csv.DictReader(stream), curves(parser.parse_args().pdf)))

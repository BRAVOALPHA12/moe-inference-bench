"""Build the README animation from measured HumanEval timings. No model required."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
INK = "#101118"
MILK = "#f7f5ee"
LIME = "#c5fa46"
VIOLET = "#b39bff"
MUTED = "#b1b6c7"


def totals(rows, deadline):
    return [
        sum(r[a]["ok"] and r[a]["s"] <= deadline for r in rows) for a in ("k4", "k8")
    ]


def draw(rows, fonts, t):
    im = Image.new("RGB", (2000, 880), INK)
    d = ImageDraw.Draw(im)

    def label(x, y, s, size, col=MILK, reg=False, anchor="lt"):
        font = face(fonts, size, reg)
        d.text((x * 2, y * 2), s, font=font, fill=col, anchor=anchor)

    label(43, 32, "MoE INFERENCE BENCH", 24, LIME)
    label(260, 34, "/   HumanEval    ·    164 Python tasks", 20, MUTED, True)
    label(41, 84, "How many solutions pass in time?", 50)
    label(952, 37, "DEADLINE", 18, MUTED, anchor="rt")
    label(954, 68, f"{t:g} s", 66, LIME, anchor="rt")
    for idx, n in enumerate(totals(rows, t)):
        y = 181 + idx * 79
        color = (VIOLET, LIME)[idx]
        label(44, y + 5, f"{4 + idx * 4} experts", 32)
        x = 201
        for j in range(82):
            # Two rows of 82 marks. Each lit mark represents one passing program.
            for k in range(2):
                left = x * 2 + j * 15
                top = 2 * y + k * 42
                d.rounded_rectangle(
                    (left, top, left + 10, top + 35),
                    radius=2,
                    fill=color if j * 2 + k < n else "#303343",
                )
        label(902, y - 3, str(n), 47, color, anchor="rt")
        label(955, y + 13, "/164", 22, MUTED, True, "rt")
    d.line((88, 714, 1909, 714), fill="#484b5a", width=4)
    end = 88 + round(t / 30 * 1821)
    d.line((88, 714, end, 714), fill=LIME, width=4)
    for mark in range(0, 31, 5):
        x = 88 + round(mark / 30 * 1821)
        d.line((x, 706, x, 722), fill=MUTED, width=2)
        label(
            x / 2, 372, str(mark) + " s", 18, MILK if mark == t else MUTED, True, "mt"
        )
    d.ellipse((end - 10, 704, end + 10, 724), fill=LIME)
    label(43, 405, "Qwen4 35B   /   RTX 3060 + CPU offload", 17, MUTED, True)
    label(955, 405, "Full response time   ·   tests run offline", 17, MUTED, True, "rt")
    return im.resize((1000, 440), Image.Resampling.LANCZOS).quantize(
        colors=128, dither=Image.Dither.NONE
    )


@lru_cache(maxsize=20)
def face(fonts, size, reg):
    return ImageFont.truetype(
        str(fonts / ("Barlow-Regular.ttf" if reg else "BarlowCondensed-Bold.ttf")),
        size * 2,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "fonts", type=Path, help="Directory containing the two Barlow font files"
    )
    args = cli.parse_args()
    rows = [
        x
        for x in json.loads(
            (ROOT / "evidence/business.json").read_text(encoding="utf8")
        )
        if x["task"] == "humaneval"
    ]
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != 164:
        raise ValueError("Expected 164 unique paired prompts")
    steps = [i / 2 for i in range(10, 61)]
    images = [draw(rows, args.fonts, t) for t in steps]
    out = ROOT / "docs" / "deadlines.gif"
    out.parent.mkdir(exist_ok=True)
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        loop=0,
        duration=[1950 if t in (5, 15, 30) else 70 for t in steps],
        disposal=1,
        optimize=True,
    )
    with Image.open(out) as check:
        if check.n_frames != len(steps) or check.info["loop"] != 0:
            raise ValueError("Invalid animation")
        for k in range(check.n_frames):
            check.seek(k)
            check.load()
    print("Checked", len(steps), "frames", out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

"""Build the README's local benchmark graphics from published measurements."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from animate_deadlines import INK, LIME, MILK, MUTED, ROOT, VIOLET, face
from PIL import Image, ImageDraw

sys.path.insert(0, str(ROOT))
from replay_stop import replay  # noqa: E402

GRID = "#343746"
CORAL = "#ffa47b"
CYAN = "#78dcef"
FOUR, EIGHT = VIOLET, LIME


def evidence(name):
    return json.loads((ROOT / "evidence" / name).read_text(encoding="utf8"))


class Canvas:
    """Draw at double resolution. Fail the build on text outside the frame."""

    def __init__(self, fonts, h, tag, title):
        self.fonts = fonts
        self.im = Image.new("RGB", (2000, 2 * h), INK)
        self.d = ImageDraw.Draw(self.im)
        self.text(40, 25, tag, 20, LIME)
        self.text(960, 25, "MoE INFERENCE BENCH", 19, MUTED, "rt")
        self.text(39, 62, title, 46, max_width=924)

    def text(self, x, y, s, size=24, color=MILK, anchor="lt", reg=False, max_width=None):
        f = face(self.fonts, size, reg)
        pos = round(2 * x), round(2 * y)
        left, top, right, bottom = self.d.textbbox(pos, s, font=f, anchor=anchor)
        if (
            min(left, top) < 0
            or right > self.im.width
            or bottom > self.im.height
            or (max_width and right - left > 2 * max_width)
        ):
            raise ValueError(f"Text outside bounds: {s}")
        self.d.text(pos, s, font=f, fill=color, anchor=anchor)

    def rect(self, x, y, w, h, fill, r=0):
        if w > 0 and h > 0:
            self.d.rounded_rectangle(
                (round(2 * x), round(2 * y), round(2 * (x + w)) - 1, round(2 * (y + h)) - 1),
                radius=2 * r,
                fill=fill,
            )

    def line(self, points, fill=GRID, width=1):
        self.d.line(
            [(round(x * 2), round(y * 2)) for x, y in points], fill=fill, width=round(width * 2)
        )

    def dot(self, x, y, r, color):
        self.d.ellipse(tuple(round(n * 2) for n in (x - r, y - r, x + r, y + r)), fill=color)

    def footer(self, s):
        y = self.im.height // 2 - 54
        self.line([(40, y), (960, y)])
        self.text(40, y + 16, s, 19, MUTED, reg=True, max_width=915)

    def gif(self):
        return self.im.resize((1000, self.im.height // 2), Image.Resampling.LANCZOS).quantize(
            colors=96, dither=Image.Dither.NONE
        )


def animate(path, frames):
    pictures, durations = zip(*frames, strict=True)
    pictures[0].save(
        path,
        save_all=True,
        append_images=pictures[1:],
        duration=durations,
        loop=0,
        disposal=1,
        optimize=True,
    )
    with Image.open(path) as im:
        assert im.n_frames >= 3 and im.info["loop"] == 0
        for i in range(im.n_frames):
            im.seek(i)
            im.load()
        print(path.name, im.n_frames, "frames", path.stat().st_size, "bytes")


def score(rows, arm):
    passes = sum(r[arm]["ok"] for r in rows)
    seconds = sum(r[arm]["wall_s"] for r in rows)
    return passes, seconds, seconds / passes


def speed(fonts, rows):
    """Bars compare actual metrics. The sweep highlights each one in turn."""
    lines = [
        (
            "Writing speed",
            "median tokens / second",
            [median(r[a]["decode_tps"] for r in rows) for a in ("k4", "k8")],
        ),
        (
            "Text generated",
            "total tokens",
            [sum(r[a]["tokens"] for r in rows) for a in ("k4", "k8")],
        ),
        ("Time per pass", "seconds, failures included", [score(rows, a)[2] for a in ("k4", "k8")]),
    ]
    notes = [
        "Four experts decoded faster on the same coding problems.",
        "The faster setting also generated much longer replies.",
        "With four experts, longer replies and fewer passes pushed up the time per pass.",
    ]
    for phase in [0, 1, 2]:
        for step in range(10):
            c = Canvas(fonts, 460, "MBPP    /    256 GRADED PAIRS", "Faster tokens. Longer wait.")
            for i, (a, col) in enumerate([("4 experts", FOUR), ("8 experts", EIGHT)]):
                c.rect(667 + 157 * i, 79, 14, 14, col, 2)
                c.text(692 + 157 * i, 74, a, 24, col)
            for j, (name, unit, (v4, v8)) in enumerate(lines):
                y = 140 + j * 89
                c.text(41, y, name, 30)
                c.text(41, y + 38, unit, 18, MUTED, reg=True)
                active = j == phase
                for i, (v, col) in enumerate([(v4, FOUR), (v8, EIGHT)]):
                    width = 361 * v / max(v4, v8)
                    top = y + 2 + i * 30
                    c.rect(302, top, width, 19, ("#7264a7", "#77943e")[i], 3)
                    if active:
                        c.rect(302, top, width * (step + 1) / 10, 19, col, 3)
                    c.text(781, top - 4, f"{v:,}" if j == 1 else f"{v:.2f}", 24, col, "rt")
                if active:
                    c.rect(824, y - 6, 134, 66, "#262934", 8)
                    c.rect(824, y + 60, 134 * (step + 1) / 10, 3, LIME)
                delta = f"{v4 / v8:.2f}×" if j == 1 else f"+{v4 / v8 - 1:.0%}"
                c.text(891, y + 25, delta, 37, LIME if active else MILK, "mm")
            c.footer(notes[phase])
            yield c.gif(), 2450 if step == 9 else 75


def meter(fonts, rows):
    """Recalculate totals over progressively larger matched samples."""
    for count in [256] + list(range(8, 256, 8)):
        c = Canvas(
            fonts, 380, "MBPP    /    HOW THE METRIC WORKS", "What did a working program cost?"
        )
        c.text(959, 73, f"{count} / 256 tasks", 30, LIME, "rt")
        c.rect(41, 132, 917, 4, GRID)
        c.rect(41, 132, 917 * count / 256, 4, LIME)
        for x, name in [
            (40, "Routing"),
            (486, "All request time"),
            (686, "Passes"),
            (956, "Seconds / pass"),
        ]:
            c.text(x, 164, name, 22, MUTED, "lt" if x == 40 else "rt", True)
        for i, (a, col) in enumerate([("k4", FOUR), ("k8", EIGHT)]):
            y = 204 + 61 * i
            p, s, cost = score(rows[:count], a)
            c.text(40, y, f"{4 * (i + 1)} experts", 35, col)
            c.text(486, y, f"{s:,.1f} s", 36, MILK, "rt")
            c.text(541, y, "÷", 32, MUTED)
            c.text(686, y, str(p), 36, MILK, "rt")
            c.text(764, y, "=", 32, MUTED)
            c.text(956, y, f"{cost:.2f} s", 38, col, "rt")
        c.footer("Running totals in file order. Failed attempts consume time but add no pass.")
        yield c.gif(), 3100 if count == 256 else 140


def paired(fonts, rows):
    kinds = [
        ((True, True), "Both passed", CYAN),
        ((True, False), "Only 4 passed", FOUR),
        ((False, True), "Only 8 passed", EIGHT),
        ((False, False), "Neither passed", CORAL),
    ]
    outcomes = [(r["k4"]["ok"], r["k8"]["ok"]) for r in rows]
    counts = Counter(outcomes)
    for active, step in [(None, 8)] + [(j, q) for j in range(4) for q in range(1, 9)]:
        c = Canvas(
            fonts,
            470,
            "MBPP    /    PAIRED TEST OUTCOMES",
            "Did both settings solve the same problems?",
        )
        for i, k in enumerate(outcomes):
            x = 42 + (i % 32) * 17
            y = 156 + (i // 32) * 29
            color = next(col for pair, _, col in kinds if k == pair)
            selected = active if i % 32 < step * 4 else (active - 1 if active else None)
            if selected is not None and k != kinds[selected][0]:
                color = GRID
            c.rect(x, y, 12, 23, color, 2)
        for j, (pair, caption, color) in enumerate(kinds):
            y = 143 + 62 * j
            if active == j:
                c.rect(608, y - 10, 352, 55, "#282a36", 5)
            c.rect(627, y + 5, 16, 24, color, 2)
            c.text(660, y + 3, caption, 26, MILK, reg=True)
            c.text(943, y, str(counts[pair]), 34, color, "rt")
        changed = counts[(False, True)] + counts[(True, False)]
        c.footer(
            f"One mark per problem in file order. Exactly one setting passed on {changed} problems."
        )
        yield c.gif(), 2500 if active is None else (1420 if step == 8 else 60)


def cases(fonts, by_id):
    for j, (key, a, b) in enumerate(
        [("mbpp-422", "Program", "Explanation"), ("mbpp-125", "Explanation", "Program")]
    ):
        row = by_id[key]
        full, stop = row["k4-full"], row["k4-stop"]
        for tick in range(13):
            c = Canvas(
                fonts,
                402,
                "MBPP    /    4 EXPERTS    /    " + key[5:],
                "The same marker can open or close a program",
            )
            color = LIME if stop["first_ok"] else CORAL
            for i, r in enumerate([full, stop]):
                y = 143 + 89 * i
                c.text(42, y + 16, ("Full reply", "Stop early")[i], 29)
                for n, name in enumerate((a, b)):
                    x = 217 + 240 * n
                    if i == 1 and n:
                        if tick >= 8:
                            c.text(x + 24, y + 18, "CUT HERE", 25, color)
                        continue
                    if tick < (5 if i else n * 2):
                        continue
                    c.rect(x, y, 211, 63, VIOLET if name == "Program" else "#36394b", 7)
                    c.text(x + 105, y + 30, name, 28, INK if name == "Program" else MILK, "mm")
                if tick >= (4 if not i else 10):
                    c.text(828, y + 17, f"{r['wall_s']:.2f} s", 30, MILK, "rt")
                    c.text(
                        958,
                        y + 17,
                        "PASS" if r["first_ok"] else "FAIL",
                        30,
                        LIME if r["first_ok"] else CORAL,
                        "rt",
                    )
            if tick >= 5:
                x = 217 + 225 * min(1, (tick - 5) / 3)
                c.rect(x, 221, 5, 85, color)
            c.footer(
                (
                    "Program first. Stopping before the explanation kept a passing solution.",
                    "Explanation first. The opening marker stopped the reply before the program.",
                )[j]
            )
            yield c.gif(), 2950 if tick == 12 else 120


def trims(fonts, groups):
    for ds, label in [("humaneval", "HumanEval"), ("mbpp", "MBPP")]:
        for t in range(14):
            c = Canvas(fonts, 416, f"{label}    /    EARLY STOPPING", "How much text could we cut?")
            c.text(956, 81, "GENERATED TOKENS", 20, MUTED, "rt")
            for j, (k, col) in enumerate([("k4", FOUR), ("k8", EIGHT)]):
                rows = [
                    r
                    for r in groups[ds]
                    if all(r[k + p]["first_ok"] is not None for p in ("-stop", "-full"))
                ]
                a, b = [sum(r[k + p]["tokens"] for r in rows) for p in ("-full", "-stop")]
                y = 145 + j * 112
                c.text(40, y, f"{4 + 4 * j} experts", 30, col)
                c.text(232, y + 3, f"{a:,} full", 23, MUTED, reg=True)
                c.text(670, y + 3, f"{b:,} stopped", 23, MILK, "rt", True)
                c.rect(42, y + 46, 633, 24, GRID, 3)
                c.rect(42, y + 46, 633 * b / a, 24, col, 3)
                remaining = (1 - min(t / 11, 1)) * 633 * (1 - b / a)
                if remaining > 0:
                    c.rect(42 + 633 * b / a, y + 46, remaining, 24, "#868b9d", 2)
                c.text(960, y + 14, f"{1 - b / a:.1%} less", 38, col, "rt")
            c.footer(
                f"{len(rows)} graded pairs. Each track starts at 100% of that setting’s full output."
            )
            yield c.gif(), 3100 if t == 13 else (800 if t == 0 else 100)


def distribution(fonts, rows):
    c = Canvas(
        fonts,
        555,
        "01    /    MBPP    /    256 GRADED PAIRS",
        "How long did a complete reply take?",
    )
    c.text(
        40, 126, "Share of requests finished by each time, including failures", 22, MUTED, reg=True
    )

    def x(v):
        return 112 + 805 * v / 50

    def y(v):
        return 427 - 237 * v

    for v in [0, 0.25, 0.50, 0.75, 1]:
        c.line([(x(0), y(v)), (x(50), y(v))])
        c.text(93, y(v), f"{v:.0%}", 18, MUTED, "rm", True)
    for v in range(0, 51, 5):
        c.line([(x(v), y(0)), (x(v), y(0) + 6)], MUTED)
        c.text(x(v), 445, f"{v} s", 18, MUTED, "mt", True)
    for i, (a, col) in enumerate([("k4", FOUR), ("k8", EIGHT)]):
        seq = sorted(r[a]["wall_s"] for r in rows)
        pts = [(x(0), y(0))]
        assert max(seq) <= 50
        for j, t in enumerate(seq):
            pts.extend([(x(t), y(j / len(seq))), (x(t), y((j + 1) / len(seq)))])
        pts.append((x(50), y(1)))
        c.line(pts, col, 3)
        q = seq[math.ceil(0.9 * len(seq)) - 1]
        c.dot(x(q), y(0.9), 6, col)
        c.text(
            40 + i * 498,
            489,
            f"{4 + 4 * i} experts     median {median(seq):.2f} s     p90 {q:.2f} s",
            25,
            col,
        )
    return c.im


def scatter(fonts, rows):
    c = Canvas(
        fonts,
        615,
        "02    /    MBPP    /    MATCHED PROMPTS",
        "Did extra tokens always mean extra time?",
    )
    c.text(
        40,
        124,
        "Each dot is one problem. Both axes subtract 8 experts from 4.",
        22,
        MUTED,
        reg=True,
    )

    def x(v):
        return 515 + v * 0.391

    def y(v):
        return 317 - v * 4.39

    for t in range(-40, 31, 10):
        c.line([(x(-1050), y(t)), (x(1050), y(t))], GRID if t else MUTED, 1 if t else 1.6)
        c.text(89, y(t), f"{t:+d} s" if t else "0 s", 18, MUTED, "rm", True)
    for tok in range(-1000, 1001, 500):
        c.line([(x(tok), y(30)), (x(tok), y(-45))], GRID if tok else MUTED, 1 if tok else 1.6)
        c.text(x(tok), 530, f"{tok:+,}" if tok else "0", 18, MUTED, "mt", True)
    stats = Counter()
    for r in rows:
        dt = r["k4"]["wall_s"] - r["k8"]["wall_s"]
        dn = r["k4"]["tokens"] - r["k8"]["tokens"]
        assert abs(dn) <= 1050 and -45 <= dt <= 30
        col = CORAL if dt > 0 else (CYAN if dn > 0 else FOUR)
        stats[col] += 1
        c.dot(x(dn), y(dt), 3.6, col)
    c.text(110, 572, "Change in output tokens", 21, MILK, reg=True)
    c.text(959, 572, f"{stats[CYAN]} had more tokens but less time", 22, CYAN, "rt")
    c.text(131, 204, "Fewer tokens", 20, MUTED)
    c.text(539, 204, "More tokens", 20, MUTED)
    c.text(908, 457, "Less time with 4 experts", 21, CYAN, "rt")
    return c.im


def intervals(fonts, groups):
    c = Canvas(
        fonts,
        708,
        "03    /    TIME PER PASS    /    PAIRED 95% INTERVALS",
        "Which differences survive resampling?",
    )
    base = evidence("rtx3060-audit.json")["tasks"]
    rows = [
        (title, base[task]["primary"])
        for task, title in [("mbpp", "MBPP"), ("gsm8k", "GSM8K"), ("mmlu", "MMLU")]
    ]
    for ds, k, _, _, s in replay(groups):
        label = "MBPP" if ds == "mbpp" else "HumanEval"
        rows.append((label + "   /   " + k[1] + " experts", s))

    def x(v):
        return 292 + v * 193

    for q in (0, 0.5, 1, 1.5, 2):
        for top, bottom in [(170, 331), (396, 596)]:
            c.line([(x(q), top), (x(q), bottom)], MUTED if q == 1 else GRID, 1.6 if q == 1 else 1)
        c.text(x(q), 613, f"{q:g}×", 18, MUTED, "mt", True)
    c.text(958, 133, "Ratio   [95% interval]", 20, MUTED, "rt", True)
    for i, (name, stat) in enumerate(rows):
        y = 202 + 52 * i + (70 if i >= 3 else 0)
        if i in (0, 3):
            c.text(
                40,
                y - 67,
                "Baseline   /   4 experts ÷ 8 experts"
                if i == 0
                else "Stopping trial   /   early stop ÷ full reply",
                25,
                MILK,
            )
        v = stat["seconds_per_pass_ratio"]
        lo, hi = stat["paired_ci95"]["seconds_per_pass_ratio"]
        assert 0 <= lo <= v <= hi <= 2.25
        color = LIME if hi < 1 else (CORAL if lo > 1 else MILK)
        c.text(40, y, name, 23, MILK, "lm", max_width=241)
        c.line([(x(lo), y), (x(hi), y)], color, 3)
        for p in [lo, hi]:
            c.line([(x(p), y - 6), (x(p), y + 6)], color, 2)
        c.dot(x(v), y, 6, color)
        c.text(958, y, f"{v:.3f}    [{lo:.3f}, {hi:.3f}]", 21, color, "rm", True, max_width=222)
    c.footer(
        "1× means equal time. Below 1× favors the first setting in each section. 20,000 paired draws."
    )
    return c.im


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fonts", type=Path)
    cli.add_argument("--output", type=Path, default=ROOT / "docs")
    args = cli.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    rows = [
        r
        for r in evidence("rtx3060.json")
        if r["task"] == "mbpp" and all(r[a]["ok"] is not None for a in ("k4", "k8"))
    ]
    if not len(rows) == len({r["id"] for r in rows}) == 256:
        raise ValueError("Expected 256 distinct, graded MBPP pairs")
    groups = evidence("early-stop.json")
    for stem, fn, data in [
        ("speed", speed, rows),
        ("cost", meter, rows),
        ("paired", paired, rows),
        ("stop", cases, {r["id"]: r for r in groups["mbpp"]}),
        ("trim", trims, groups),
    ]:
        animate(out / (stem + ".gif"), fn(args.fonts, data))
    for stem, fn, data in [
        ("latency", distribution, rows),
        ("length-time", scatter, rows),
        ("intervals", intervals, groups),
    ]:
        path = out / (stem + ".png")
        fn(args.fonts, data).save(path, optimize=True)
        with Image.open(path) as img:
            img.verify()
        print(path.name, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

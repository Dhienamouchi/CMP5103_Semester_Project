"""Draw the report's figures as SVG (standard library only). Offline.

    python scripts/make_figures.py         # writes docs/figures/*.svg

Figure 1 is a schematic of the code; figure 2 comes from exact search (no model); figure 3 from
results/summaries. Nothing is copied from the paper."""
import json
from collections import Counter
from fractions import Fraction
from html import escape
from itertools import combinations
from pathlib import Path

from tot_game24.game24.puzzles import load_puzzles
from tot_game24.game24.solver import _combine

OUT = Path("docs/figures")
GREEN, GREY, BLUE, ORANGE, INK = "#d9f2e3", "#eeeeee", "#dbe9fb", "#fde7c7", "#222222"
Item = tuple[Fraction, str]


def reachable(numbers: tuple[Fraction, ...]) -> bool:
    if len(numbers) == 1:
        return numbers[0] == 24
    return any(reachable(child) for child in children(numbers))


def children(numbers: tuple[Fraction, ...]) -> dict[tuple[Fraction, ...], str]:
    """Distinct states one operation away, each with one operation that produces it."""
    out: dict[tuple[Fraction, ...], str] = {}
    for i, j in combinations(range(len(numbers)), 2):
        rest = [n for k, n in enumerate(numbers) if k not in (i, j)]
        for value, expr in _combine((numbers[i], str(numbers[i])), (numbers[j], str(numbers[j]))):
            out.setdefault(tuple(sorted(rest + [value])), expr[1:-1])
    return out


def state(*numbers: int) -> tuple[Fraction, ...]:
    return tuple(sorted(map(Fraction, numbers)))


def label(numbers) -> str:
    return " ".join(map(str, numbers))


def box(x, y, w, h, lines, fill=BLUE, dashed=False) -> str:
    dash = ' stroke-dasharray="5 3"' if dashed else ""
    text = "".join(f'<text x="{x + w / 2}" y="{y + h / 2 + 4 + 15 * (i - (len(lines) - 1) / 2)}" '
                   f'text-anchor="middle">{escape(t)}</text>' for i, t in enumerate(lines))
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{INK}"{dash}/>{text}'


def arrow(x1, y1, x2, y2) -> str:
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK}" marker-end="url(#a)"/>'


def words(x, y, text, anchor="start", bold=False) -> str:
    weight = ' font-weight="bold"' if bold else ""
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}"{weight}>{escape(text)}</text>'


def svg(w, h, body: list[str], size: int = 13) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="Arial, sans-serif" font-size="{size}" fill="{INK}">'
            '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>'
            f'<rect width="{w}" height="{h}" fill="white"/>{"".join(body)}</svg>\n')


def pipeline() -> str:
    b = []
    for y, name, mid in ((10, "IO", ["five-shot prompt:", "answer only"]),
                         (80, "CoT", ["five-shot prompt:", "three steps, then answer"])):
        b += [words(10, y + 30, name, bold=True), box(70, y, 110, 50, ["4 numbers"]),
              box(230, y, 250, 50, mid + [], fill=ORANGE), box(530, y, 130, 50, ["extract", "answer"]),
              box(710, y, 130, 50, ["exact", "validator"], fill=GREEN),
              arrow(180, y + 25, 230, y + 25), arrow(480, y + 25, 530, y + 25), arrow(660, y + 25, 710, y + 25)]
    y = 190
    b += [words(10, y + 30, "ToT", bold=True), box(70, y, 110, 50, ["4 numbers"]),
          box(230, y, 140, 50, ["PROPOSE", "next operations"], fill=ORANGE),
          box(420, y, 140, 50, ["VALUE each state", "3 replies"], fill=ORANGE),
          box(610, y, 140, 50, ["KEEP the best b", "states"]),
          arrow(180, y + 25, 230, y + 25), arrow(370, y + 25, 420, y + 25), arrow(560, y + 25, 610, y + 25),
          f'<path d="M680 {y + 50}V{y + 85}H300V{y + 52}" fill="none" stroke="{INK}" marker-end="url(#a)"/>',
          words(490, y + 103, "repeat for 4 levels (3 operations, then the final expression)", "middle"),
          box(530, y + 130, 130, 50, ["extract", "answer"]),
          box(710, y + 130, 130, 50, ["exact", "validator"], fill=GREEN),
          f'<path d="M750 {y + 25}H790V{y + 105}H595V{y + 128}" fill="none" stroke="{INK}" marker-end="url(#a)"/>',
          arrow(660, y + 155, 710, y + 155),
          words(70, y + 160, "Orange boxes are model requests.")]
    return svg(850, 385, b)


def search_tree() -> str:
    root = state(4, 4, 4, 7)
    kids = sorted(children(root).items(), key=lambda kv: (not reachable(kv[0]), kv[1]))
    w, gap = 92, 6
    total = len(kids) * (w + gap) + gap
    b = [box(total / 2 - 60, 10, 120, 36, [label(root)])]
    path_x = None
    for i, (child, op) in enumerate(kids):
        x, alive = gap + i * (w + gap), reachable(child)
        b += [arrow(total / 2, 46, x + w / 2, 108),
              box(x, 110, w, 58, [op, label(child), "can reach 24" if alive else "dead end"],
                  fill=GREEN if alive else GREY, dashed=not alive)]
        if child == state(4, 7, 8):
            path_x = x + w / 2
    assert path_x is not None
    y, px = 110, min(max(path_x, 75), total - 75)
    for nums, op in ((state(3, 8), "7 - 4 = 3"), (state(24), "3 * 8 = 24")):
        assert reachable(nums)
        b += [arrow(px, y + 58, px, y + 98), box(px - 65, y + 100, 130, 48, [op, "left: " + label(nums)], fill=GREEN)]
        y += 90
    b += [words(total - 10, 265, "Level 1: every distinct state after one operation.", "end"),
          words(total - 10, 285, "Levels 2 and 3: one successful path only.", "end"),
          words(total - 10, 305, "Green = 24 still reachable (exact search, not the model).", "end")]
    return svg(total, 370, b, size=15)


def outcomes() -> str:
    parts = (("correct", "#2e7d4f"), ("wrong_value", "#e08a1e"), ("wrong_numbers", "#c0504d"),
             ("syntax", "#7a5fa8"), ("incomplete", "#777777"), ("not evaluated", "#ffffff"))
    b = [words(10, 22, "Outcome of the 10 puzzles (this project, gpt-6-luna, one sample each)", bold=True)]
    for row, (name, run) in enumerate((("IO", "io-pilot-02"), ("CoT", "cot-01"))):
        data = json.loads(Path(f"results/summaries/{run}/{run}_summary.json").read_text(encoding="utf-8"))
        counts = Counter(r["error"] if r["outcome"] == "incorrect" else r["outcome"] for r in data["results"]
                         if r["outcome"] != "not_evaluated")
        counts["not evaluated"] = 10 - sum(counts.values())
        x, y = 60, 40 + row * 50
        b.append(words(10, y + 23, name, bold=True))
        for key, colour in parts:
            n = counts.pop(key, 0)
            if n:
                b += [f'<rect x="{x}" y="{y}" width="{n * 70}" height="36" fill="{colour}" stroke="{INK}"/>',
                      f'<text x="{x + n * 35}" y="{y + 23}" text-anchor="middle" '
                      f'fill="{"white" if key != "not evaluated" else INK}">{n}</text>']
                x += n * 70
        assert not counts, counts
    for i, (key, colour) in enumerate(parts):
        x = 60 + (i % 3) * 200
        y = 145 + (i // 3) * 24
        b += [f'<rect x="{x}" y="{y}" width="14" height="14" fill="{colour}" stroke="{INK}"/>',
              words(x + 20, y + 12, key.replace("_", " "))]
    return svg(780, 195, b)


def dead_end_share(puzzle_numbers) -> float:
    kids = children(state(*puzzle_numbers))
    return sum(not reachable(k) for k in kids) / len(kids)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in (("fig1_pipeline", pipeline), ("fig2_search_tree", search_tree), ("fig3_outcomes", outcomes)):
        (OUT / f"{name}.svg").write_text(draw(), encoding="utf-8", newline="\n")
    # numbers quoted in the report
    kids = children(state(4, 4, 4, 7))
    print("4 4 4 7:", sum(reachable(k) for k in kids), "of", len(kids), "first-level states can reach 24")
    pilot = ["puzzle_00" + n for n in ("11", "12", "15", "16", "01", "02", "04", "03", "05", "06")]
    puzzles = {p.id: p.numbers for p in load_puzzles("data/puzzles.json")}
    shares = [dead_end_share(puzzles[i]) for i in pilot]
    print(f"mean dead-end share of first moves, 10 pilot puzzles: {sum(shares) / len(shares):.0%}")


if __name__ == "__main__":
    main()

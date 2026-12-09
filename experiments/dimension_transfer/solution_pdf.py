"""Create a printable gallery of four complete, independently replayed cube solutions."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "solutions"))
from puzzle import color_string, decode_move, load_engine, replay

W, H = 612, 792
INK, GREEN, QUIET, PALE, RULE = "#162D30", "#11655A", "#516668", "#EEF5F2", "#CDDAD5"
HATCH = "https://www.plunk.org/~hatch/MagicCubeNdSolve/"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})


def rows(name):
    with (HERE / name).open() as stream:
        yield from map(json.loads, stream)


def decode(word, cube):
    cache = {s:decode_move(s, cube) for s in set(word.split())}
    return [cache[s] for s in word.split()]


def verify(row, word, cube):
    scramble = decode(row["scramble"], cube)
    moves = decode(word, cube)
    state = replay(cube, cube.solved, scramble)
    assert len(scramble) == row["walk_length"] and color_string(state) == row["start"]
    assert cube.is_solved(replay(cube, state, moves))
    return moves != [int(cube.inv[a]) for a in reversed(scramble)]


def choose(archive):
    Cube = load_engine(archive)
    selected = []
    for d, source, method in [(3, "solutions/results/paths.jsonl", "gnn"),
                              (4, "solutions/results/paths.jsonl", "gnn"),
                              (5, "patches/results/patch_paths.jsonl", "axes_0")]:
        cube = Cube("3" * d)
        counts = {}
        best = None
        for row in rows(source):
            n = row["walk_length"]
            if row["dimension"] != d or n > 8:
                continue
            counts[n] = counts.get(n, 0) + 1
            result = row["methods"][method]
            if not result["solution"] or result["table_suffix_turns"]:
                continue
            different = verify(row, result["solution"], cube)
            priority = (n, different, -result["length"])
            if best is None or priority > best[0]:
                best = priority, dict(d=d, n=n, ordinal=counts[n], scramble=row["scramble"],
                                      solution=result["solution"], length=result["length"])
        assert best is not None and best[0][1]
        selected.append(best[1])
    matches = (r for r in rows("constructive/results/deep_paths.jsonl")
               if r["dimension"] == 4 and r["walk_length"] == 80)
    index, deep = next((j, r) for j, r in enumerate(matches, 1) if 1500 <= r["length"] <= 1800)
    verify(deep, deep["solution"], Cube("3333"))
    assert len(deep["solution"].split()) == deep["length"]
    return selected, deep, index


class Page:
    def __init__(self, output, section, page, count):
        self.pdf = output
        self.fig = plt.figure(figsize=(W/72, H/72), dpi=72, facecolor="white")
        self.artists = []
        self.text(39, 30, "arbCube", font="DejaVu Serif", bold=True, size=12, color=INK)
        self.text(110, 33, "GRAPH LEARNING FOR TWISTY PUZZLES", size=7.6, bold=True, color=GREEN)
        self.text(W-39, 33, section.upper(), size=7.6, align="right", color=QUIET)
        self.line(39, 53, W-39)
        self.line(39, 752, W-39)
        self.text(39, 764, "arbCube   /   Complete solution sequences", size=8, color=QUIET)
        self.text(W-39, 764, f"{page} / {count}", size=8, bold=True, align="right", color=GREEN)

    def text(self, x, y, value, size=11, font="DejaVu Sans", bold=False,
             color=INK, align="left", url=None):
        obj = self.fig.text(x/W, 1-y/H, value, fontsize=size, family=font,
                            weight="bold" if bold else "normal", ha=align, va="top", color=color, url=url)
        self.artists.append(obj)
        return obj

    def line(self, x, y, right):
        self.fig.add_artist(Line2D([x/W,right/W], [1-y/H]*2,
                                   transform=self.fig.transFigure, lw=0.7, color=RULE, zorder=0))

    def band(self, top, height):
        self.fig.add_artist(Rectangle((39/W, 1-(top+height)/H), (W-78)/W, height/H,
                                      transform=self.fig.transFigure, fc=PALE, ec="none", zorder=0))

    def save(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        # Check every label AND every sequence against a physical page margin.
        for obj in self.artists:
            box = obj.get_window_extent(renderer)
            if box.x0 < 28 or box.x1 > W-28 or box.y0 < 12 or box.y1 > H-13:
                raise ValueError(f"text exceeds printable area: {obj.get_text()}")
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


def first_page(pdf, short, pages):
    page = Page(pdf, "Neural search", 1, pages)
    page.text(39, 76, "Complete cube solutions", size=31, font="DejaVu Serif")
    page.text(40, 124, "Three 3D-trained neural searches and one deep constructive solve", size=13.5, color=GREEN)
    page.text(40, 149, "Each scramble starts at solved. Apply the solution to the resulting sticker state.", size=10.5)
    models = ["Piece-slot GNN trained in 3D", "Same GNN applied directly in 4D",
              "Active-axis patch GNN trained in 3D, seed 0"]
    for j, (record, model) in enumerate(zip(short, models)):
        y = 190 + j*105
        page.band(y, 26)
        page.text(49, y+5, f"{record['d']}D", size=12.5, bold=True, color=GREEN)
        page.text(89, y+6, model, size=10.4, bold=True)
        page.text(563, y+7, f"Case {record['ordinal']:03}", size=9, align="right", color=QUIET)
        for k, (label, key) in enumerate([("Scramble", "scramble"), ("Solution", "solution")]):
            t = y + 36 + 26*k
            n = len(record[key].split())
            page.text(49, t+1, f"{label} · {n}", size=10, color=QUIET)
            page.text(140, t, record[key], size=12, font="DejaVu Sans Mono", color=INK)
    page.line(39, 508, W-39)
    page.text(39, 525, "How to read a turn", size=19, font="DejaVu Serif")
    for i, line in enumerate([
        "A, B, C, D and E name the axes. Uppercase means positive and lowercase negative.",
        "In a three-letter token, the first letter selects an outer layer. The next two give the",
        "directed rotation plane. For example, aBC turns the negative A layer a quarter turn",
        "so +B rotates toward +C. Read tokens left to right, keeping the axis frame fixed.",
    ]):
        page.text(39, 558 + i*16, line, size=10.25)
    page.text(39, 642, "How the examples were selected", size=11, bold=True, color=GREEN)
    for i, line in enumerate([
        "Each example is a successful width-four beam search with no lookup-table finish.",
        "Among tested walks up to eight turns, we preferred the longest walk, a path different",
        "from literal scramble reversal, then the shortest returned solution. Cases are numbered",
        "within each dimension and walk length. Walk length counts turns used to generate a state.",
    ]):
        page.text(39, 664 + i*15, line, size=9.9)
    page.save()


def sequence_rows(page, tokens, start, top):
    for j, k in enumerate(range(0, len(tokens), 16)):
        line = tokens[k:k+16]
        y = top + j*16
        if j % 2 == 0:
            page.band(y-2, 16)
        page.text(45, y+1, f"{start+k:04}–{start+k+len(line)-1:04}", size=8.5,
                  font="DejaVu Sans Mono", color=QUIET)
        # Four-token groups make hand replay and resumption easier.
        word = "  ".join(" ".join(line[g:g+4]) for g in range(0, len(line), 4))
        page.text(111, y, word, size=10.8, font="DejaVu Sans Mono")


def render(archive, destination):
    short, deep, index = choose(archive)
    scramble, words = deep["scramble"].split(), deep["solution"].split()
    blocks = [words[:320]] + [words[k:k+496] for k in range(320,len(words),496)]
    pages = 1 + len(blocks)
    with PdfPages(destination, metadata=dict(Title="arbCube | Complete cube solutions",
                  Subject="Three neural solution paths and a full 4D constructive reference trajectory")) as pdf:
        first_page(pdf, short, pages)
        offset = 0
        for j, block in enumerate(blocks):
            page = Page(pdf, "Constructive reference", 2+j, pages)
            end = offset + len(block)
            if j == 0:
                page.text(39, 72, "An 80-turn 4D scramble", size=30, font="DejaVu Serif")
                page.text(39, 117, f"Classical reference solution  /  {len(words):,} quarter turns", size=13.5, color=GREEN)
                page.text(39, 146, "Don Hatch’s N-dimensional solver received the sticker state. This reference uses", size=10.4)
                page.text(39, 162, "constructive algorithms. The full solution continues across the following pages.", size=10.4)
                page.text(39, 186, "Source  /  Don Hatch, N-dimensional Rubik’s cube solver", size=9.4, color=GREEN, url=HATCH)
                page.text(39, 202, "www.plunk.org/~hatch/MagicCubeNdSolve/", size=9.2, color=GREEN, url=HATCH)
                page.text(39, 225, f"Case {index:03} was the first 80-turn 4D record with a 1,500–1,800-turn reference path.", size=9.6)
                page.text(39, 254, "Scramble from solved", size=13, bold=True)
                sequence_rows(page, scramble, 1, 282)
                page.text(39, 374, f"Solution  /  turns 1–{end:,}", size=13, bold=True)
                sequence_rows(page, block, 1, 399)
            else:
                page.text(39, 77, f"Solution turns {offset+1:,}–{end:,}", size=29, font="DejaVu Serif")
                page.text(39, 125, f"4D constructive reference   /   case {index:03}   /   {len(words):,} turns total", size=11, color=GREEN)
                page.text(39, 151, "Continue from the previous page. Left-hand counters give inclusive turn numbers.", size=10)
                sequence_rows(page, block, offset+1, 189)
            if j == len(blocks)-1:
                y = 189 + ((len(block)+15)//16)*16 + 13
                page.text(39, y, "Replay complete. All 216 stickers finish on their solved facets.", size=11, bold=True, color=GREEN)
            offset = end
            page.save()
    assert offset == len(words)
    return short, deep


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE / "full-solution-examples.pdf")
    a = p.parse_args()
    s, d = render(a.archive, a.output)
    print([(x["d"],x["ordinal"],x["length"]) for x in s], d["length"], a.output)

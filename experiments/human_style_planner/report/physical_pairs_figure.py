"""Draw the three incident graph edges at the upper-right-front corner after R."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "model"), str(HERE.parent / "solver")]
from cubie_policy import geometry
from cube import FACES, GOAL, TILES, apply, parse


def physical_example():
    board = apply(GOAL, parse("R"))
    groups, pairs, ca, ea = geometry(True)
    def faces(node):
        return set(FACES[i // 9] for i in groups[node])
    corner = next(i for i in range(20) if faces(i) == set("URF"))
    assert corner == 19 and len(pairs) == 24
    rows = {}
    for i, (c, e) in enumerate(pairs):
        if c != corner:
            continue
        side = []
        for ci, ei in zip(ca[i], ea[i]):
            a, b = groups[c][ci], groups[e][ei]
            assert a // 9 == b // 9
            side.append((FACES[a // 9], board[a], board[b]))
        rows[frozenset(faces(e))] = side
    assert len(rows) == 3
    return board, groups[corner], rows


def project(p):
    x, y, z = p
    return np.array([1.32 + .49*x - .45*z, 1.02 + .46*y - .14*x - .16*z])


def cube(ax, board, corner):
    palette = ["#fffdf2", "#d76858", "#58aa83", "#f5cf68", "#e9a263", "#6994c4"]
    for i, (xyz, normal) in enumerate(TILES):
        normal = np.asarray(normal)
        if normal.sum() != 1:
            continue
        centre = np.asarray(xyz) + normal*.5
        basis = np.eye(3)[normal == 0]
        corners = [project(centre + u*basis[0] + v*basis[1])
                   for u, v in [(-.5, -.5), (-.5, .5), (.5, .5), (.5, -.5)]]
        ax.add_patch(Polygon(corners, facecolor=palette[board[i]], edgecolor="#51636a",
                             linewidth=.65))
        if i in corner:
            inset = [project(centre + u*basis[0] + v*basis[1])
                     for u, v in [(-.39, -.39), (-.39, .39), (.39, .39), (.39, -.39)]]
            ax.add_patch(Polygon(inset,fill=False,edgecolor="#173c48",linewidth=1.45))
        if i % 9 == 4:
            ax.text(*project(centre), FACES[i//9], ha="center", va="center",
                    fontsize=8.8, weight="bold", color="#122d33")
    ax.text(1.35,-.21,"Cube after a right-face turn",ha="center",fontsize=8.4,color="#354a53")


def draw():
    board, corner, rows = physical_example()
    fig = plt.figure(figsize=(8.8,2.12), facecolor="white")
    ax=fig.add_axes([.01,.01,.98,.98]);ax.set(xlim=(-.17,10.85),ylim=(-.30,2.25),aspect="equal")
    ax.axis("off")
    cube(ax, board, corner)
    ax.text(6.18,1.98,"Sticker colors on each shared face",fontsize=10.6,weight="bold",color="#203c46")
    ax.text(6.18,1.70,"Each comparison lists the corner color first.",fontsize=8.6,color="#354a53")
    center=(3.65,.84)
    positions={"UR":1.28,"UF":.72,"FR":.16}
    names={"U":"Top","R":"Right","F":"Front"}
    colors=["white","red","green","yellow","orange","blue"]
    for key,y in positions.items():
        ax.plot([4.19,4.95],[center[1],y],color="#58808a",lw=1.6,zorder=1)
        node=FancyBboxPatch((4.95,y-.17),.91,.34,boxstyle="round,pad=.035,rounding_size=.07",
                            facecolor="#f2f6f6",edgecolor="#607d86",linewidth=1)
        ax.add_patch(node)
        ax.text(5.405,y,key+" edge",ha="center",va="center",fontsize=8.8,weight="bold",color="#183842")
        compare=rows[frozenset(key)]
        for x,(face,a,b) in zip((6.18,8.63),compare):
            label=f"{names[face]}   {colors[a]} {'=' if a==b else '≠'} {colors[b]}"
            ax.text(x,y,label,fontsize=8.7,va="center",color="#233a43")
    graph_c=FancyBboxPatch((3.06,.64),1.18,.40,boxstyle="round,pad=.045,rounding_size=.08",
                          facecolor="#20576a",edgecolor="#174651",zorder=2)
    ax.add_patch(graph_c)
    ax.text(*center,"URF corner",ha="center",va="center",fontsize=9.8,color="white",weight="bold")
    ax.annotate("",xy=project([1.49,1.49,1.49]),xytext=(2.99,.84),
                arrowprops={"arrowstyle":"-","linestyle":(0,(2,2)),"color":"#526970","lw":.9},zorder=1)
    fig.savefig(HERE/"figures"/"physical_pairs.png",dpi=260,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    draw()

"""Tune a memory-matched mixed bank of one four-cubie pattern and four complementary triples."""

import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from observations import HERE, TRANS, build

TRIPLES = np.array(list(itertools.combinations(range(6), 3)))
QUADS = np.array(list(itertools.combinations(range(6), 4)))
# For a chosen four-piece pattern, each of the four triples contains both omitted cubies and one member of the pattern.
COMPLEMENT = np.array(
    [[j for j, t in enumerate(TRIPLES) if len(set(t) - set(q)) == 2] for q in QUADS]
)
SECOND = np.array(
    [
        [(3 * ((m // 3 + offset) % 6) + p) for offset in range(1, 6) for p in range(3)]
        for m in range(18)
    ]
)


def bounds_for_all(engine, states, x, mask):
    from engine import features

    out1 = []
    out2 = []
    base = np.arange(6)
    lut = np.array(
        [[(i // (3**j)) % 3 - 1 for j in range(3)] for i in range(27)], np.int8
    )
    for i in range(0, len(states), 128):
        s = states[i : i + 128]
        first = TRANS[base, np.arange(18)[:, None], s[:, None, :]]
        xx = features(engine, first.reshape(-1, 6)).reshape(len(s), 18, 19, 15)
        quad = np.take_along_axis(xx, SECOND[None, :, :, None], 2)
        quad = np.concatenate([xx[:, :, 18:19], quad], 2)
        raw = x[i : i + len(s), :, 38:].reshape(len(s), 18, 20, 8)[:, :, :, 0]
        d = lut[mask[i : i + len(s)]].reshape(len(s), 18, 20, 15).transpose(0, 1, 3, 2)
        tri = np.concatenate([raw[:, :, None, :], raw[:, :, None, :] + d], 2)
        h = np.maximum(quad, tri[:, :, :, COMPLEMENT].max(-1)).astype(np.uint8)
        sums = (quad + tri[:, :, :, COMPLEMENT].sum(-1)).astype(np.uint8)
        out1.append(h)
        out2.append(sums)
    return np.concatenate(out1), np.concatenate(out2)


def mix_scores(h, z, w, beta):
    score = h + w * z / 5
    return -score[:, :, 1:].min(2) - beta * score[:, :, 0]


def main(a):
    engine = build()
    opts = []
    choices = {}
    for name in ["validation", "extra", "fresh", "official"]:
        source = np.load(
            (a.cache if name == "fresh" else a.labels) / f"{name}-labels.npz"
        )
        y = source["y"]
        x = np.load(a.cache / f"{name}.npy")
        packed = np.load(a.cache / f"{name}-mask.npy")
        h, z = bounds_for_all(engine, source["s"], x, packed)
        if name == "validation":
            for w in [0, 0.1, 0.25, 0.5, 1.0, 2.0]:
                for b in [0, 0.1, 0.25, 0.5, 1.0]:
                    sc = mix_scores(h, z, w, b).argmax(1)
                    acc = y[np.arange(len(y))[:, None], sc].mean(0)
                    k = int(acc.argmax())
                    opts.append((float(acc[k]), int(k), w, b))
            v, k, w, b = max(opts, key=lambda v: v[0])
            choices = dict(
                selected_quad=QUADS[k].tolist(),
                selected_triples=TRIPLES[COMPLEMENT[k]].tolist(),
                w=w,
                beta=b,
                accuracy=v,
                grid=opts,
                distance_bytes=int(24**4 + 4 * 24**3),
            )
            (a.out / "mixed.json").write_text(json.dumps(choices, indent=2) + "\n")
        pred = mix_scores(h[:, :, :, k], z[:, :, :, k], w, b).argmax(1)
        np.save(a.cache / f"{name}-mixed-pred.npy", pred)
        print(name, float(y[np.arange(len(y)), pred].mean()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())

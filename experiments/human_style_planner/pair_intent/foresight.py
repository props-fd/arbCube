"""Use human action distributions to forecast which candidate pieces will move."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "mlp_baseline"), str(ROOT / "model"), str(ROOT)]
from data import cube_graph as cg
from solver import cube
import dataset
from classical import tree_features, scores
from cubie_policy import geometry
from history_policy import open_history_policy
from opening_control import DenseEnsemble
from evaluate import cluster


def query_inputs(d):
    # The recorded array stores the state before the action; solve-local offsets cannot cross a solve.
    with np.load(ROOT / "data/human_states.npz") as f:
        board, moves, ids = f["state"], f["move"], f["solve_id"]
    with gzip.open(ROOT / "data/human_trajectories.jsonl.gz", "rt") as f:
        human = {r["id"]: int(r["row_id"]) for r in map(json.loads, f)}
    offsets = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
    rows = np.array([offsets[human[s]] + t for s, t in zip(d["id"], d["now"])])
    history = np.full((len(rows), 2), 27)
    for k in (1, 2):
        use = d["now"] >= k
        history[use, -k] = moves[rows[use] - k]
    return board[rows], history


def action_effects(d, boards):
    dist, cnext, enext = dataset.pair_distances()
    cross = d["cross"]
    grip = boards[:, 4::9]
    effects = []
    home_corner, home_edge = dataset.piece_codes(cg.GOAL)
    for i, q in enumerate(dataset.SLOT_SPINS):
        c = d["features"][:, i, 4]
        e = d["features"][:, i, 5]
        # Translate a physical face turn in the held view into the target pair's standardized frame.
        oriented = np.array(
            [np.argsort(cg.GOAL[q][4::9])[cube.ALIGN[v][1]] for v in cg.FACES]
        )
        cid = np.array([cg.FACES.index(v) for v in cross])
        face = oriented[cid[:, None], grip]
        turns = 3 * np.repeat(face, 3, axis=1) + np.tile(np.arange(3), 6)
        cn = cnext[turns, c[:, None]]
        en = enext[turns, e[:, None]]
        after = dist[cn, en]
        gain = dist[c, e][:, None] - after
        change_c = cn != c[:, None]
        change_e = en != e[:, None]
        effects.append(
            np.stack(
                [
                    gain,
                    gain > 0,
                    gain < 0,
                    change_c,
                    change_e,
                    change_c & change_e,
                    (cn == home_corner),
                    (en == home_edge),
                ],
                -1,
            )
        )
    return np.stack(effects, 1).astype("float32")


@torch.inference_mode()
def lookahead(predictor, boards, hist):
    # Marginalize over each single grip rotation so all probabilities refer to a face of the present held board.
    output = []
    for lo in range(0, len(boards), 512):
        s = boards[lo : lo + 512]
        h = hist[lo : lo + len(s)]

        def infer(x, hist):
            return (
                predictor(torch.as_tensor(x.copy()), torch.as_tensor(hist.copy()))[0]
                .softmax(1)
                .numpy()
            )

        direct = infer(s, h)
        net = direct[:, :18].copy()
        for rot in range(18, 27):
            h2 = np.column_stack([h[:, 1], np.full(len(s), rot)])
            p = infer(s[:, cg.PERMS[rot]], h2)[:, :18]
            perm = (
                3 * cg.GOAL[cg.PERMS[rot]][4::9][np.arange(18) // 3] + np.arange(18) % 3
            )
            net += direct[:, [rot]] * p[:, np.argsort(perm)]
        net /= net.sum(1, keepdims=True)
        output.append(net)
    return np.concatenate(output)


def run(a):
    d = np.load(a.data)
    torch.set_num_threads(2)
    boards, hist = query_inputs(d)
    action = action_effects(d, boards)
    x = tree_features(d["features"], d["available"]).astype("float32")
    train, val, test = [d["split"] == i for i in range(3)]
    mask = d["available"]
    labels = d["label"]
    y = np.arange(4)[None, :] == labels[:, None]
    summary = {}
    for arm in ("graph", "mlp"):
        model = (
            open_history_policy(ROOT / "model/checkpoints/cubie_graph_ensemble.pt")
            if arm == "graph"
            else DenseEnsemble(ROOT / "mlp_baseline/results", geometry)
        )
        p = lookahead(model, boards, hist)
        # Three conditional ranks summarize the effects of the highest probability physical turns.
        select = p.argsort(axis=1)[:, ::-1]
        most = np.take_along_axis(
            action,
            np.broadcast_to(
                select[:, None, :3, None], (len(x), 4, 3, action.shape[-1])
            ),
            axis=2,
        )
        predicted = np.einsum("nt,ncte->nce", p, action)
        predictors = np.concatenate(
            [x, predicted, most.reshape(len(x), 4, -1)], axis=-1
        )
        best = float("inf")
        select_curve = []
        for leaves in (15, 31):
            tree = HistGradientBoostingClassifier(
                max_leaf_nodes=leaves,
                max_iter=100,
                l2_regularization=2.0,
                min_samples_leaf=35,
                random_state=224,
                learning_rate=0.12,
                early_stopping=False,
                warm_start=True,
            )
            for steps in (100, 240):
                tree.set_params(max_iter=steps).fit(
                    predictors[train][mask[train]], y[train][mask[train]]
                )
                pred = scores(tree, predictors[val], mask[val])
                loss = float(-np.log(pred[np.arange(len(pred)), labels[val]]).mean())
                select_curve.append([leaves, steps, loss])
                if loss < best:
                    best = loss
                    joblib.dump(tree, a.out / f"fore_{arm}.joblib", compress=3)
        tree = joblib.load(a.out / f"fore_{arm}.joblib")
        pred = scores(tree, predictors[test], mask[test])
        np.save(a.out / f"fore_{arm}.npy", pred)
        summary[arm] = dict(validation_grid=select_curve, best_validation_nll=best)
        print(arm, summary[arm], flush=True)
    comparison = {}
    base = np.load(a.out / "decisions.npz")
    for seen in (0, 2):
        keep = base["observed"] == seen
        acts = base["athlete"][keep]
        probs = {
            "graph_forecast": np.load(a.out / "fore_graph.npy"),
            "mlp_forecast": np.load(a.out / "fore_mlp.npy"),
            "supervised_graph": base["graph"],
            "flat": base["flat"],
            "boosted": base["boosted"],
            "shared": base["shared"],
        }
        hits = {
            k: (p[keep].argmax(1) == base["label"][keep]).astype(float)
            for k, p in probs.items()
        }
        comparison[seen] = {
            "accuracy": {k: cluster(v, acts) for k, v in hits.items()},
            "graph_forecast_minus": {
                k: cluster(hits["graph_forecast"] - v, acts)
                for k, v in hits.items()
                if k != "graph_forecast"
            },
        }
    (a.out / "foresight.json").write_text(
        json.dumps(dict(settings=summary, comparison=comparison), indent=2) + "\n"
    )
    print({k: v["accuracy"] for k, v in comparison.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        run(parser.parse_args())

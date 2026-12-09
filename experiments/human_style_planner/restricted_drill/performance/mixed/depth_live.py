"""Run the depth-trained policy or same-input controls directly from cube coordinates."""

from pathlib import Path
import torch
import numpy as np
from joblib import load
import json
from depth_model import DepthNetwork
from transforms import MAP, G_SWAP, transform_all
from mixed import features, init, init_custom, custom_features
from functools import lru_cache


@lru_cache(maxsize=3)
def table_engine(size):
    if size == "balanced":
        return init_custom([(5, 0), (5, 13), (5, 6), (2, 5)])
    return init(size=size)[0]


def observation(board, grammar, base, size=2):
    g = np.asarray(grammar, dtype="u1")
    values = []
    for j, (key, mm) in enumerate(zip(transform_all(board), MAP)):
        t = features(table_engine(size), key, G_SWAP[g] if j % 2 else g)
        values.append(t[:, mm][:, :, [0] + list(mm + 1)])
    vals = np.stack(values)
    summed = vals.sum(0, dtype="u2").astype("u1")
    if size == "balanced":
        x = np.concatenate((*values, np.tile(summed, (1, 1, 1, 4)), base), -1)
    else:
        x = np.concatenate((vals.max(0), summed, base), -1)
    x[base[..., 0] == 255] = 255
    return x


def init_policy(path=None, kind="gnn", device="cpu", controls=None, size=2):
    if kind == "gnn":
        ck = torch.load(Path(path), map_location="cpu", weights_only=True)
        net = DepthNetwork(ck["kind"]).to(device)
        net.load_state_dict(ck["params"])
        net.eval()
    else:
        record = json.loads((Path(controls) / "selection.json").read_text())
        if kind == "boost":
            tree = load(Path(controls) / "boost.joblib")
        from depth_control import score as hscore
        from boost2 import features as boost_features

    def score(b, g, base):
        x = observation(b, g, base, size=size)
        if kind == "gnn":
            with torch.inference_mode():
                return net(torch.as_tensor(x, device=device))[0].cpu().numpy()
        x = x.astype("f4")
        valid = x[..., 0] != 255
        x[..., 16:32] *= 0.25
        x[~valid] = 255
        h = (
            hscore(x, record["hand_grid"]["w_beta_gamma"])
            * record["hand_grid"]["temperature"]
        )
        if kind == "hand":
            return h
        f, l = boost_features(x)
        raw = np.zeros(l.shape)
        raw[l] = tree.decision_function(f[l])
        clip = record.get("logit_clip")
        raw = np.clip(raw, -clip, clip) if clip else raw
        s = record["selected"]
        return np.where(l, s["temperature"] * raw + s["weight_h"] * h, -1000)

    return score

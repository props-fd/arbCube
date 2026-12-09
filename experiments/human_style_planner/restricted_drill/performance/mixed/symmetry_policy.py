"""Score arbitrary boards under four symmetry-related views of the same distance tables."""

from pathlib import Path
import torch
import numpy as np
from mixed import init, features
from transforms import transform_all, MAP, G_SWAP
from model import Policy
from baseline import hand
from functools import lru_cache


@lru_cache(maxsize=1)
def engine():
    return init(size=2)[0]


def observation(board, grammar, base, also_full=False):
    g = np.asarray(grammar, dtype="u1")
    x = None
    views = []
    for i, (key, mm) in enumerate(zip(transform_all(board), MAP)):
        z = features(engine(), key, G_SWAP[g] if i % 2 else g)
        z = z[:, mm][:, :, [0] + list(mm + 1)]
        x = z if x is None else np.maximum(x, z)
        if also_full:
            views.append(z)
    if also_full:
        y = np.concatenate(views + [base], axis=-1)
        y[base[..., 0] == 255] = 255
        return y
    x[base[..., 0] == 255] = 255
    return np.concatenate((x, base), -1)


def init_policy(path=None, device="cpu", classical=False):
    if not classical:
        ck = torch.load(Path(path), map_location="cpu", weights_only=True)
        net = Policy(ck["kind"], ck["width"]).to(device)
        net.load_state_dict(ck["state"])
        net.eval()

    def score(b, g, base):
        x = observation(b, g, base, also_full=classical)
        if classical:
            return hand(x.astype("f4"), (0.1, 1.5, 0))
        with torch.inference_mode():
            return net(torch.as_tensor(x, device=device)).cpu().numpy()

    return score

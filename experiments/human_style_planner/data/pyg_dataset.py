"""A memory-efficient PyTorch Geometric InMemoryDataset for annotated CFOP turns."""

from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import one_hot
from torch_geometric.data import Data, InMemoryDataset

try:
    from .cube_graph import EDGE, ETYPE
except ImportError:
    from cube_graph import EDGE, ETYPE


class CubeTrajectoryDataset(InMemoryDataset):
    """Return one 54-sticker graph per move, with shared topology and slot one-hots.

    `split` is train, validation, test, judge or None; synthetic contains train only.
    The backing tensors are kept in RAM, and shared static graph features are only
    combined when a batch is requested. This saves ~8 GiB of repeated slot one-hots.
    """

    def __init__(self, root, source="human", split=None, transform=None):
        super().__init__(root=str(root), transform=transform)
        if source not in ("human", "synthetic"):
            raise ValueError("Unknown trajectory source")
        labels = {"train": 0, "validation": 1, "test": 2, "judge": 3}
        if split is not None and split not in labels:
            raise ValueError("Unknown split")
        with np.load(Path(root) / (source + "_states.npz")) as arr:
            mask = slice(None) if split is None else arr["split"] == labels[split]
            tensors = {k: torch.from_numpy(arr[k][mask].copy()) for k in arr.files}
        self._data = Data(**tensors)
        self.slices = None
        self.edge_index = torch.as_tensor(EDGE, dtype=torch.long)
        self.edge_type = torch.as_tensor(ETYPE, dtype=torch.long)
        self.edge_attr = one_hot(self.edge_type, num_classes=2).float()
        self.slot = torch.eye(54)

    def len(self):
        return self._data.move.shape[0]

    def get(self, idx):
        colors = self._data.state[idx].long()
        features = torch.cat((one_hot(colors, 6).float(), self.slot), dim=1)
        d = Data(
            x=features,
            edge_index=self.edge_index,
            edge_type=self.edge_type,
            edge_attr=self.edge_attr,
            y=self._data.move[idx : idx + 1].long(),
            color=colors,
            num_nodes=54,
        )
        for field in (
            "move",
            "stage",
            "remaining",
            "solve_id",
            "split",
            "sub8",
            "action_origin",
            "stage_origin",
        ):
            d[field] = self._data[field][idx : idx + 1].long()
        return d

"""Count learned scalars, numeric buffers and distance storage separately for deployed value scorers."""

import json
import argparse
from pathlib import Path
import torch
from values import ValueNet
from observations import HERE


def main(out):
    report = {}
    for p in sorted(out.glob("v_*.pt")):
        ck = torch.load(p, weights_only=True, map_location="cpu")
        model = ValueNet(ck["kind"], ck["width"])
        model.load_state_dict(ck["state"])
        params = sum(t.numel() for t in model.parameters())
        learned_size = sum(t.numel() * t.element_size() for t in model.parameters())
        bufs = sum(t.numel() * t.element_size() for t in model.buffers())
        report[ck["kind"]] = dict(
            parameters=params,
            trainable_bytes=learned_size,
            tensor_buffer_bytes=bufs,
            distance_bytes=285264,
            combined_raw_bytes=learned_size + bufs + 285264,
            serialized_checkpoint_bytes=p.stat().st_size,
        )
    (out / "value_capacity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=HERE / "results", type=Path)
    main(p.parse_args().out)

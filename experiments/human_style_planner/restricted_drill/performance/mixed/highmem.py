import numpy as np, json
from pathlib import Path


def measure(split):
    z = np.load("data3/" + split + ".npz")
    a = np.concatenate((z["x"], z["base"]), -1)
    y = z["y"].reshape(-1, 6)
    h = a.max(-1).astype("i2")
    scr = -np.maximum(h[:, :, 0], h[:, :, 1:].min(2) + 1) - 0.1 * h[:, :, 0]
    hits = y[np.arange(len(y)), scr.argmax(1)]
    return {"correct": int(hits.sum()), "n": len(hits), "accuracy": float(hits.mean())}


schema = json.loads(Path("data3/schema.json").read_text())
out = dict(
    entries=schema["entries"],
    validation=measure("validation"),
    test=measure("test"),
    rule="maximize negative max of root and minimum child distance plus one, breaking ties by minimum root bound, then action index",
)
Path("large_table.json").write_text(json.dumps(out, indent=2))
print(out)

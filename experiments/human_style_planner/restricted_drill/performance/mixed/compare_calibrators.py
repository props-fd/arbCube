"""Select a regularized or conventional boosting control using validation results only."""

from pathlib import Path
import json, shutil

root = Path(__file__).resolve().parent
folder = root / "big_selected"
folder.mkdir(exist_ok=True)
candidates = []
for name in ("big_controls", "big_controls_reg"):
    z = json.loads((root / name / "selection.json").read_text())
    z["logit_clip"] = 15 if name.endswith("reg") else None
    z["regularized"] = bool(name.endswith("reg"))
    (root / name / "selection.json").write_text(json.dumps(z, indent=2))
    candidates.append((z["selected"]["selection"], name))
_, selected = min(candidates)
for f in (root / selected).iterdir():
    if f.is_file():
        shutil.copy2(f, folder / f.name)
record = {
    "selection": "lower one-third original and two-thirds deeper validation cross entropy",
    "candidates": candidates,
    "selected": selected,
}
(folder / "regularization.json").write_text(json.dumps(record, indent=2))
print(record)

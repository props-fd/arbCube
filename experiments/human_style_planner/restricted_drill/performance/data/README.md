# Depth curriculum and independent evaluation boards

The original drill supplies 19,386 training boards with open-rule distances of 7–11. These files extend the study to harder boards. Each physical board has four turn rules. The `y` array marks every legal first command on a shortest solution. The `routes` array includes a complete shortest witness for every rule. Move indices 0–5 denote U, U2, U', R, R2, R'. The exact reference may use a half turn in a restricted rule only when that rule permits it as one command.

| File | Boards | Open-rule distance | Purpose |
|---|---:|---|---|
| hard_panel.npz | 1,200 | 12–14 | Initial test of transfer and development panel for the new curriculum |
| hard_train.npz | 18,000 | 12–15 | Additional training data |
| hard_val.npz | 1,600 | 12–15 | Select checkpoints, fit baselines and calibrate ensembles |
| extra_far.npz | 36,000 | 12–15 | Additional training boards for the final scaling experiment |
| confirmation.npz | 1,950 | 12–14 | New board-disjoint and symmetry-disjoint performance confirmation |

Physical symmetries here interchange the two faces, reverse both quarter-turn directions, or do both. The confirmation panel has 1,950 distinct orbits and shares zero with the training, validation, original test, and development boards. All 235,000 new stored reference routes were replayed under the indicated rules to the solved 54-sticker board. A separate bidirectional search using sticker permutations certified a sample of 96 distances in each of the development and confirmation panels. [Split and route audit](split_audit.json) · [Confirmation distance certificates](confirmation_certificate.json) · [Experimental protocol](panels_protocol.json)

Run these commands from the performance directory. The data generator uses randomized alternating-face scramble words and retains a word only after exact distance certification. It enforces uniform numbers per distance stratum, so these samples describe this defined drill distribution. The bounded reference search consults full-state tables only to generate targets and evaluation certificates.

```sh
python data/hard_panel.py --drill-dir .. --out data/hard_panel.npz
python data/extra_train.py --drill-dir .. --hard data/hard_panel.npz --out data
python data/extra_train.py --drill-dir .. --hard data/hard_panel.npz --out data --panel-name confirmation --max-depth 14 --seed 8861097 --exclude data/hard_train.npz data/hard_val.npz --val 650
python data/extra_train.py --drill-dir .. --hard data/hard_panel.npz --out data --panel-name extra_far --max-depth 15 --seed 130981 --exclude data/hard_train.npz data/hard_val.npz data/confirmation.npz --val 9000
python data/audit_panels.py --drill .. --extra data --out data/split_audit.json
```

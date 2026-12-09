# Prospective center-based policy switch

The first audit suggested that the 3³-trained GNN excels on outer-only 4³ scrambles and loses that advantage when centers change faces. This follow-up checks one fixed response to that observation on a fresh suite.

* At **each beam state**, use sticker-count logits if any single-sticker cubie shows a color different from the color of its current face. Otherwise use frozen GNN logits. This rule has no temperature, threshold to fit, or fitted target weights.
* Use the same comparison policies as the first audit, the frozen checkpoint alone and sticker count alone. Each uses the archived beam search, width 32 and a cap of generating depth + 4.
* Use suite seed 8365173 and both 4³ and 5³. Draw 40 starts per puzzle × depth (4 and 6) × regime (only outer turns or at least one inner turn), giving 320 starts. Reject prior-audit endpoints and duplicates within this follow-up for each puzzle. Do not alter the rule after seeing these outcomes.
* Primary outcome is the paired solve-fraction change against the frozen GNN over an equally weighted mix of the eight cells. Compare with sticker count as well. Report per-cell paired wins and losses and uncertainty, including any cost to outer-only success. Resample paired starts within each cell to quantify uncertainty in the equal-weight summary.
* Replay every returned path. Record per-start paths and hashes, and the number of frontier states routed to each policy per cell.

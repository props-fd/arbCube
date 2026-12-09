# What do two cubers do with the same scramble?

This supplementary evaluation uses human choices directly. Its selection rules and outcomes were written before scoring any planner on this panel. Use all scramble states in the held-out policy test fold with at least two different official reconstructions, retaining all eligible human moves. Group by exact fixed-frame physical state, with one reference per person. This is a repeated-observation analysis within the original test cohort. The new independent benchmark uses other starts.

Two primary outcomes are the first physical face turn after inspection and the cross color chosen by the person. Compare each proposed answer with each available recording on that start, then average the within-start proportions so that starts with more recordings have equal weight. Count the cross only for direct human annotations whose final annotated cross position uniquely has four solved cross edges around one center. A viewing rotation has zero turn cost. Neighboring turns around the same face are combined under the existing canonical half-turn convention. For a real-human baseline, compare every person to the other people on that start, excluding themselves. Report the subset of starts contributing at least two usable human choices for that metric. Agreement between two recorded people is a descriptive reference and need not upper-bound a model's accuracy.

Baseline arms are the training-fold most frequent choice, rule-based CFOP, the released graph policy, and the independently tuned boosted trees. The extension additionally reports the validation-selected piece graph and revised search where available. Each method gets exactly the same starts. Show uncertainty using a paired bootstrap over distinct starts. Recurring athletes and public reconstructions limit generalization. Recognition, physical execution time and finger placement are outside the observations.

## Reproduce the reported choices

Run from the project root. The saved plans, raw case-level proportions and training-mode choices are included. The original learned style evaluator plays no part in these scores.

```sh
python human_agreement/evaluate.py --build
python human_agreement/candidate_coverage.py
python human_agreement/candidate_coverage.py --expanded
python human_agreement/evaluate.py human_agreement/original.jsonl human_agreement/trees.jsonl human_agreement/piece.jsonl human_agreement/mean_graph.jsonl human_agreement/short_piece.jsonl human_agreement/short_tree.jsonl human_agreement/combined_piece.jsonl
```

Cross-color decisions use the center color attached to the uniquely completed cross in the view at the end of the directly annotated cross. All four edges, including their side stickers, must match their centers. The first physical turn uses the fixed original frame. Of the 42 starts, 33 have two people, four have three and five have five. The underlying attributed recordings appear in the human trajectories file, keyed by solve ID. Repeated starts favor a small set of well-documented competitors.

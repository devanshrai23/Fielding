# Gating implementation and experiment protocol

FIELDING (Li et al., AISTATS 2026) already combines individual migration
with selective global reclustering. This extension adds a group-level
performance gate with optional two-window smoothing. An earlier temporal
novelty filter was removed: in recorded runs it never changed a decision.

The gate uses assigned-cluster evaluation accuracy, timestamped by training
round. Once clustered models exist, global-model evaluations are excluded.
The existing test loader supplies these observations: experiments must reserve
an independent final test set before claiming unbiased generalization results.
A separate validation split is not created automatically by this change.

With smoothing enabled, compare two adjacent windows of W observations (six
observations for W=3). Raw impact is a counterfactual diagnostic, not an earlier
mandatory gate. Insufficient window history falls back to raw impact; no usable
accuracy history preserves original FIELDING behavior. Threshold .05 means five
percentage points. Group impact is the mean across clients with observations.

Rejected drift remains pending. Fresh observations reconsider it. Repeated calls
with identical measurement histories reuse the decision and do not advance
counters.

The FMoW 200-round profile enables smoothing. For ablations use identical
configurations and seeds, varying only the gating flags: baseline, raw impact
and smoothed impact (scripts/generate_fmow_configs.py writes such a set). Run
multiple seeds and save resolved configurations, source revision, per-round
accuracy and timing. scripts/run_cityscape_sweep.sh does this for the
threshold and window sweep on Cityscapes.

Gate approvals are not actual global reclustering events. The label-based path
logs ACTUAL_GLOBAL_RECLUSTER separately. Smoothing counters describe decisions
on the observed trajectory, not causal baseline savings. Report actual global
operations, migrations, communication, elapsed time, evaluation cost, tail-client
accuracy, and recovery delay. The reported results and their limitations are
in paper/main.pdf.

Run: bash tests/run_all.sh
The regression suite extracts the actual gate via AST, avoiding the GPU/runtime
imports. Full distributed integration and dataset benchmarks require the
FedScale/PyTorch environment and datasets.

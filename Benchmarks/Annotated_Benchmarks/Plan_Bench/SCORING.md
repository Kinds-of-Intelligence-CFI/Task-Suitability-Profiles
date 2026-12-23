# PlanBench replay scorer

Run these commands from the repository root with Python 3.10 or later. The offline checks use the standard library only. The existing Inspect task uses the same scorer for new runs.

    python -m unittest Benchmarks.test_planbench_scoring -v
    python -m Benchmarks.rescore_planbench path/to/run.eval --output replay.csv

Pass multiple .eval or Inspect JSON log paths before --output to audit a batch. Choose a new output path each time. The command does not contact a model, modify the log or merge results into the study. It writes one row per sample and epoch. Check model versions, IDs, retries, duplicate runs, reference versions and sample coverage before any merge.

## Scoring rules

The scorer reads the final submitted answer, without the old model-based conversion. It parses the last statement of the prompt to separate the problem from worked examples.

- Plan generation, reuse, generalisation and goal variants require every action to be legal and the final state to satisfy all requested goals. Alternative sequences are allowed. The score reflects achieved goals. It does not evaluate how the answer was derived.
- Optimality also requires at most as many unit-cost actions as the supplied reference. The scorer checks that the reference is executable. It does not independently prove shortest path optimality.
- Replanning replays the executed prefix and applies the unexpected event before checking the answer. An explicit NO ACTIONS passes only if the resulting state already satisfies the goal. Blank answers require review.
- Verification requires VALID, INVALID STEP N for the first illegal move, or INVALID GOAL for executable plans with unmet goals. This is a verdict and error-location measure, with no free-text explanation grade. The checker verifies the reference verdict against replay.
- Execution requires exactly the final set of facts in the natural-language vocabulary shown in the prompt, including unchanged facts, in any order. Static logistics type declarations absent from the prompt example are excluded.

The supported vocabulary comes from the bundled Blocks World, mystery, logistics, obfuscated logistics and depots tasks. Answers should follow the example wording or use the corresponding parenthesised operators. Numbering, code fences and plan markers are accepted. No generative repair is applied to an ambiguous response.

## Before analysis

A blank replay score in the export means review, never a pass or an automatic failure. Inspect records N and reports review_rate separately from resolved_accuracy. Resolve these cases before estimating accuracy for the study. Publish coverage alongside any conditional accuracy. Check a stratified sample and disagreements independently, including accepted alternatives.

The old instructions appended a demand for plan steps even for verification and state prediction. Those old responses are marked for rerun. The revised task changes the prompt protocol, so keep its results separate from the historical runs. The annotated set also contains a malformed prompt, logistics_task_5_plan_generalization_2, with conflicting package locations. Repair the source and rerun it or document exclusion. The regression test expects this item to remain flagged until repaired.

The reference suite is an internal consistency check against the bundled problems. It is not independent validation against an external planner. Raw model responses need their own checks. Keep logs private and do not commit them.

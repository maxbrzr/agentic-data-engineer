---
name: tabular-augmentation
description: Training-data augmentation for tabular and time-series datasets (measurement noise, SMOTE, Borderline-SMOTE, ADASYN, SMOTENC/SMOTEN, oversampling, smoothed bootstrap, temporal interpolation) written as augment.py with the ade_augment library. Use ONLY when the system prompt's Data augmentation section says augmentation is enabled and the tabular skill was selected.
---

# Tabular augmentation skill

Load this skill only when the system prompt's `Data augmentation` section states
that augmentation is enabled, and only after the `tabular` skill has been loaded and
the original train/test split is frozen. In this skill, "main prompt" means the
system prompt together with the `tabular` skill.

General augmentation rules: augment training data only; never augment test data
and never modify raw source files or the canonical split. Every derivative is
generated from one or more original training observations and keeps their
targets. Reproducibility, seeding and lineage are handled by the `ade_augment`
library; your job is to choose justified methods, parameters and counts.

## Scope

Loading this skill requires actual additional training rows. Follow the main
prompt's splitting, information-preservation and preprocessing rules; no model
training is required.

Support independent observations with a scalar classification or regression target.
Do not apply row-wise perturbations to ordered sequences or linked measurements
without a task-specific method preserving those dependencies. Fail clearly when
no justified augmentation is available; do not switch tasks or invent target values.

## How augmentation works here

Augmentation is code, not a tool call (`<fmt>` below is the manifest format
from the system prompt, `csv` or `parquet`): you write `output_dir/augment.py`,
which the published dataset ships next to `processor.py`. After `process()`
has written the canonical split, `augment(split_dir)` adds
`train_augmented.<fmt>`, `augmentation.csv` and
`train/augmented/`. It never changes `train.<fmt>`,
`test.<fmt>` or existing assets. The host re-runs `process()` and
`augment()` in an isolated container and rejects the run unless all four
manifests/audit files are byte-identical.

`augment.py` may only use the installed `ade_augment` library. The host parses
it and rejects anything else (other imports, loops, file access, numpy,
computed arguments). The allowed shape is:

```python
"""<one line: what is augmented and why>"""
from pathlib import Path

from ade_augment import Augmenter, tabular

SEED = 42


def augment(split_dir: Path) -> None:
    aug = Augmenter(split_dir, seed=SEED, target="<split-driving target>")
    aug.apply(tabular.additive_noise, columns=["temperature"], std=0.2)
    aug.apply(tabular.smote, columns=["temperature", "pressure"], balance=True)
    aug.write()
```

- `Augmenter(split_dir, seed=..., target=..., file_column=...)`: `target`
  names the split-driving target (needed for class balancing);
  `file_column` is only needed when the manifest has several
  `*_file_name` columns.
- `aug.apply(<method>, copies=1, where={"column": value or [values]}, **params)`:
  one call per method. `copies` variants per selected original training row
  (per-row methods); `where` restricts the source rows, e.g. to one class.
  Parameters given as `[low, high]` are sampled per variant; a scalar is fixed.
  Methods are applied to originals only, never chained on derivatives.
- Arguments must be literals or UPPER_CASE module constants.
- The library derives every variant's seed from `SEED`, names files
  collision-free, keeps targets and all non-transformed columns, records the
  realized parameters and writes the lineage audit. Do not write
  `augmentation.csv` yourself.
- Unknown parameters, missing required ones, a `where` that selects nothing
  and geometric methods on data with annotation columns (masks, boxes,
  segments) raise errors; fix the call instead of working around it.

Workflow:

1. Freeze the canonical split first: `process(dataset_dir, output_dir)` has
   written `train.<fmt>`/`test.<fmt>` and their assets.
2. Choose methods and counts (next section) and write `output_dir/augment.py`.
3. Run it from a scratch script in `/tmp`: load `output_dir/augment.py` and
   call `augment(output_dir)`. Run it twice and confirm that
   `train_augmented.<fmt>` and `augmentation.csv` are unchanged.
4. Compare per-class counts and column ranges of `train_augmented` with `train`.
5. Validate (see below), adjust methods or counts in `augment.py` and rerun
   until validation passes.

## Select transformations

Transform only documented input measurements whose plausible variation leaves
all known target candidates and annotations unchanged. Missing target annotations
do not establish label invariance; use task evidence. Targets, IDs, timestamps,
group keys and provenance are never distance or noise inputs. Do not numerically
interpolate categorical values; use category-aware methods below. Synthetic time
coordinates are allowed only under the temporal interpolation rule.

| Method | Operation and conditions |
| --- | --- |
| Additive measurement noise | Add zero-mean noise justified by measurement uncertainty; respect units, valid ranges and joint constraints. |
| Multiplicative measurement variation | Apply a positive factor when proportional measurement variation is meaningful and target-preserving; preserve signs and physical constraints. |
| SMOTE (numeric classification oversampling) | Select an original training sample from a class to oversample and randomly choose one of its eligible same-class k-nearest neighbors in feature space. Generate `x_new = x_a + lambda * (x_b - x_a)` with a random scalar weight shared across features; reject identity outcomes. This uses linear feature-space interpolation, not temporal interpolation or missing-value imputation. Exclude IDs and targets from distances; justify scaling, metric, k and class sampling counts from original train. Require enough compatible neighbors and plausible joint values. |
| Borderline-SMOTE (borderline-1) | Detect minority-class training samples near a class boundary using neighborhoods containing all classes, then generate samples toward compatible same-class neighbors. Use borderline-1 under this policy; variants using other-class generating neighbors are excluded by the target-compatibility rule. Check noise and outliers before selecting boundary samples. |
| ADASYN | Allocate more synthetic samples to minority-class training samples with a higher proportion of other-class neighbors, then interpolate toward eligible same-class neighbors. This adaptive allocation differs from selecting only borderline samples. Check noise, outliers and overlap; record achieved counts, which can differ from requested counts. |
| SMOTENC / SMOTEN | Use SMOTENC for mixed continuous/categorical inputs and SMOTEN for all-categorical inputs. Declare categorical fields explicitly; preserve valid categories and joint constraints. Never interpolate category codes or one-hot vectors as continuous measurements. |
| Random oversampling | Sample original training rows with replacement under an explicit, justified count policy. Exact copies are allowed for this method only; report them as duplicates, not new information. |
| Smoothed bootstrap | For continuous numeric measurements, sample training parents and add noise with a documented dispersion/shrinkage policy. Standard noise distributions may be unbounded; reject physically invalid proposals under this policy. Respect correlated features and physical constraints; do not perturb categorical codes. |
| Temporal linear interpolation | Add synthetic training observations at interior times between compatible measurements in the same entity, recording and continuous segment. Use actual elapsed-time weights for irregular sampling; require documented smoothness, bounded gaps and stable labels. No extrapolation, crossing recording gaps or label transitions. |
| Gap interpolation (re-admission) | Re-admit an observation that `parse()` excluded only because a model-input measurement was missing, by interpolating the missing values between original training rows of the same entity, recording and continuous segment. Allowed only when the frozen split assigns that entity, recording or time range to train; such observations in test stay excluded. Same conditions as temporal linear interpolation; the observation's own known values and target are kept unchanged. |

The conditions above are project eligibility rules, not universal guarantees of
label preservation or properties of every library implementation.

Do not apply methods automatically. Derive strengths, affected fields, sampling
rules and variant counts from domain evidence and original train, with no universal
numeric defaults or test-data tuning. A small change is not automatically safe,
especially for regression, threshold labels or fault detection. Training spread
alone does not establish measurement uncertainty or label invariance.

Preserve dependencies between measurements and recompute derived input fields from
their documented formulas. Never perturb one-hot columns independently, round
continuous perturbations into invented discrete values, or clip invalid rows into
plausibility. Exclude methods requiring changed targets. Cross-class mixup with
soft labels, regression-target interpolation and generative synthesis remain outside
this policy. Do not remove baseline rows through undersampling or cleaning samplers.

For multi-parent methods, all parents must have matching known values for every
retained target candidate and compatible annotations; missing labels do not prove
compatibility. Same-class membership alone does not prove a plausible interpolation.
For regression, use target-preserving noise/scaling or duplication when justified;
do not assume interpolated inputs preserve a continuous outcome.

Temporal and gap interpolation are explicitly authorized only for additional
synthetic training rows after the baseline split. It does not replace the main prompt's
alignment procedure or change original/evaluation measurements. Keep all endpoints
inside original train and preserve group/recording identity. Never use a measurement
that would be unavailable at prediction time; two-sided interpolation is unsuitable
for a causal forecasting input if its right endpoint lies in that input's future.
Interpolate compatible continuous channels coherently; copy only demonstrably
constant categorical attributes and targets. Gap interpolation fills only the
missing model-input values of a re-admitted observation, whose target must match
both endpoints; it never changes retained original rows. Non-temporal observations
with missing measurements stay excluded. Document synthetic times, endpoints,
weights, maximum gap, filled fields and causal availability. Do not apply ordinary
row-wise SMOTE to dependent time-series samples.

## Library methods

| Skill method | Library call | Parameters |
| --- | --- | --- |
| Additive measurement noise | `tabular.additive_noise` | `columns`, `std` (scalar or per-column dict, in column units), optional `clip` {column: [low, high]} |
| Multiplicative measurement variation | `tabular.multiplicative_noise` | `columns`, `sigma` (factor `exp(N(0, sigma))`, ≤ 1) |
| SMOTE | `tabular.smote` | `columns`, `k_neighbors` |
| Borderline-SMOTE (borderline-1) | `tabular.borderline_smote` | `columns`, `k_neighbors`, `m_neighbors` |
| ADASYN | `tabular.adasyn` | `columns`, `k_neighbors` |
| SMOTENC | `tabular.smotenc` | `columns` (continuous), `categorical_columns`, `k_neighbors` |
| SMOTEN | `tabular.smoten` | `categorical_columns`, `k_neighbors` (Hamming distance) |
| Random oversampling | `tabular.random_oversampling` | count parameters only |
| Smoothed bootstrap | `tabular.smoothed_bootstrap` | `columns`, `bandwidth` (× class std, ≤ 1) |
| Temporal linear interpolation | `tabular.temporal_interpolation` | `group_column`, `time_column` (numeric), `columns`, `points` |

All class-balancing methods (SMOTE family, ADASYN, oversampling, bootstrap)
take `balance=True` or `target_counts={class: total rows after augmentation}`
and optionally `class_column`. They count classes over the whole training split
and draw parents from the rows `where` selects. Neighbours are searched within
the class (Borderline-SMOTE and ADASYN also look at all classes to find
boundary rows); `columns` are used unscaled, so put comparable features in one
call. Generated values in integer columns are rounded, so column types never
change; the target column can never be perturbed. Categories in SMOTENC/SMOTEN
are the most frequent value in the neighbourhood, so no new codes appear.
Gap interpolation is **not available**: it needs rows that `process()`
excluded, which `augment()` never sees.

## Validate and report

Call the MCP tool `validate_augmentation` (Pi: `mcp__ade_tools__validate_augmentation`; OpenCode:
`ade-tools_validate_augmentation`) with `run_dir=output_dir`,
`modality="tabular"` and `target_columns` set to every target that must be
preserved (including alternative targets), plus `multi_label_columns` where
applicable. It compares `train.<fmt>` with
`train_augmented.<fmt>` and `augmentation.csv`: originals preserved
byte for byte, audit coverage, lineage hashes, targets preserved. Fix
problems in `augment.py` and repeat until `ok` is true. If the tool is
unavailable, report augmentation validation as blocked, never as passed.

Report in `report.md`: chosen and rejected methods with evidence, parameter
ranges, `copies`/count policy, `SEED`, original and augmented counts per class,
validation results and the paths of `augment.py`, `train_augmented`,
`augmentation.csv`. Claim success only after real variants exist and
validation passes.

---
name: image-augmentation
description: Training-data augmentation for image classification datasets (flips, brightness, contrast, small rotation, noise, blur) written as augment.py with the ade_augment library. Use ONLY when the system prompt's Data augmentation section says augmentation is enabled and the image skill was selected.
---

# Image augmentation skill

Load this skill only when the system prompt's `Data augmentation` section states
that augmentation is enabled, and only after the `image` skill has been loaded and
the original train/test split is frozen. In this skill, "main prompt" means the
system prompt together with the `image` skill.

General augmentation rules: augment training data only; never augment test data
and never modify raw source files or the canonical split. Every derivative is
generated from one or more original training observations and keeps their
targets. Reproducibility, seeding and lineage are handled by the `ade_augment`
library; your job is to choose justified methods, parameters and counts.

## Scope

Loading this skill requires actual additional training observations in
the train manifest. Implement only chosen methods using installed libraries; no model
training is required.

Support image-level single-label or multi-label classification. All retained
alternative targets and annotations must remain valid too. Reject methods that would require unsupported
box, mask, keypoint or caption transformations; never discard annotations or switch
tasks to enable augmentation. If no method is justified, stop with a clear
explanation instead of inventing variants or claiming augmentation succeeded.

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

from ade_augment import Augmenter, image

SEED = 42


def augment(split_dir: Path) -> None:
    aug = Augmenter(split_dir, seed=SEED, target="<split-driving target>")
    aug.apply(image.horizontal_flip)
    aug.apply(image.brightness, copies=2, where={"label": "scratch"}, factor=[0.8, 1.2])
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
4. Write the preview from a scratch script: `from ade_augment import image;
   image.write_preview(output_dir, output_dir / "augmentation_preview.png")`.
   Check that every used technique appears.
5. Validate (see below), adjust methods or counts in `augment.py` and rerun
   until validation passes.

## Choose methods

Derive methods, strengths, parameter ranges and variant counts from task evidence
and original training data. Do not use universal numeric defaults or tune on test.
Explain target preservation and record exact settings. Use a selected method per
variant rather than arbitrary chains.

| Method | Operation and requirements |
| --- | --- |
| Horizontal flip | Mirror left/right only when direction, handedness and text readability are irrelevant. |
| Vertical flip | Mirror top/bottom only when the resulting orientation is meaningful and target-preserving. |
| Brightness | Scale brightness only when absolute intensity is not decisive. |
| Contrast | Adjust contrast without removing subtle class evidence. |
| Small rotation | Rotate only when orientation is irrelevant; document interpolation and fill. On the fixed-size canvas, ensure no task-relevant content is cropped or obscured; otherwise skip rotation. |
| Gaussian noise | Add zero-mean noise relative to intensity scale only when noise and fine structure do not define the target. |
| Gaussian blur | Choose blur scale relative to relevant feature sizes; avoid tasks defined by fine edges or small defects. |

Do not apply every method automatically. When labels depend on fine structure,
weak contrast or defects, exclude noise and blur unless evidence supports them.
Cropping, arbitrary resizing, channel swaps, perspective warps, cutout, Mixup/CutMix and generative
synthesis are outside this policy.

Keep dimensions, mode, bit depth and color/alpha semantics. Use compatible operations
and a lossless output format; prefer PNG when it represents the data faithfully,
otherwise use a supported lossless format or report the limitation. Never silently
convert scientific, palette or high-bit-depth images to ordinary RGB. Avoid clipping
or lost task evidence. Photometric methods preserve alpha and non-image channels;
geometric methods keep all spatial channels aligned. Display-only thumbnails may be resized/converted.

## Library methods

| Skill method | Library call | Parameters |
| --- | --- | --- |
| Horizontal flip | `image.horizontal_flip` | none |
| Vertical flip | `image.vertical_flip` | none |
| Brightness | `image.brightness` | `factor` (> 0, 1 = unchanged) |
| Contrast | `image.contrast` | `factor` (> 0, 1 = unchanged) |
| Small rotation | `image.rotation` | `max_degrees` (≤ 30; angle uniform in ±max), `fill` (default 0) |
| Gaussian noise | `image.gaussian_noise` | `std` as fraction of the 0-255 range (≤ 0.5) |
| Gaussian blur | `image.gaussian_blur` | `radius` in pixels (≤ 10) |

Supported: PNG, JPEG, BMP, TIFF in modes L, RGB, RGBA (alpha preserved), scalar
`image_file_name` paths. Variants keep the source format. Multi-image
observations (list-valued paths), high-bit-depth or palette images and
annotation-aware transforms (masks, boxes, keypoints) are not supported: skip
augmentation for such data and report why.

## Validate and report

Call the MCP tool `validate_augmentation` (Pi: `mcp__ade_tools__validate_augmentation`; OpenCode:
`ade-tools_validate_augmentation`) with `run_dir=output_dir`,
`modality="image"` and `target_columns` set to every target that must be
preserved (including alternative targets), plus `multi_label_columns` where
applicable. It compares `train.<fmt>` with
`train_augmented.<fmt>` and `augmentation.csv`: originals preserved
byte for byte, audit coverage, lineage hashes, targets preserved and, for images, changed pixels. Fix
problems in `augment.py` and repeat until `ok` is true. If the tool is
unavailable, report augmentation validation as blocked, never as passed.

Report in `report.md`: chosen and rejected methods with evidence, parameter
ranges, `copies`/count policy, `SEED`, original and augmented counts per class,
validation results and the paths of `augment.py`, `train_augmented`,
`augmentation.csv` and `augmentation_preview.png`. Claim success only after real variants exist and
validation passes.

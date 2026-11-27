---
name: image
description: Image datasets where image files are the model inputs (classification, multi-label, regression, captioning, detection, instance/semantic segmentation). Covers image-annotation association, masks/boxes/polygons, the images/masks/annotations export layout and the image validator.
---

# Image skill

Use this skill when image files are the model inputs and tables or annotation
files describe labels, attributes or objects.

## Outputs

`processor.py`, the train and test manifests, `report.md` and the selected model-input
images and required annotation assets under `train/` and `test/`.

## File references

Use exactly one model-input column, `image_file_name`, in the parsed DataFrame
and the manifests: a scalar path for one image, or an ordered list of paths for several
images (views, frames) of the same observation. Do not split these into
primary/additional/view-specific columns. Document list ordering and keep
annotation associations. Masks and annotation files are annotations, not
model-input paths.

## Inspect, associate and clean

- Identify official splits, views, sequences, related variants, image-mask
  associations and annotation formats. Check integrity incrementally and avoid
  decoding the whole collection into memory.
- Multiple views or files do not automatically create separate observations.
  Distinguish exact-duplicate aliases from separate observations, and do not
  arbitrarily discard views or variants.
- Use filename or class-directory labels only when supported by documentation or
  independent evidence. Simple path-to-label mappings should remain simple.
- Retain distinct sample-linked attributes, IDs and annotations regardless of
  target relevance. Leave raw metadata, documentation and unassigned/invalid
  records in their source files; document their paths and join keys instead of
  copying or indexing them. Keep source measurements separate from derivative
  properties and document column mappings and prefix conflicts.
- Never invent labels, boxes, masks or captions from image content. Never clamp
  boxes or rasterize/simplify annotations to hide invalidity. If required
  annotations are invalid, do not present the remaining partial list as complete.
- Read image content only when needed to interpret annotations; do not decode
  images or compute image properties just to populate extra columns. Metadata
  cleaning never authorizes changing pixels.

## Subsets

Check whether the dataset forms one coherent population or contains alternative
representations, overlapping samples or separate tasks. Consider image size,
color mode, annotation structure and acquisition conditions; a resolution or
color mode alone does not establish task suitability. Do not combine variants
merely because they share the same target.

## Split specifics

Keep related views, frames and evidenced derivatives together. Never split
annotation records independently of their images.

## Export layout

Copy byte-for-byte, with source suffixes:

- model-input images to `<split>/images/`,
- masks to `<split>/masks/`,
- other referenced annotation files to `<split>/annotations/`.

Do not resize, normalize, recompress or modify original/evaluation assets. Keep
annotation corrections in the exported annotation fields and document them in
`report.md`. Copy
annotation files only when referenced by the export or when their structure
cannot be retained losslessly in the table. Copy every referenced file of a
multi-file observation. Use the complete ordered path collection as the
observation key when unique. Do not embed image bytes in the manifests and do not generate
columns from filenames or image properties unless the task requires them. When a
target is renamed or losslessly recoded, export it once and document the mapping.

## Task schemas

Use these defaults only when they preserve source meaning:

| Task | Target/annotation representation |
| --- | --- |
| Single-label classification | Human-readable `label` |
| Regression | Finite numeric values under the selected target name |
| Multi-label classification | Sorted unique label list with consistent source scalar types |
| Captioning | `text`, or `captions` lists if multiple captions exist; retain source IDs/attributes |
| Detection/instance segmentation | Aligned list columns for source object fields such as IDs, labels, boxes, masks, area, polygons, keypoints and attributes |
| Semantic segmentation | Existing mask paths and class-value mappings, or preserved source polygons/RLE/other encodings |

Keep object annotations aligned: the same index in each object-level list refers
to the same object. Preserve source order, repeated labels and the source
coordinate convention; check coordinates and IDs against the source
specification. Do not infer missing annotations, recalculate source values or
simplify structures. Semantic masks keep source values and class mappings;
validate dimensions and all image/object associations and keep every required
mask. Document field names, object order, coordinate rules, serialization and
missingness.

## Data augmentation

Follow the system prompt's `Data augmentation` section. Only when it says
augmentation is enabled, load the `image-augmentation` skill after the original
split is frozen and follow it completely. Otherwise export originals only and do
not load that skill.

## Validation

For scalar `image_file_name` values, call the MCP tool `validate_image`
(Pi: `mcp__ade_tools__validate_image`; OpenCode: `ade-tools_validate_image`) with `run_dir=output_dir` and
`file_column="image_file_name"`. Fix reported problems until `ok` is true.
If the tool is unavailable, report validation as blocked, not passed. Pass
`target_col=split_target_col` for
classification or scalar anomaly labels and set `multi_label` appropriately. For
regression, structured annotations or empty-label protocols, pass
`target_col=None` and implement the task's target checks explicitly. Pass every
list-valued column to `list_columns`.

For list-valued `image_file_name` values, build an in-memory file-level validation view
of every referenced model-input path (deduplicated, associations kept internally)
and apply the component file, directory-coverage and duplicate checks to it;
validate schema, targets, keys, list ordering, annotation associations and group
boundaries on the observation table. Never write the flattened view. Apply path
safety, integrity, hash and cross-split leakage checks to all files.

Add only checks that apply: source assignments, object-list alignment,
coordinates, masks/class mappings and evidenced group/sequence leakage. Do not
build similarity or forensic analyses without a concrete unresolved issue.

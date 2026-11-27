Load the augmentation skill of the selected modality (`tabular-augmentation`,
`image-augmentation` or `audio-augmentation`) in the same way as the modality
skill, after the canonical train/test split is frozen, and follow it completely.

Augmentation is delivered as `output_dir/augment.py`, built only from the
installed `ade_augment` library, with a module-level `augment(split_dir)`.
Running it after `process()` must add `train_augmented.{{OUTPUT_FORMAT}}`,
`augmentation.csv` and the augmented assets under `train/augmented/`; it never
changes `train.{{OUTPUT_FORMAT}}` or `test.{{OUTPUT_FORMAT}}`. The host rejects
the run if `augment.py` uses anything but the library or if `process()` plus
`augment()` do not reproduce these files byte for byte.

If no augmentation skill exists for the selected modality (currently `document`
and `multimodal`), do not invent one and never create `augment.py` or other
augmentation artifacts: export originals only and state in `report.md` and the
completion response that augmentation was enabled but is unavailable for this
modality. The host then rejects the run, which is expected.

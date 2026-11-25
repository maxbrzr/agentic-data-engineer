Load the augmentation skill of the selected modality, in the same way as the
modality skill (`tabular-augmentation`, `image-augmentation` or `audio-augmentation`) after the
original train/test split is frozen, and follow it completely. It names the
additional artifacts (such as `augmentation.csv` and `augmentation_preview.png`)
and the augmentation checks. Additional training observations must actually be
exported in `train.{{OUTPUT_FORMAT}}`.

If no augmentation skill exists for the selected modality (currently `document`
and `multimodal`),
do not invent one and never create `augmentation.csv` or other augmentation
artifacts: export originals only and state in `report.md` and the completion
response that augmentation was enabled but is unavailable for this modality.

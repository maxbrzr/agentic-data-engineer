# Publishing a run to S3 (open feature)

Not implemented yet. The run already writes its metadata so that this step
only has to rewrite URLs and copy files.

## What a run leaves

Every URL that depends on hosting is a placeholder
(`agentic_data_engineer.publication`):

| Placeholder | Stands for | Used in |
| --- | --- | --- |
| `https://ade.invalid/run/<run-relative path>` | the published file | `dcat-ap-metadata.jsonld`, `croissant.json`, `provenance.jsonld` |
| `https://ade.invalid/dataset` (and `…#fragment`) | the dataset URI the catalog assigns | the same three files |

`.invalid` never resolves, so the files validate as they are and nothing can
point at a real host by mistake.

## The step

`uv run ade publish <run-dir> --base-url https://<bucket>.s3.<region>.amazonaws.com/<prefix>/ [--dataset-uri <uri>]`

1. Choose the S3 layout: `<prefix>/<dataset-key>/<run-id>/` + run-relative
   paths (`processor.py`, `dcat-ap-metadata.jsonld`, `croissant.json`, `train.csv`, `train/images/…`).
2. Replace `https://ade.invalid/run/` with the base URL and
   `https://ade.invalid/dataset` with the dataset URI in exactly the three
   metadata files; refuse to finish while any `ade.invalid` is left.
3. Add the final SHA-256 of the rewritten `croissant.json` and
   `provenance.jsonld` to the record's distributions (data files are never
   rewritten, so their hashes in Croissant and provenance stay valid).
4. Upload the run folder without logs, transcript and `scratch/` (or with
   them, if review material should be public).
5. Optionally register the record with piveau (or leave it to a harvester).

Rewriting and uploading should be separate functions, so the rewrite can be
used with other upload tooling.

## Open decisions

- Public-read bucket, or a CDN / own domain in front of it (keeps URLs stable
  if the storage moves). Signed URLs expire and do not suit a catalog.
- Whether the exports (`train.<fmt>`, `test.<fmt>`, assets) are uploaded or
  only the package (consumers can rebuild them with `process()`).
- Whether `publish` registers the record with piveau itself.
- The dataset URI: assigned by piveau at registration, or chosen by ADE
  (e.g. `<raw id>-ai-ready-<run id>`).

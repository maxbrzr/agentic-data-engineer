"""``provenance.jsonld``: the full provenance of a run as PROV-O JSON-LD.

One graph, published next to the dataset (a distribution of its record):

- the dataset (``DATASET_URI``), ``prov:wasDerivedFrom`` the raw dataset and
  ``prov:wasGeneratedBy`` the run's activity;
- the activity: start/end, ``prov:used`` the raw dataset, the associated
  agents and, as JSON literals (``@type: @json``) in the hammerhai vocabulary,
  the options, every host-check round, the processor check, failed downloads,
  raw files without a recorded origin and the scratch files;
- agents: the software, the harness (with its run and message id), the model,
  the metadata generator and the processor checker;
- one ``prov:Entity`` per run file (deliverables, assets below train/ and
  test/, package files, metadata, logs) with its SHA-256 and who made it;
- one ``prov:Entity`` per raw file with its SHA-256, ``dct:isPartOf`` the raw
  dataset and ``prov:wasDerivedFrom`` the URL it was downloaded from.

File URIs use the placeholders of :mod:`publication`; the upload replaces
them. The checksums of ``croissant.json`` and the record are those of the
placeholder versions, because the upload rewrites both.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .publication import (
    CONTEXT,
    DATASET_URI,
    dataset_part,
    file_sha256,
    published_url,
    sha256_checksum,
)

PROVENANCE_NAME = "provenance.jsonld"


def json_literal(value: Any) -> dict:
    """A JSON-LD 1.1 JSON literal."""
    return {"@type": "@json", "@value": value}


def build_provenance(
    *,
    output_dir: Path,
    raw_uri: str,
    started: str,
    ended: str,
    software_version: str,
    agent: Mapping[str, Any],
    files: Mapping[str, str],
    source_data: Mapping[str, Any],
    activity_details: Mapping[str, Any],
    metadata_generator: str,
    processor_checker: str | None,
) -> dict:
    """
    Build the PROV-O graph (see the module docstring).

    ``agent`` holds ``harness``, ``provider``, ``model``, ``run_id`` and
    ``message_id``. ``files`` maps run-relative paths to their producer:
    ``agent``, ``harness``, ``metadata_generator`` or ``host``.
    ``source_data`` is :meth:`DataEngineeringPipeline.record_source_data`.
    ``activity_details`` are JSON-serialisable details stored on the activity
    (``options``, ``host_validation``, ``processor_check``, ``scratch`` …).
    """
    output_dir = Path(output_dir)
    model_name = f"{agent.get('provider')}/{agent.get('model')}"
    activity = dataset_part("activity")
    graph: list[dict] = [
        {
            "@id": DATASET_URI,
            "@type": ["dcat:Dataset", "prov:Entity"],
            "prov:wasDerivedFrom": {"@id": raw_uri},
            "prov:wasGeneratedBy": {"@id": activity},
        },
        {
            "@id": activity,
            "@type": "prov:Activity",
            "dct:title": "AI-ready preparation",
            "prov:startedAtTime": {"@value": started, "@type": "xsd:dateTime"},
            "prov:endedAtTime": {"@value": ended, "@type": "xsd:dateTime"},
            "prov:used": [{"@id": raw_uri}],
            "prov:wasAssociatedWith": [
                {"@id": dataset_part(name)}
                for name in ("software", "harness", "model", "metadata-generator", "processor-checker")
                if name != "processor-checker" or processor_checker
            ],
            **{
                f"hammerhai:{_camel(key)}": json_literal(value)
                for key, value in activity_details.items()
            },
        },
        {
            "@id": dataset_part("software"),
            "@type": "prov:SoftwareAgent",
            "foaf:name": "agentic-data-engineer",
            "dcat:version": software_version,
        },
        {
            "@id": dataset_part("harness"),
            "@type": "prov:SoftwareAgent",
            "foaf:name": str(agent.get("harness")),
            "hammerhai:runId": agent.get("run_id"),
            "hammerhai:messageId": agent.get("message_id"),
        },
        {
            "@id": dataset_part("model"),
            "@type": "prov:SoftwareAgent",
            "foaf:name": model_name,
            "hammerhai:provider": agent.get("provider"),
            "hammerhai:model": agent.get("model"),
            "prov:actedOnBehalfOf": {"@id": dataset_part("harness")},
        },
        {
            "@id": dataset_part("metadata-generator"),
            "@type": "prov:SoftwareAgent",
            "foaf:name": metadata_generator,
        },
    ]
    if processor_checker:
        graph.append({
            "@id": dataset_part("processor-checker"),
            "@type": "prov:SoftwareAgent",
            "foaf:name": processor_checker,
        })

    attributed = {
        "agent": dataset_part("model"),
        "harness": dataset_part("harness"),
        "metadata_generator": dataset_part("metadata-generator"),
        "host": dataset_part("software"),
    }
    for relative, producer in sorted(files.items()):
        path = output_dir / relative
        if not path.is_file():
            continue
        graph.append({
            "@id": published_url(relative),
            "@type": "prov:Entity",
            "dct:title": relative,
            "spdx:checksum": sha256_checksum(file_sha256(path)),
            "prov:wasGeneratedBy": {"@id": activity},
            "prov:wasAttributedTo": {"@id": attributed[producer]},
            "hammerhai:producer": producer,
        })

    origins = source_data.get("origins", {})
    for relative, digest in sorted(source_data.get("files", {}).items()):
        node = {
            "@id": dataset_part("source/" + quote(relative, safe="/")),
            "@type": "prov:Entity",
            "dct:title": relative,
            "dct:isPartOf": {"@id": raw_uri},
            "spdx:checksum": sha256_checksum(digest),
        }
        if relative in origins:
            node["prov:wasDerivedFrom"] = {"@id": origins[relative]}
        graph.append(node)
    return {"@context": CONTEXT, "@graph": graph}


def write_provenance(path: Path, document: Mapping[str, Any]) -> None:
    """Write the graph atomically."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def nodes_by_id(document: Mapping[str, Any]) -> dict[str, dict]:
    """Index a provenance graph by ``@id`` (for readers and tests)."""
    return {node["@id"]: node for node in document.get("@graph", []) if isinstance(node, dict) and "@id" in node}


def activity_detail(document: Mapping[str, Any], key: str) -> Any:
    """A JSON detail of the activity (``options``, ``host_validation`` …)."""
    node = nodes_by_id(document)[dataset_part("activity")]
    value = node.get(f"hammerhai:{_camel(key)}")
    return value.get("@value") if isinstance(value, dict) else None


def _camel(name: str) -> str:
    """``host_validation`` -> ``hostValidation``."""
    head, *rest = name.split("_")
    return head + "".join(part.capitalize() for part in rest)


def run_files(
    output_dir: Path,
    deliverables: Sequence[str],
    *,
    logs: Sequence[str],
    metadata: Sequence[str],
    host: Sequence[str] = (),
) -> dict[str, str]:
    """
    Run-relative paths of the files provenance covers, mapped to their producer.

    ``host`` names files or folders the host wrote (the record, the vendored
    library); folders are listed file by file.
    """
    output_dir = Path(output_dir)
    files: dict[str, str] = {}
    for name in deliverables:
        if (output_dir / name).is_file():
            files[name] = "agent"
    for split in ("train", "test"):
        for path in sorted((output_dir / split).rglob("*")) if (output_dir / split).is_dir() else []:
            if path.is_file():
                files[path.relative_to(output_dir).as_posix()] = "agent"
    for name in host:
        target = output_dir / name
        paths = sorted(target.rglob("*")) if target.is_dir() else [target]
        for path in paths:
            if path.is_file():
                files[path.relative_to(output_dir).as_posix()] = "host"
    for name in logs:
        if (output_dir / name).is_file():
            files[name] = "harness"
    for name in metadata:
        if (output_dir / name).is_file():
            files[name] = "metadata_generator"
    return files

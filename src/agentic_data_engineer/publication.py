"""Catalog metadata for the AI-ready dataset: placeholder URLs and the DCAT-AP record.

Where the files will be hosted (an S3 bucket) and which URI the catalog gives
the dataset are only known at upload. Every such URL is therefore written as
an absolute URL below a reserved placeholder:

- ``RUN_BASE`` + run-relative path for every published file
  (``https://ade.invalid/run/package/processor.py``);
- ``DATASET_URI`` (plus ``#fragment`` for its parts) for the dataset itself.

``.invalid`` never resolves (RFC 2606), so the files validate as they are and
cannot point at a real host by accident. The upload step (not implemented yet,
see docs/publish-to-s3.md) replaces both prefixes in ``croissant.json``,
``provenance.jsonld`` and the record, and refuses to finish while any
``ade.invalid`` is left.

The record (``package/dcat-ap-metadata.jsonld``) describes the new dataset only:

- own title, description, version and dates; the raw record's keywords, themes,
  license, access rights and creators (with their nodes);
- ``dct:source`` and ``prov:wasDerivedFrom`` the raw dataset, referenced by its
  URI (its files are the raw record's distributions, not this one's);
- ``prov:wasGeneratedBy`` a small activity: times, software, harness, model and
  the outcome of the host checks; the full account is ``provenance.jsonld``;
- the processor (and augmenter) as ``rdfs:Resource`` with the dcat-ap-hub
  profiles, ``croissant.json`` and ``provenance.jsonld`` as distributions and
  ``report.md`` as documentation (``foaf:page``).
"""

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import quote

from dcat_ap_hub.metadata.constants import PROCESSOR_PROFILE_URI

PLACEHOLDER_HOST = "ade.invalid"
RUN_BASE = f"https://{PLACEHOLDER_HOST}/run/"
DATASET_URI = f"https://{PLACEHOLDER_HOST}/dataset"

VOCAB = "https://data.hammerhai.eu/vocab/"
CROISSANT_PROFILE = "http://mlcommons.org/croissant/1.1"
PROV_NAMESPACE = "http://www.w3.org/ns/prov#"
TITLE_SUFFIX = " (AI-ready)"

CONTEXT = {
    "dcat": "http://www.w3.org/ns/dcat#",
    "dct": "http://purl.org/dc/terms/",
    "prov": PROV_NAMESPACE,
    "foaf": "http://xmlns.com/foaf/0.1/",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "spdx": "http://spdx.org/rdf/terms#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "org": "http://www.w3.org/ns/org#",
    "hammerhai": VOCAB,
}

# Raw dataset properties that stay true for the derived dataset (full IRIs).
_KEPT_PROPERTIES = {
    "http://www.w3.org/ns/dcat#keyword": "dcat:keyword",
    "http://www.w3.org/ns/dcat#theme": "dcat:theme",
    "http://purl.org/dc/terms/license": "dct:license",
    "http://purl.org/dc/terms/accessRights": "dct:accessRights",
    "http://purl.org/dc/terms/creator": "dct:creator",
    "http://purl.org/dc/terms/language": "dct:language",
    "http://purl.org/dc/terms/spatial": "dct:spatial",
    "http://purl.org/dc/terms/temporal": "dct:temporal",
}
_DATASET_IRI = "http://www.w3.org/ns/dcat#Dataset"
_DISTRIBUTION_IRI = "http://www.w3.org/ns/dcat#Distribution"
_TITLE_IRI = "http://purl.org/dc/terms/title"
_DESCRIPTION_IRI = "http://purl.org/dc/terms/description"


def published_url(relative_path: str) -> str:
    """Placeholder URL of a published file, given its run-relative POSIX path."""
    return RUN_BASE + quote(relative_path.lstrip("/"), safe="/")


def dataset_part(fragment: str) -> str:
    """Placeholder URI of a part of the dataset description (``#activity`` …)."""
    return f"{DATASET_URI}#{fragment}"


def ai_ready_title(raw_title: str) -> str:
    """Title of the AI-ready dataset."""
    return f"{raw_title}{TITLE_SUFFIX}"


def ai_ready_description(raw_title: str, raw_description: str | None) -> str:
    """Description of the AI-ready dataset, followed by the source's own description."""
    text = (
        f'Machine-learning-ready version of "{raw_title}": a reproducible train/test '
        "split produced by processor.py from the raw files of the source dataset "
        "(dct:source). report.md documents the task, the split and every "
        "preparation decision; croissant.json describes the files and "
        "provenance.jsonld how they were made."
    )
    if raw_description:
        text += f"\n\nSource dataset: {raw_description}"
    return text


def sha256_checksum(digest: str) -> dict:
    """An ``spdx:Checksum`` node for a SHA-256 digest."""
    return {
        "@type": "spdx:Checksum",
        "spdx:algorithm": {"@id": "spdx:checksumAlgorithm_sha256"},
        "spdx:checksumValue": {"@value": digest, "@type": "xsd:hexBinary"},
    }


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RawRecord:
    """The raw DCAT-AP record, with its keys expanded so any prefix spelling works."""

    def __init__(self, document: Mapping[str, Any], fallback_uri: str, fallback_title: str) -> None:
        """Index the record's nodes; ``fallback_*`` apply when it has no dataset node."""
        context = document.get("@context")
        self.context = {k: v for k, v in context.items() if isinstance(v, str)} if isinstance(context, dict) else {}
        graph = document.get("@graph")
        if not isinstance(graph, list):
            graph = [{k: v for k, v in document.items() if k != "@context"}] if document else []
        self.nodes = [node for node in graph if isinstance(node, dict)]
        self.by_id = {str(node["@id"]): node for node in self.nodes if "@id" in node}
        self.dataset = next((n for n in self.nodes if _DATASET_IRI in self._types(n)), None)
        self.uri = str((self.dataset or {}).get("@id") or fallback_uri)
        if self.uri.startswith("#") or not self.uri:
            self.uri = fallback_uri
        self.title = _literal(self.value(_TITLE_IRI)) or fallback_title
        self.description = _literal(self.value(_DESCRIPTION_IRI))

    def expand(self, term: str) -> str:
        """Full IRI of a compact term (``dct:title``), using the record's and canonical prefixes."""
        prefix, _, local = term.partition(":")
        if local.startswith("//") or not local:
            return term
        prefixes = {**CONTEXT, "dcterms": CONTEXT["dct"], **self.context}
        return prefixes[prefix] + local if prefix in prefixes else term

    def _types(self, node: Mapping[str, Any]) -> set[str]:
        """Expanded ``@type`` values of a node."""
        return {self.expand(str(t)) for t in _as_list(node.get("@type"))}

    def value(self, iri: str) -> Any:
        """A property of the raw dataset node, by full IRI (``None`` when absent)."""
        for key, value in (self.dataset or {}).items():
            if self.expand(key) == iri:
                return value
        return None

    def kept_properties(self) -> dict[str, Any]:
        """Raw dataset properties that also describe the derived dataset."""
        kept = {}
        for key, value in (self.dataset or {}).items():
            target = _KEPT_PROPERTIES.get(self.expand(key))
            if target:
                kept[target] = value
        return kept

    def referenced_nodes(self, values: Iterable[Any]) -> list[dict]:
        """Nodes reachable from ``values`` (creators, their organisations …), raw dataset and files excluded."""
        found: dict[str, dict] = {}
        pending = list(values)
        while pending:
            value = pending.pop()
            if isinstance(value, list):
                pending.extend(value)
            elif isinstance(value, dict):
                identifier = value.get("@id")
                node = self.by_id.get(str(identifier)) if identifier else None
                if node is not None and str(identifier) not in found:
                    if node is self.dataset or _DISTRIBUTION_IRI in self._types(node):
                        continue
                    found[str(identifier)] = node
                    pending.extend(v for k, v in node.items() if k not in ("@id", "@type"))
                elif identifier is None:
                    pending.extend(value.values())
        return list(found.values())


def build_dataset_record(
    raw_document: Mapping[str, Any],
    *,
    raw_uri: str,
    raw_title: str,
    files: Mapping[str, Path],
    activity: Mapping[str, Any],
    issued: str,
    version: str = "1.0.0",
) -> dict:
    """
    The DCAT-AP record of the AI-ready dataset (see the module docstring).

    ``files`` maps run-relative paths of the published package files to local
    paths: ``package/processor.py`` (required), ``package/augment.py`` and
    ``package/ade_augment/`` (with augmentation), ``croissant.json``,
    ``provenance.jsonld`` and ``report.md``. The processor and augmenter get
    checksums; the metadata files are rewritten at upload, so theirs are not
    fixed yet. ``activity`` holds ``started``/``ended`` (ISO times),
    ``software_version``, ``harness``, ``model`` and ``description``.
    """
    raw = RawRecord(raw_document, raw_uri, raw_title)
    kept = raw.kept_properties()
    dataset: dict[str, Any] = {
        "@id": DATASET_URI,
        "@type": "dcat:Dataset",
        "dct:title": {"@value": ai_ready_title(raw.title), "@language": "en"},
        "dct:description": {"@value": ai_ready_description(raw.title, raw.description), "@language": "en"},
        **kept,
        "dct:issued": {"@value": issued, "@type": "xsd:date"},
        "dcat:version": version,
        "dct:source": {"@id": raw.uri},
        "prov:wasDerivedFrom": {"@id": raw.uri},
        "prov:wasGeneratedBy": {"@id": dataset_part("activity")},
    }
    keywords = _as_list(dataset.get("dcat:keyword"))
    dataset["dcat:keyword"] = [*keywords, {"@value": "machine learning", "@language": "en"}]

    graph: list[dict] = [dataset]
    relations, distributions = [], []

    processor = files["package/processor.py"]
    graph.append({
        "@id": dataset_part("processor"),
        "@type": "rdfs:Resource",
        "dct:title": "processor.py",
        "dct:description": "process(data_dir, output_dir) turns the raw files of the source dataset into the train/test split.",
        "dct:format": "text/x-python",
        "dct:conformsTo": {"@id": PROCESSOR_PROFILE_URI},
        "dcat:downloadURL": {"@id": published_url("package/processor.py")},
        "spdx:checksum": sha256_checksum(file_sha256(processor)),
    })
    relations.append({"@id": dataset_part("processor")})

    if "package/augment.py" in files:
        graph.append({
            "@id": dataset_part("augmenter"),
            "@type": "rdfs:Resource",
            "dct:title": "augment.py",
            "dct:description": "augment(split_dir) adds train_augmented and augmentation.csv after process().",
            "dct:format": "text/x-python",
            "dct:conformsTo": {"@id": VOCAB + "Augmenter"},
            "dcat:downloadURL": {"@id": published_url("package/augment.py")},
            "spdx:checksum": sha256_checksum(file_sha256(files["package/augment.py"])),
            "dct:requires": {"@id": dataset_part("augmentation-library")},
        })
        graph.append({
            "@id": dataset_part("augmentation-library"),
            "@type": "rdfs:Resource",
            "dct:title": "ade_augment",
            "dct:conformsTo": {"@id": VOCAB + "AugmentationLibrary"},
            "dcat:downloadURL": {"@id": published_url("package/ade_augment/")},
            "dcat:version": str(activity.get("augmentation_library_version", "")),
        })
        relations.append({"@id": dataset_part("augmenter")})

    for path, fragment, title, conforms, media in (
        ("croissant.json", "croissant", "Croissant metadata", CROISSANT_PROFILE, "application/ld+json"),
        ("provenance.jsonld", "provenance", "Provenance (PROV-O)", PROV_NAMESPACE, "application/ld+json"),
    ):
        if path not in files:
            continue
        graph.append({
            "@id": dataset_part(fragment),
            "@type": "dcat:Distribution",
            "dct:title": title,
            "dcat:accessURL": {"@id": published_url(path)},
            "dcat:downloadURL": {"@id": published_url(path)},
            "dcat:mediaType": {"@id": f"https://www.iana.org/assignments/media-types/{media}"},
            "dct:format": {"@id": "http://publications.europa.eu/resource/authority/file-type/JSON_LD"},
            "dct:conformsTo": {"@id": conforms},
            **({"dct:license": kept["dct:license"]} if "dct:license" in kept else {}),
        })
        distributions.append({"@id": dataset_part(fragment)})

    if "report.md" in files:
        graph.append({
            "@id": published_url("report.md"),
            "@type": "foaf:Document",
            "dct:title": "Data preparation report",
            "dct:format": "text/markdown",
        })
        dataset["foaf:page"] = {"@id": published_url("report.md")}

    dataset["dct:relation"] = relations
    dataset["dcat:distribution"] = distributions
    graph.extend(_activity_nodes(raw.uri, activity))
    graph.extend(raw.referenced_nodes(kept.values()))
    context = {**raw.context, **CONTEXT}
    return {"@context": context, "@graph": graph}


def _activity_nodes(raw_uri: str, activity: Mapping[str, Any]) -> list[dict]:
    """The activity that produced the dataset and the agents associated with it."""
    nodes = [{
        "@id": dataset_part("activity"),
        "@type": "prov:Activity",
        "dct:title": "AI-ready preparation",
        "dct:description": activity.get("description", ""),
        "prov:startedAtTime": {"@value": activity["started"], "@type": "xsd:dateTime"},
        "prov:endedAtTime": {"@value": activity["ended"], "@type": "xsd:dateTime"},
        "prov:used": [{"@id": raw_uri}],
        "prov:wasAssociatedWith": [
            {"@id": dataset_part("software")},
            {"@id": dataset_part("harness")},
            {"@id": dataset_part("model")},
        ],
    }]
    nodes.append({
        "@id": dataset_part("software"),
        "@type": "prov:SoftwareAgent",
        "foaf:name": "agentic-data-engineer",
        "dcat:version": activity.get("software_version", ""),
    })
    nodes.append({
        "@id": dataset_part("harness"),
        "@type": "prov:SoftwareAgent",
        "foaf:name": activity.get("harness", ""),
        "dct:description": "Agent harness that ran the model in a Docker sandbox.",
    })
    nodes.append({
        "@id": dataset_part("model"),
        "@type": "prov:SoftwareAgent",
        "foaf:name": activity.get("model", ""),
        "dct:description": "Language model that wrote processor.py and report.md.",
    })
    return nodes


def _as_list(value: Any) -> list:
    """A JSON-LD value as a list."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _literal(value: Any) -> str | None:
    """A plain string from a JSON-LD literal, preferring English."""
    candidates = _as_list(value)
    english = [c for c in candidates if isinstance(c, dict) and c.get("@language") == "en"]
    for candidate in english + candidates:
        if isinstance(candidate, str):
            return candidate
        if isinstance(candidate, dict) and candidate.get("@value") is not None:
            return str(candidate["@value"])
    return None

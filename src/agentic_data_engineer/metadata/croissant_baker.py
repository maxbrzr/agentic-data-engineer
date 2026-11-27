"""Generate ``croissant.json`` for the train/test exports with Croissant Baker.

Dataset-level fields (license, creators, ...) come from the raw DCAT-AP
record; name, description and URL are those of the AI-ready dataset (see
:mod:`agentic_data_engineer.publication`). Record sets come from the
manifests; every asset folder below ``train/`` and ``test/`` is described as a
``cr:FileSet``.

The file is validated with mlcroissant while its ``contentUrl`` values are
still relative (validation reads the local files); only then are they turned
into the placeholder URLs that the upload replaces.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from croissant_baker.metadata_generator import MetadataGenerator
from dcat_ap_hub.metadata.constants import METADATA_FILENAME

from ..contracts import (
    split_file_names,
    MetadataGenerationResult,
    RetrievedDataset,
)
from ..publication import DATASET_URI, ai_ready_description, ai_ready_title, published_url
from .croissant_validation import test_croissant_all

BakerFactory = Callable[..., Any]
CroissantValidator = Callable[[str | Path], None]

_LICENSE_ALIASES = {
    "cc-by-4.0": "CC-BY-4.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
    "cc-by-nc-4.0": "CC-BY-NC-4.0",
    "cc-by-nd-4.0": "CC-BY-ND-4.0",
    "cc0-1.0": "CC0-1.0",
}
_REQUIRED_SOURCE_FIELDS = (
    "name",
    "description",
    "license",
    "citation",
    "creators",
)


def _values(value: Any) -> list[Any]:
    """Normalize a JSON-LD value to a list."""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _literal(value: Any) -> str | None:
    """Pick a plain text value from a JSON-LD literal, preferring English."""
    candidates = _values(value)
    localized = [
        candidate
        for candidate in candidates
        if isinstance(candidate, dict) and candidate.get("@language") == "en"
    ]
    for candidate in localized + candidates:
        if isinstance(candidate, str):
            return candidate
        if isinstance(candidate, dict):
            literal = candidate.get("@value") or candidate.get("@id")
            if literal is not None:
                return str(literal)
    return None


def _node_has_type(node: dict[str, Any], expected: str) -> bool:
    """Whether a JSON-LD node has the given ``@type``."""
    node_types = {
        str(node_type)
        for node_type in _values(node.get("@type"))
    }
    return expected in node_types or any(
        node_type.endswith(f"/{expected.split(':')[-1]}")
        or node_type.endswith(f"#{expected.split(':')[-1]}")
        for node_type in node_types
    )


def _creator_name(
    creator: Any,
    nodes_by_id: dict[str, dict[str, Any]],
) -> str | None:
    """Name of a creator given inline or by reference to another node."""
    if isinstance(creator, str):
        return creator
    if not isinstance(creator, dict):
        return None

    identifier = creator.get("@id")
    resolved = nodes_by_id.get(str(identifier)) if identifier else None
    node = resolved or creator
    for field in ("foaf:name", "schema:name", "name", "dct:title"):
        if name := _literal(node.get(field)):
            return name

    if not identifier:
        return None
    parsed = urlparse(str(identifier))
    if parsed.netloc.lower() != "zenodo.org" or "/author/" not in parsed.path:
        return None

    encoded_name = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    name = unquote(encoded_name).replace("_", " ").strip()
    name = re.sub(r"\s*,\s*", ", ", name)
    name = re.sub(r"\s+", " ", name)
    return name or None


def _load_dcat_metadata(dataset: RetrievedDataset) -> dict[str, Any]:
    """Read the DCAT-AP record next to the raw data and map it to Croissant fields."""
    metadata_paths = sorted(dataset.data_dir.rglob(METADATA_FILENAME))
    if not metadata_paths:
        raise ValueError(
            f"No {METADATA_FILENAME} found under {dataset.data_dir}; "
            "Croissant metadata must not be generated from invented defaults."
        )
    if len(metadata_paths) > 1:
        paths = ", ".join(str(path) for path in metadata_paths)
        raise ValueError(f"Multiple DCAT metadata files found: {paths}")

    with metadata_paths[0].open(encoding="utf-8") as stream:
        document = json.load(stream)
    graph = document.get("@graph")
    if not isinstance(graph, list):
        raise ValueError(f"DCAT metadata has no @graph: {metadata_paths[0]}")

    nodes = [node for node in graph if isinstance(node, dict)]
    dataset_nodes = [
        node for node in nodes if _node_has_type(node, "dcat:Dataset")
    ]
    if len(dataset_nodes) != 1:
        raise ValueError(
            "Expected exactly one dcat:Dataset node, "
            f"found {len(dataset_nodes)} in {metadata_paths[0]}."
        )

    dataset_node = dataset_nodes[0]
    nodes_by_id = {
        str(node["@id"]): node
        for node in nodes
        if node.get("@id") is not None
    }

    creator_names = []
    for creator in _values(dataset_node.get("dct:creator")):
        name = _creator_name(creator, nodes_by_id)
        if name:
            creator_names.append(name)

    licenses = {
        license_value
        for node in [dataset_node, *nodes]
        if (license_value := _literal(node.get("dct:license")))
    }
    if len(licenses) > 1:
        raise ValueError(f"Conflicting DCAT licenses found: {sorted(licenses)}")

    keywords = [
        keyword
        for value in _values(dataset_node.get("dcat:keyword"))
        if (keyword := _literal(value))
    ]
    identifier = _literal(dataset_node.get("dct:identifier"))
    citation = (
        f"https://doi.org/{identifier}"
        if identifier and identifier.startswith("10.")
        else identifier
    )

    return {
        "name": _literal(dataset_node.get("dct:title")) or dataset.metadata_title,
        "description": _literal(dataset_node.get("dct:description")),
        "url": dataset.spec.url,
        "license": (
            _LICENSE_ALIASES.get(next(iter(licenses)).lower(), next(iter(licenses)))
            if licenses
            else None
        ),
        "citation": citation,
        "date_published": _literal(dataset_node.get("dct:issued")),
        "date_modified": _literal(dataset_node.get("dct:modified")),
        "creators": [{"name": name} for name in creator_names],
        "keywords": keywords or None,
    }


def _require_source_metadata(metadata: dict[str, Any]) -> None:
    """Raise when the record lacks a field Croissant generation needs (e.g. license)."""
    missing = [
        field for field in _REQUIRED_SOURCE_FIELDS if not metadata.get(field)
    ]
    if missing:
        raise ValueError(
            "DCAT metadata is missing values required for Croissant generation: "
            f"{missing}."
        )


# croissant-baker writes the IANA type, but mlcroissant only reads Parquet
# declared with its own constant, so bind the files with the type it accepts.
_BAKER_PARQUET_TYPE = "application/vnd.apache.parquet"
_MLCROISSANT_PARQUET_TYPE = "application/x-parquet"


def _normalize_parquet_encoding(path: Path) -> None:
    """Use the Parquet MIME type mlcroissant expects in the generated file."""
    document = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    for item in document.get("distribution", []):
        if item.get("encodingFormat") == _BAKER_PARQUET_TYPE:
            item["encodingFormat"] = _MLCROISSANT_PARQUET_TYPE
            changed = True
    if changed:
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


_MEDIA_TYPES = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".bmp": "image/bmp",
    ".tif": "image/tiff", ".tiff": "image/tiff", ".gif": "image/gif", ".webp": "image/webp",
    ".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg",
    ".csv": "text/csv", ".parquet": _MLCROISSANT_PARQUET_TYPE, ".npy": "application/x-npy",
    ".json": "application/json", ".txt": "text/plain", ".pdf": "application/pdf",
}


def add_asset_file_sets(document: dict, output_dir: Path) -> None:
    """Describe each asset folder (``train/images`` …) as one ``cr:FileSet`` per file type."""
    groups: dict[tuple[str, str], list[Path]] = {}
    for split in ("train", "test"):
        root = output_dir / split
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file():
                folder = path.relative_to(output_dir).parts[:2]
                groups.setdefault(("/".join(folder), path.suffix.lower()), []).append(path)
    distribution = document.setdefault("distribution", [])
    for (folder, suffix), paths in sorted(groups.items()):
        nested = any(len(p.relative_to(output_dir).parts) > 3 for p in paths)
        pattern = f"{folder}/**/*{suffix}" if nested else f"{folder}/*{suffix}"
        distribution.append({
            "@type": "cr:FileSet",
            "@id": f"{folder.replace('/', '-')}{suffix.replace('.', '-')}",
            "name": folder,
            "description": f"{len(paths)} {suffix or 'extension-less'} file(s) referenced by the manifests.",
            "encodingFormat": _MEDIA_TYPES.get(suffix, "application/octet-stream"),
            "includes": pattern,
        })


def publish_urls(document: dict) -> None:
    """Turn relative ``contentUrl`` values into placeholder URLs and set the dataset URL."""
    document["url"] = DATASET_URI
    for item in document.get("distribution", []):
        url = item.get("contentUrl")
        if isinstance(url, str) and url and "://" not in url:
            item["contentUrl"] = published_url(url)


class CroissantBakerMetadataGenerator:
    """Generate deterministic Croissant metadata after agent processing."""

    def __init__(
        self,
        *,
        artifact_version: str = "1.0.0",
        generator_factory: BakerFactory = MetadataGenerator,
        validator: CroissantValidator = test_croissant_all,
        output_format: str = "csv",
    ) -> None:
        """Configure the generator; the baker and validator are injectable for tests."""
        self.artifact_version = artifact_version
        self.split_files = split_file_names(output_format)
        self._generator_factory = generator_factory
        self._validator = validator

    @property
    def name(self) -> str:
        """Generator name recorded in provenance."""
        return "croissant-baker"

    def preflight(self, dataset: RetrievedDataset) -> None:
        """Fail before the agent run if source metadata cannot support Croissant."""
        _require_source_metadata(_load_dcat_metadata(dataset))

    def generate(
        self,
        dataset: RetrievedDataset,
        output_dir: Path,
    ) -> MetadataGenerationResult:
        """Generate and validate ``croissant.json`` for the run's manifests."""
        output_dir = Path(output_dir).expanduser().resolve()
        required_files = [output_dir / name for name in self.split_files]
        missing = [path.name for path in required_files if not path.is_file()]
        if missing:
            raise ValueError(
                "Cannot generate Croissant metadata; missing agent outputs: "
                f"{missing}."
            )

        metadata = _load_dcat_metadata(dataset)
        _require_source_metadata(metadata)

        generator = self._generator_factory(
            dataset_path=str(output_dir),
            includes=list(self.split_files),
            name=ai_ready_title(metadata["name"]),
            description=ai_ready_description(metadata["name"], metadata["description"]),
            url=metadata["url"],
            license=metadata["license"],
            citation=metadata["citation"],
            version=self.artifact_version,
            date_published=metadata["date_published"],
            date_modified=metadata["date_modified"],
            creators=metadata["creators"],
            keywords=metadata["keywords"],
        )

        final_path = output_dir / "croissant.json"
        temporary_path = output_dir / ".croissant.json.tmp"
        try:
            generator.save_metadata(str(temporary_path), validate=True)
            _normalize_parquet_encoding(temporary_path)
            document = json.loads(temporary_path.read_text(encoding="utf-8"))
            add_asset_file_sets(document, output_dir)
            temporary_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            self._validator(temporary_path)  # local, relative URLs
            publish_urls(document)
            temporary_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            temporary_path.replace(final_path)
        finally:
            temporary_path.unlink(missing_ok=True)

        return MetadataGenerationResult(
            generator=self.name,
            path=final_path,
        )

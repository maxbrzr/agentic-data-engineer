"""Retrieve datasets through dcat-ap-hub: local folder, packaged record, or catalog URL."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dcat_ap_hub import Dataset
from dcat_ap_hub.metadata.constants import METADATA_FILENAME, SOURCES_MANIFEST

from ..contracts import DatasetSpec, RetrievedDataset
from .catalog import validate_dataset_key

DatasetFactory = Callable[[str], Any]
LocalDatasetFactory = Callable[[Path], Any]
FileDatasetFactory = Callable[[Path], Any]


class DcatApHubRetriever:
    """
    Retrieve a DCAT-AP dataset through dcat-ap-hub.

    A spec is resolved in this order:

    1. ``local_dir_name``: an existing folder below the data root that already
       holds the hub's metadata sidecar (configured local examples);
    2. ``metadata_resource``: a DCAT-AP record shipped with this package
       (``retrieval/metadata/*.jsonld``); an earlier download below
       ``data/<key>/`` is reused unless ``force`` is set;
    3. otherwise the record at ``spec.url`` (catalog server or ``--url``).
    """

    def __init__(
        self,
        *,
        dataset_factory: DatasetFactory = Dataset.from_url,
        local_dataset_factory: LocalDatasetFactory = Dataset.from_directory,
        file_dataset_factory: FileDatasetFactory = Dataset.from_file,
        verbose: bool = True,
    ) -> None:
        """Create the retriever; the dataset factories are injectable for tests."""
        self._dataset_factory = dataset_factory
        self._local_dataset_factory = local_dataset_factory
        self._file_dataset_factory = file_dataset_factory
        self._verbose = verbose

    def retrieve(
        self,
        spec: DatasetSpec,
        destination_root: Path,
        *,
        force: bool = False,
    ) -> RetrievedDataset:
        """Download (or reuse) the dataset and describe the files it contains."""
        destination_root = Path(destination_root).expanduser().resolve()
        validate_dataset_key(spec.key)
        metadata_resource = self._metadata_resource(spec)
        if spec.local_dir_name:
            data_dir = (destination_root / spec.local_dir_name).resolve()
            if data_dir.parent != destination_root or not data_dir.is_dir():
                raise ValueError(
                    f"Configured local dataset directory does not exist: {data_dir}"
                )
            dataset = self._local_dataset_factory(data_dir)
            collection = dataset.download(
                data_dir=data_dir,
                force=False,
                verbose=self._verbose,
            )
        else:
            data_dir = destination_root / spec.key
            data_dir.mkdir(parents=True, exist_ok=True)
            existing = (
                None
                if force or metadata_resource is None
                else self._existing_dataset_dir(data_dir)
            )
            if existing is not None:
                dataset = self._local_dataset_factory(existing)
            elif metadata_resource is not None:
                dataset = self._file_dataset_factory(metadata_resource)
            else:
                dataset = self._dataset_factory(spec.url)
            collection = dataset.download(
                data_dir=data_dir,
                force=force,
                verbose=self._verbose,
            )

        collection_root = Path(getattr(collection, "root", data_dir)).resolve()
        if collection_root != data_dir and data_dir not in collection_root.parents:
            raise ValueError(
                f"dcat-ap-hub returned a data path outside the dataset directory: "
                f"{collection_root}"
            )
        if metadata_resource is not None and not (collection_root / METADATA_FILENAME).is_file():
            # Keep the record next to the data, as for catalog downloads.
            shutil.copyfile(metadata_resource, collection_root / METADATA_FILENAME)
        if metadata_resource is not None:
            self._scrub_local_record(collection_root, spec)
        files = tuple(
            sorted(
                (
                    Path(asset.path).resolve()
                    for asset in collection
                    if getattr(asset, "path", None) is not None
                ),
                key=str,
            )
        )
        # The hub's sidecars are not data and must not mask failed downloads.
        downloaded_assets = tuple(
            path for path in files if path.name not in {METADATA_FILENAME, SOURCES_MANIFEST}
        )
        if downloaded_assets and all(
            path.suffix.lower() in {".htm", ".html"}
            for path in downloaded_assets
        ):
            names = ", ".join(path.name for path in downloaded_assets)
            raise ValueError(
                "dcat-ap-hub downloaded only HTML files instead of dataset "
                f"assets ({names}). The remote distribution may require "
                "authentication or may not expose a direct download URL."
            )
        metadata_title = str(getattr(dataset, "title", "") or spec.title)

        return RetrievedDataset(
            spec=spec,
            data_dir=collection_root,
            metadata_title=metadata_title,
            files=files,
        )

    @staticmethod
    def _existing_dataset_dir(data_dir: Path) -> Path | None:
        """Find one unambiguous earlier download without contacting its URL."""
        if (data_dir / METADATA_FILENAME).is_file():
            return data_dir

        metadata_roots = sorted(
            path.parent
            for path in data_dir.glob(f"*/{METADATA_FILENAME}")
            if path.is_file()
        )
        if len(metadata_roots) == 1:
            return metadata_roots[0]
        if len(metadata_roots) > 1:
            roots = ", ".join(path.name for path in metadata_roots)
            raise ValueError(
                f"Multiple local dataset directories found below {data_dir}: "
                f"{roots}. Keep one collection or use --force-download."
            )
        return None

    @staticmethod
    def _scrub_local_record(collection_root: Path, spec: DatasetSpec) -> None:
        """
        Replace a local record path in the hub's sources manifest.

        For a packaged record, dcat-ap-hub stores the absolute host path of the
        ``.jsonld`` file as ``record``; the agent reads this sidecar, so the
        host path would end up in its logs. It becomes the dataset's URL plus
        the record's package-relative name.
        """
        path = collection_root / SOURCES_MANIFEST
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        record = manifest.get("record")
        if not isinstance(record, str) or record.startswith(("http://", "https://")):
            return
        manifest["record"] = spec.url
        manifest["record_file"] = f"agentic_data_engineer/retrieval/{spec.metadata_resource}"
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def _metadata_resource(spec: DatasetSpec) -> Path | None:
        """Absolute path of the spec's packaged DCAT-AP record, or None."""
        if spec.metadata_resource is None:
            return None
        package_root = Path(__file__).resolve().parent
        resource = (package_root / spec.metadata_resource).resolve()
        if resource != package_root and package_root not in resource.parents:
            raise ValueError(
                f"Metadata resource escapes the retrieval package: {resource}."
            )
        if not resource.is_file():
            raise FileNotFoundError(
                f"Dataset metadata resource does not exist: {resource}."
            )
        return resource

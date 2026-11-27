import shutil
"""Contract between this pipeline and dcat-ap-hub, exercised over real HTTP.

Covers both ends of the hub in the VISION.md lifecycle:

1. raw record -> hub download -> (fake) agent output -> dataset package ->
   ``Dataset.from_directory().process()`` reproduces train/test;
2. the package published under a URL (placeholders rewritten as the upload
   will) -> ``Dataset.from_url()`` -> download the package, follow
   ``prov:wasDerivedFrom`` to the raw dataset and download it -> ``process()``
   reproduces train/test. Following that link is done by the test until
   dcat-ap-hub does it (docs/dcat-ap-hub-interface.md, section 1).

The agent itself is replaced by a fixed processor.py, so this test checks only
the interfaces, not the model.
"""

import functools
import hashlib
import json
import tempfile
import threading
import unittest
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dcat_ap_hub import Dataset
from dcat_ap_hub.metadata.constants import PROCESSOR_PROFILE_URI, SPLIT_FILES
from dcat_ap_hub.processing.processor import apply_processor_logic

from agentic_data_engineer.pipeline import DataEngineeringPipeline
from agentic_data_engineer.retrieval import DcatApHubRetriever, dataset_spec_from_url

VALID_REPORT = "".join(
    f"## {title}\n\n" + "Documented decision with evidence. " * 15 + "\n\n"
    for title in (
        "Modality and skill", "Target candidates", "Split strategy",
        "Validation results", "Limitations and assumptions",
    )
)

# Stands in for the agent's generated processor; follows the prompt's contract.
PROCESSOR = '''
from pathlib import Path

import pandas as pd


def parse(data_dir):
    data_dir = Path(data_dir)
    tables = sorted(
        p for p in data_dir.rglob("*.csv")
        if "processed" not in p.relative_to(data_dir).parts
    )
    frames = [pd.read_csv(p, float_precision="round_trip") for p in tables]
    return pd.concat(frames, ignore_index=True).sort_values("id", kind="stable")


def process(data_dir, output_dir):
    df = parse(data_dir)
    test = df["id"] % 5 == 0
    df[~test].to_csv(Path(output_dir) / "train.csv", index=False)
    df[test].to_csv(Path(output_dir) / "test.csv", index=False)
'''


class _Handler(SimpleHTTPRequestHandler):
    # Serve scripts as text/plain, as raw.githubusercontent.com does.
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".py": "text/plain",
        ".jsonld": "application/ld+json",
    }

    def log_message(self, *args):
        pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HubContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.remote = self.root / "remote"
        self.remote.mkdir()
        handler = functools.partial(_Handler, directory=str(self.remote))
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.record_url = self._publish_raw_record()

    def _publish_raw_record(self) -> str:
        """A piveau-shaped raw record whose files live at the 'source portal'."""
        portal = self.remote / "portal"
        portal.mkdir()
        rows = [f"{i},{i * 0.1:.17g},{i % 2}" for i in range(1, 41)]
        (portal / "part1.csv").write_text("id,value,label\n" + "\n".join(rows[:20]) + "\n")
        (portal / "part2.csv").write_text("id,value,label\n" + "\n".join(rows[20:]) + "\n")
        dataset_id = "https://piveau.io/set/data/pump-sensor-data"
        record = {
            "@graph": [
                {
                    "@id": dataset_id,
                    "@type": "dcat:Dataset",
                    # ':' and '/' must not leak into folder names (I-17).
                    "dct:title": {"@language": "en", "@value": "Pump: Sensor/Data"},
                    "dct:description": {"@language": "en", "@value": "Fixture."},
                    "dcat:distribution": {"@id": f"{dataset_id}#files"},
                },
                {
                    "@id": f"{dataset_id}#files",
                    "@type": "dcat:Distribution",
                    "dct:title": {"@language": "en", "@value": "part.csv"},
                    # Several download URLs on one distribution (I-11).
                    "dcat:downloadURL": [
                        {"@id": f"{self.base}/portal/part1.csv"},
                        {"@id": f"{self.base}/portal/part2.csv"},
                    ],
                },
            ]
        }
        (self.remote / "raw.jsonld").write_text(json.dumps(record))
        return f"{self.base}/raw.jsonld"

    def _run_fake_agent(self):
        """Retrieve through the hub, then do what a successful agent run leaves behind."""
        spec = dataset_spec_from_url(self.record_url)
        retrieved = DcatApHubRetriever(verbose=False).retrieve(spec, self.root / "data")
        output_dir = self.root / "output" / spec.key / "run"
        output_dir.mkdir(parents=True)
        (output_dir / "processor.py").write_text(PROCESSOR)
        apply_processor_logic(output_dir / "processor.py", retrieved.data_dir, output_dir)
        (output_dir / "report.md").write_text(VALID_REPORT)
        DataEngineeringPipeline._require_agent_outputs(output_dir, "fake-run")
        self.source_data = DataEngineeringPipeline.record_source_data(
            retrieved.data_dir, record_url=spec.url, workspace_root=self.root
        )
        DataEngineeringPipeline.build_dataset_package(output_dir, spec, retrieved.data_dir)
        DataEngineeringPipeline.write_dataset_record(output_dir, retrieved)
        return retrieved, output_dir

    def assertReproduces(self, processed: Path, output_dir: Path):
        for name in SPLIT_FILES:
            self.assertEqual(
                _sha256(processed / name), _sha256(output_dir / name), name
            )

    def test_draft_record_declares_processor_with_hub_profile(self):
        _, output_dir = self._run_fake_agent()
        draft = json.loads((output_dir / "package" / "dcat-ap-metadata.jsonld").read_text())
        [processor] = [n for n in draft["@graph"] if n.get("@id", "").endswith("#processor")]
        self.assertEqual({"@id": PROCESSOR_PROFILE_URI}, processor["dct:conformsTo"])
        self.assertEqual(
            {"@id": "https://ade.invalid/run/package/processor.py"}, processor["dcat:downloadURL"]
        )
        # The raw files are no longer distributions of the AI-ready record.
        self.assertFalse(
            [n for n in draft["@graph"] if "part1.csv" in json.dumps(n)]
        )

    def test_hub_folder_is_safe_and_holds_every_file(self):
        retrieved, _ = self._run_fake_agent()
        self.assertEqual(retrieved.data_dir.name, "Pump Sensor Data")
        self.assertEqual(retrieved.metadata_title, "Pump: Sensor/Data")
        csvs = [path for path in retrieved.files if path.suffix == ".csv"]
        self.assertEqual(len(csvs), 2)
        self.assertTrue((retrieved.data_dir / "dcat-ap-metadata.jsonld").is_file())

    def test_run_package_processes_locally(self):
        retrieved, output_dir = self._run_fake_agent()
        # The package holds only the new files; with the raw files next to it
        # (as a consumer's download would have them) it is a hub dataset folder.
        self.assertEqual(
            {"processor.py", "dcat-ap-metadata.jsonld"},
            {path.name for path in (output_dir / "package").iterdir()},
        )
        folder = self.root / "consumer-local"
        shutil.copytree(retrieved.data_dir, folder)
        for path in (output_dir / "package").iterdir():
            shutil.copy2(path, folder / path.name)

        ds = Dataset.from_directory(folder)
        ds.process(verbose=False)

        self.assertReproduces(ds.processed_path, output_dir)

    def test_provenance_traces_every_raw_file_to_its_url(self):
        self._run_fake_agent()
        source = self.source_data

        self.assertEqual(self.record_url, source["record_url"])
        self.assertTrue(source["path"].startswith("data/"))
        self.assertEqual("dcat-ap-sources.json", source["sources_manifest"])
        self.assertEqual(
            {f"{self.base}/portal/part1.csv", f"{self.base}/portal/part2.csv"},
            {url for name, url in source["origins"].items() if name.endswith(".csv")},
        )
        self.assertEqual([], source["unrecorded"])
        self.assertEqual([], source["failed_sources"])

    def test_published_package_processes_from_url(self):
        retrieved, output_dir = self._run_fake_agent()
        (output_dir / "provenance.jsonld").write_text("{}")
        # Publishing = uploading the run's files and replacing the placeholders.
        base = f"{self.base}/ai-ready/"
        hosted = self.remote / "ai-ready"
        for relative in ("package/processor.py", "package/dcat-ap-metadata.jsonld", "provenance.jsonld"):
            target = hosted / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            text = (output_dir / relative).read_text()
            text = text.replace("https://ade.invalid/run/", base)
            text = text.replace("https://ade.invalid/dataset", base + "dataset")
            target.write_text(text)

        ds = Dataset.from_url(f"{base}package/dcat-ap-metadata.jsonld")
        self.assertEqual("Pump: Sensor/Data (AI-ready)", ds.title)
        self.assertEqual(["https://piveau.io/set/data/pump-sensor-data"], ds._meta.derived_from)
        package = ds.download(data_dir=self.root / "consumer", verbose=False)
        self.assertIn("processor.py", {f.path.name for f in package})

        # Follow prov:wasDerivedFrom: the catalog serves the raw record (here
        # under the URL it was harvested from) and its files.
        raw = Dataset.from_url(self.record_url).download(data_dir=self.root / "consumer-raw", verbose=False)
        folder = Path(raw.root)
        shutil.copy2(Path(package.root) / "processor.py", folder / "processor.py")
        shutil.copy2(Path(package.root) / "dcat-ap-metadata.jsonld", folder / "dcat-ap-metadata.jsonld")
        combined = Dataset.from_directory(folder)
        combined.process(verbose=False)
        self.assertReproduces(combined.processed_path, output_dir)


if __name__ == "__main__":
    unittest.main()

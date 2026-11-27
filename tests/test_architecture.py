import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agentic_data_engineer.agent.opencode import OpencodeHarness, OpencodeSettings
from agentic_data_engineer.config import PipelineConfig
from agentic_data_engineer.contracts import (
    AgentRequest,
    AgentRunResult,
    DatasetSpec,
    MetadataGenerationResult,
    ModelConfig,
    ProcessorCheckResult,
    RetrievedDataset,
)
from agentic_data_engineer.pipeline import DataEngineeringPipeline
from agentic_data_engineer.provenance import activity_detail, nodes_by_id
from agentic_data_engineer.retrieval.catalog import CATALOG_URL
from agentic_data_engineer.sandbox_paths import to_host, to_sandbox
from agentic_data_engineer.retrieval import (
    DcatApHubRetriever,
    EXAMPLE_DATASETS,
    dataset_spec_from_url,
    get_example,
    list_examples,
    validate_dataset_key,
)


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(self, spec, destination_root, *, force=False):
        self.calls.append((spec, destination_root, force))
        data_dir = destination_root / spec.key
        data_dir.mkdir(parents=True, exist_ok=True)
        raw_file = data_dir / "raw.csv"
        raw_file.write_text("feature,target\n1,0\n", encoding="utf-8")
        return RetrievedDataset(
            spec=spec,
            data_dir=data_dir,
            metadata_title=spec.title,
            files=(raw_file,),
        )


VALID_REPORT = "".join(
    f"## {title}\n\n" + "Documented decision with evidence. " * 15 + "\n\n"
    for title in (
        "Modality and skill", "Target candidates", "Split strategy",
        "Augmentation", "Validation results", "Limitations and assumptions",
    )
)


class FakeHarness:
    def __init__(self):
        self.calls = []

    @property
    def name(self):
        return "fake"

    def run(self, request, model):
        self.calls.append((request, model))
        self.saw_data_copy = (request.output_dir / "ade_augment").exists()
        artifact = request.output_dir / "processor.py"
        artifact.write_text(
            "def process(data_dir, output_dir):\n    pass\n", encoding="utf-8"
        )
        train = request.output_dir / "train.csv"
        test = request.output_dir / "test.csv"
        train.write_text("feature,target\n1,0\n", encoding="utf-8")
        test.write_text("feature,target\n2,1\n", encoding="utf-8")
        (request.output_dir / "report.md").write_text(VALID_REPORT, encoding="utf-8")
        return AgentRunResult(
            harness=self.name,
            run_id="fake-run",
            output_dir=request.output_dir,
            artifacts=(artifact, train, test),
        )

    def resume(self, request, model, previous, message):
        """Host feedback; the fake agent changes nothing unless a subclass does."""
        self.feedback = getattr(self, "feedback", []) + [message]
        return previous


class FakeMetadataGenerator:
    def __init__(self):
        self.calls = []
        self.preflight_calls = []

    @property
    def name(self):
        return "fake-metadata"

    def preflight(self, dataset):
        self.preflight_calls.append(dataset)

    def generate(self, dataset, output_dir):
        self.calls.append((dataset, output_dir))
        self.assert_agent_outputs_exist(output_dir)
        path = output_dir / "croissant.json"
        path.write_text("{}\n", encoding="utf-8")
        return MetadataGenerationResult(generator=self.name, path=path)

    @staticmethod
    def assert_agent_outputs_exist(output_dir):
        for name in ("processor.py", "train.csv", "test.csv"):
            if not (output_dir / name).is_file():
                raise AssertionError(f"Metadata ran before the agent created {name}")


# Datasets without a local folder, so the retriever downloads them. They are not
# catalog examples; the tests only need specs for remote records.
TCM_SPEC = DatasetSpec(
    key="tcm-predictive-maintenance",
    title="TCM: Benchmark Datasets for Predictive Maintenance in Steel Manufacturing",
    url="http://data.sdil.de/en/dataset/10-5281-zenodo-11469702",
)
CHEMICAL_SPEC = DatasetSpec(
    key="chemical-process-safety",
    title="AI-Ready Simulation Dataset for Chemical Process Safety and Accident Prevention",
    url="http://data.sdil.de/en/dataset/10-5281-zenodo-18200704",
)
INDUSTRY5_SPEC = DatasetSpec(
    key="industry-5-cyber-physical-systems",
    title=(
        "Smart Cyber-Physical Systems Dataset for Real-Time Optimization, "
        "Resilience, and Sustainability in Industry 5.0"
    ),
    url="http://data.sdil.de/en/dataset/10-5281-zenodo-18177239",
)


class FakeProcessorChecker:
    """Stands in for the isolated re-run; records what it was asked to check."""

    def __init__(self):
        self.calls = []

    @property
    def name(self):
        return "fake-processor-check"

    def check(self, package_dir, expected, *, raw_dir=None):
        self.calls.append((package_dir, dict(expected)))
        self.raw_dirs = getattr(self, "raw_dirs", []) + [raw_dir]
        return ProcessorCheckResult(
            checker=self.name,
            sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in expected.items()},
            runtime="fake",
        )


class CatalogAndRetrievalTests(unittest.TestCase):
    def test_catalog_contains_configured_examples(self):
        examples = list_examples()
        self.assertEqual(len(EXAMPLE_DATASETS), len(examples))
        self.assertEqual(set(EXAMPLE_DATASETS), {example.key for example in examples})
        self.assertEqual(examples[0], get_example(examples[0].key))
        self.assertEqual(
            f"{CATALOG_URL}/huggingface/rynaxzion-predictive-maintenance-engine-data",
            get_example("predictive-maintenance-engine-data").url,
        )

    def test_multimodal_examples_have_safe_keys_and_metadata(self):
        for key in (
            "copper-rings-insertion-attempts",
            "vale-semantic-terrain-segmentation",
            "printed-paper-scratches",
            "bearing",
            "machine-predictive-maintenance-classification",
            "workpieces-image-dataset",
        ):
            spec = get_example(key)
            self.assertEqual(key, validate_dataset_key(spec.key))
            if spec.metadata_resource is not None:
                self.assertIsNotNone(DcatApHubRetriever._metadata_resource(spec))

    def test_examples_are_records_on_the_catalog_server(self):
        portals = {"darus", "huggingface", "kaggle", "zenodo"}
        for example in list_examples():
            # Downloaded by dcat-ap-hub, not read from a hand-made folder.
            self.assertIsNone(example.local_dir_name, example.key)
            if not example.url.startswith(f"{CATALOG_URL}/"):
                continue  # multimodal examples, see the next test
            portal, slug = example.url.removeprefix(f"{CATALOG_URL}/").split("/")
            self.assertIn(portal, portals, example.key)
            self.assertRegex(slug, r"^[a-z0-9-]+$", example.key)

    def test_unknown_example_fails(self):
        with self.assertRaisesRegex(KeyError, "Unknown example"):
            get_example("not-enabled")

    def test_url_builds_stable_safe_dataset_spec(self):
        url = "https://catalog.example.org/datasets/process-safety"

        first = dataset_spec_from_url(url)
        second = dataset_spec_from_url(f"  {url}  ")

        self.assertEqual(first, second)
        self.assertRegex(first.key, r"^url-[0-9a-f]{12}$")
        self.assertEqual(url, first.url)
        self.assertIn("catalog.example.org", first.title)

    def test_url_rejects_non_http_sources(self):
        for url in ("relative.jsonld", "file:///tmp/dataset.jsonld", ""):
            with self.subTest(url=url):
                with self.assertRaisesRegex(ValueError, "absolute HTTP"):
                    dataset_spec_from_url(url)

    def test_dataset_key_rejects_path_traversal(self):
        for key in ("../escape", ".hidden", "nested/path", "with space"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "Dataset keys"):
                    validate_dataset_key(key)

    def test_dcat_adapter_downloads_to_stable_example_directory(self):
        calls = []

        class FakeDataset:
            title = "Metadata title"

            def download(self, *, data_dir, force, verbose):
                calls.append((data_dir, force, verbose))
                data_dir.mkdir(parents=True, exist_ok=True)
                file_path = data_dir / "table.csv"
                file_path.write_text("x\n1\n", encoding="utf-8")
                asset = SimpleNamespace(path=file_path)
                return FakeCollection(data_dir, [asset])

        class FakeCollection:
            def __init__(self, root, assets):
                self.root = root
                self.assets = assets

            def __iter__(self):
                return iter(self.assets)

        factory_urls = []

        def factory(url):
            factory_urls.append(url)
            return FakeDataset()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            spec = CHEMICAL_SPEC
            result = DcatApHubRetriever(
                dataset_factory=factory,
                verbose=False,
            ).retrieve(spec, root, force=True)

            self.assertEqual([spec.url], factory_urls)
            self.assertEqual(root / spec.key, result.data_dir)
            self.assertEqual("Metadata title", result.metadata_title)
            self.assertEqual((root / spec.key / "table.csv",), result.files)
            self.assertEqual([(root / spec.key, True, False)], calls)

    def test_dcat_adapter_accepts_url_derived_dataset(self):
        remote = DatasetSpec(
            key="url-123456789abc",
            title="Remote",
            url="https://example.invalid/dataset",
        )

        class EmptyCollection:
            def __init__(self, root):
                self.root = root

            def __iter__(self):
                return iter(())

        class RemoteDataset:
            title = "Remote metadata title"

            def download(self, *, data_dir, force, verbose):
                data_dir.mkdir(parents=True, exist_ok=True)
                return EmptyCollection(data_dir)

        retriever = DcatApHubRetriever(dataset_factory=lambda _url: RemoteDataset())
        with tempfile.TemporaryDirectory() as temp_dir:
            result = retriever.retrieve(remote, Path(temp_dir))

        self.assertEqual(remote, result.spec)
        self.assertEqual("Remote metadata title", result.metadata_title)

    def test_dcat_adapter_rejects_html_instead_of_dataset_asset(self):
        class HtmlCollection:
            def __init__(self, root, asset):
                self.root = root
                self.asset = asset

            def __iter__(self):
                return iter((self.asset,))

        class LoginPageDataset:
            title = "Protected dataset"

            def download(self, *, data_dir, force, verbose):
                data_dir.mkdir(parents=True, exist_ok=True)
                path = data_dir / "archive.html"
                path.write_text("<html>Sign in</html>", encoding="utf-8")
                return HtmlCollection(data_dir, SimpleNamespace(path=path))

        spec = dataset_spec_from_url("https://example.test/protected")
        retriever = DcatApHubRetriever(
            dataset_factory=lambda _url: LoginPageDataset()
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "authentication"):
                retriever.retrieve(spec, Path(temp_dir))

    def test_dcat_adapter_reuses_configured_local_dataset_directory(self):
        calls = []

        class LocalCollection:
            def __init__(self, root, assets):
                self.root = root
                self.assets = assets

            def __iter__(self):
                return iter(self.assets)

        class LocalDataset:
            title = "Local title"

            def download(self, *, data_dir, force, verbose):
                calls.append((data_dir, force, verbose))
                asset = SimpleNamespace(path=data_dir / "table.csv")
                return LocalCollection(data_dir, [asset])

        spec = DatasetSpec(
            key="local-example",
            title="Local Example",
            url="https://example.test/local",
            local_dir_name="Local Dataset Directory",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            local_dir = root / "Local Dataset Directory"
            local_dir.mkdir()
            (local_dir / "table.csv").write_text("x\n1\n", encoding="utf-8")
            result = DcatApHubRetriever(
                dataset_factory=lambda _url: self.fail("URL fetch was used"),
                local_dataset_factory=lambda path: (
                    calls.append(("factory", path)) or LocalDataset()
                ),
                verbose=False,
            ).retrieve(spec, root, force=True)

            self.assertEqual(local_dir, result.data_dir)
            self.assertEqual((local_dir / "table.csv",), result.files)
            self.assertEqual(("factory", local_dir), calls[0])
            self.assertEqual((local_dir, False, False), calls[1])


class PipelineArchitectureTests(unittest.TestCase):
    def test_core_package_import_does_not_load_opencode(self):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = "src"
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import agentic_data_engineer; "
                    "assert 'opencode_ai' not in sys.modules; "
                    "assert 'dcat_ap_hub' not in sys.modules; "
                    "assert 'croissant_baker' not in sys.modules"
                ),
            ],
            cwd=Path(__file__).resolve().parents[1],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(0, completed.returncode, completed.stderr)

    def test_pipeline_injects_retriever_harness_and_model(self):
        retriever = FakeRetriever()
        harness = FakeHarness()
        metadata_generator = FakeMetadataGenerator()
        model = ModelConfig("provider-a", "model-a", {"temperature": 0})

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            prompt = root / "agent.md"
            prompt.write_text("System prompt", encoding="utf-8")
            config = PipelineConfig(
                workspace_root=root,
                prompt_path=prompt,
                model=model,
            )
            pipeline = DataEngineeringPipeline(
                retriever=retriever,
                harness=harness,
                metadata_generator=metadata_generator,
                processor_checker=FakeProcessorChecker(),
                config=config,
            )

            result = pipeline.run_spec(TCM_SPEC)

            self.assertEqual("fake", result.agent.harness)
            self.assertEqual(1, len(retriever.calls))
            request, received_model = harness.calls[0]
            self.assertIs(model, received_model)
            self.assertEqual(root / "data" / result.dataset.spec.key, request.dataset.data_dir)
            self.assertEqual(
                root / "output" / result.dataset.spec.key / "runs",
                request.output_dir.parent,
            )
            self.assertIn("provider-a__model-a", request.output_dir.name)
            self.assertEqual(config.load_system_prompt(), request.system_prompt)
            # The agent sees container paths only, never host paths.
            self.assertIn("/workspace/data/tcm-predictive-maintenance", request.task_prompt)
            self.assertNotIn(str(root), request.task_prompt)
            self.assertEqual(f"/workspace/output/{result.dataset.spec.key}/runs/{request.output_dir.name}", request.agent_output_dir)
            self.assertIn("do not create or edit that file", request.task_prompt)
            self.assertEqual("fake-metadata", result.metadata.generator)
            self.assertTrue(result.metadata.path.is_file())
            self.assertEqual(
                [(result.dataset, request.output_dir)],
                metadata_generator.calls,
            )
            self.assertEqual(
                [result.dataset],
                metadata_generator.preflight_calls,
            )
            self.assertEqual(
                request.output_dir / "provenance.jsonld",
                result.provenance_path,
            )
            provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
            nodes = nodes_by_id(provenance)
            # Agents: harness with its run id, and the model acting for it.
            harness_node = nodes["https://ade.invalid/dataset#harness"]
            self.assertEqual(("fake", "fake-run"), (harness_node["foaf:name"], harness_node["hammerhai:runId"]))
            self.assertEqual("provider-a/model-a", nodes["https://ade.invalid/dataset#model"]["foaf:name"])
            train_node = nodes["https://ade.invalid/run/train.csv"]
            self.assertEqual({"@id": "https://ade.invalid/dataset#model"}, train_node["prov:wasAttributedTo"])
            self.assertEqual(
                hashlib.sha256((request.output_dir / "train.csv").read_bytes()).hexdigest(),
                train_node["spdx:checksum"]["spdx:checksumValue"]["@value"],
            )
            croissant_node = nodes["https://ade.invalid/run/croissant.json"]
            self.assertEqual("metadata_generator", croissant_node["hammerhai:producer"])
            self.assertEqual(
                "fake-metadata", nodes["https://ade.invalid/dataset#metadata-generator"]["foaf:name"]
            )
            self.assertIn("https://ade.invalid/run/processor.py", nodes)
            self.assertEqual("host", nodes["https://ade.invalid/run/dcat-ap-metadata.jsonld"]["hammerhai:producer"])
            # No package folder: one copy of every file at the run's top level.
            self.assertFalse((request.output_dir / "package").exists())
            self.assertFalse((request.output_dir / "data").exists())
            self.assertFalse(harness.saw_data_copy)
            # The raw data is recorded in place, not copied into the run.
            self.assertFalse((request.output_dir / "raw.csv").exists())
            self.assertFalse((request.output_dir / "source_files.json").exists())
            raw = request.dataset.data_dir / "raw.csv"
            raw_node = nodes["https://ade.invalid/dataset#source/raw.csv"]
            self.assertEqual({"@id": request.dataset.spec.url}, raw_node["dct:isPartOf"])
            self.assertEqual(
                hashlib.sha256(raw.read_bytes()).hexdigest(),
                raw_node["spdx:checksum"]["spdx:checksumValue"]["@value"],
            )
            # The fake retriever is not the hub: no manifest, so no file origin.
            self.assertNotIn("prov:wasDerivedFrom", raw_node)
            raw_data = activity_detail(provenance, "raw_data")
            self.assertEqual(str(request.dataset.data_dir.relative_to(root)), raw_data["path"])
            self.assertEqual(request.dataset.spec.url, raw_data["record_url"])
            self.assertIsNone(raw_data["sources_manifest"])
            self.assertEqual(["raw.csv"], raw_data["unrecorded"])
            package = activity_detail(provenance, "dataset_package")
            self.assertEqual("processor.py", package["processor"]["path"])
            self.assertEqual(
                {
                    "checker": "fake-processor-check",
                    "reproduced": ["test.csv", "train.csv"],
                    "assets_reproduced": 0,
                    "runtime": "fake",
                },
                package["processor_check"],
            )
            # Record of the AI-ready dataset: its own node, the raw one only by URI.
            record = json.loads(
                (request.output_dir / "dcat-ap-metadata.jsonld").read_text(encoding="utf-8")
            )
            graph = {node["@id"]: node for node in record["@graph"]}
            dataset_node = graph["https://ade.invalid/dataset"]
            self.assertEqual("dcat:Dataset", dataset_node["@type"])
            self.assertEqual([n for n in record["@graph"] if n.get("@type") == "dcat:Dataset"], [dataset_node])
            self.assertEqual({"@id": request.dataset.spec.url}, dataset_node["prov:wasDerivedFrom"])
            self.assertEqual({"@id": request.dataset.spec.url}, dataset_node["dct:source"])
            self.assertTrue(dataset_node["dct:title"]["@value"].endswith(" (AI-ready)"))
            processor_node = graph["https://ade.invalid/dataset#processor"]
            self.assertEqual([{"@id": processor_node["@id"]}], dataset_node["dct:relation"])
            self.assertEqual("rdfs:Resource", processor_node["@type"])
            self.assertEqual(
                {"@id": "https://ade.invalid/run/processor.py"}, processor_node["dcat:downloadURL"]
            )
            self.assertEqual(
                {"@id": "https://data.hammerhai.eu/vocab/Processor"}, processor_node["dct:conformsTo"]
            )
            self.assertEqual(
                [{"@id": "https://ade.invalid/dataset#croissant"}, {"@id": "https://ade.invalid/dataset#provenance"}],
                dataset_node["dcat:distribution"],
            )
            activity_node = graph["https://ade.invalid/dataset#activity"]
            self.assertIn("provider-a/model-a", activity_node["dct:description"])
            # The record and provenance are valid RDF.
            import rdflib

            for document in (record, provenance):
                self.assertGreater(len(rdflib.Graph().parse(data=json.dumps(document), format="json-ld")), 10)

    def test_scratch_files_move_out_of_the_run_top_level(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            for name in ("processor.py", "train.csv", "test.csv", "agent.log", "_validate.py", "notes.md"):
                (output_dir / name).write_text("x", encoding="utf-8")
            (output_dir / ".pi-sessions").mkdir()

            moved = DataEngineeringPipeline.move_scratch_files(output_dir)

            self.assertEqual(["_validate.py", "notes.md"], moved)
            self.assertTrue((output_dir / "scratch" / "_validate.py").is_file())
            self.assertTrue((output_dir / "processor.py").is_file())
            self.assertTrue((output_dir / ".pi-sessions").is_dir())
            self.assertEqual([], DataEngineeringPipeline.move_scratch_files(output_dir))

    def test_scratch_keeps_multimodal_deliverables(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            for name in (
                "processor.py", "train.parquet", "test.parquet", "report.md",
                "augmentation.csv", "train.csv", "helper.py",
            ):
                (output_dir / name).write_text("x", encoding="utf-8")
            for name in ("train", "test", "tmp_assets"):
                (output_dir / name).mkdir()

            moved = DataEngineeringPipeline.move_scratch_files(
                output_dir, output_format="parquet"
            )

            # train.csv is not a deliverable when the format is parquet.
            self.assertEqual(["helper.py", "tmp_assets", "train.csv"], moved)
            for name in ("report.md", "augmentation.csv", "train", "test", "train.parquet"):
                self.assertTrue((output_dir / name).exists(), name)

    def _augmenting_pipeline(self, root, augment_source):
        class AugmentingHarness(FakeHarness):
            def run(self, request, model):
                result = super().run(request, model)
                out = request.output_dir
                (out / "augment.py").write_text(augment_source, encoding="utf-8")
                (out / "train_augmented.csv").write_text(
                    "feature,target\n1,0\n1,0\n", encoding="utf-8"
                )
                (out / "augmentation.csv").write_text(
                    "row_index,technique\n1,tabular.random_oversampling\n", encoding="utf-8"
                )
                # Exported assets, e.g. per-observation series files.
                for split in ("train", "test"):
                    (out / split / "series").mkdir(parents=True)
                    (out / split / "series" / "a.csv").write_text("t,v\n0,1\n", encoding="utf-8")
                return result

        prompt = root / "agent.md"
        prompt.write_text("System prompt", encoding="utf-8")
        (root / "augmentation.md").write_text("Augment.", encoding="utf-8")
        checker = FakeProcessorChecker()
        pipeline = DataEngineeringPipeline(
            retriever=FakeRetriever(),
            harness=AugmentingHarness(),
            metadata_generator=FakeMetadataGenerator(),
            processor_checker=checker,
            config=PipelineConfig(
                workspace_root=root,
                prompt_path=prompt,
                model=ModelConfig("provider", "model"),
                data_augmentation=True,
            ),
        )
        return pipeline, checker

    VALID_AUGMENT = (
        "from ade_augment import Augmenter, tabular\n\n"
        "SEED = 42\n\n"
        "def augment(split_dir):\n"
        "    aug = Augmenter(split_dir, seed=SEED, target='target')\n"
        "    aug.apply(tabular.random_oversampling, balance=True)\n"
        "    aug.write()\n"
    )

    def test_augmented_run_checks_and_packages_augment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            pipeline, checker = self._augmenting_pipeline(root, self.VALID_AUGMENT)

            result = pipeline.run_spec(TCM_SPEC)

            self.assertEqual(
                [
                    "train.csv", "test.csv", "train_augmented.csv", "augmentation.csv",
                    "test/series/a.csv", "train/series/a.csv",
                ],
                list(checker.calls[0][1]),
            )
            provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
            package = activity_detail(provenance, "dataset_package")
            self.assertEqual(2, package["processor_check"]["assets_reproduced"])
            data = result.provenance_path.parent
            self.assertTrue((data / "augment.py").is_file())
            self.assertTrue((data / "ade_augment" / "__init__.py").is_file())
            self.assertFalse(list((data / "ade_augment").rglob("__pycache__")))
            record = json.loads((data / "dcat-ap-metadata.jsonld").read_text(encoding="utf-8"))
            ids = {node["@id"] for node in record["@graph"]}
            self.assertLessEqual(
                {"https://ade.invalid/dataset#augmenter", "https://ade.invalid/dataset#augmentation-library"}, ids
            )
            dataset = next(n for n in record["@graph"] if n["@id"] == "https://ade.invalid/dataset")
            self.assertIn({"@id": "https://ade.invalid/dataset#augmenter"}, dataset["dct:relation"])
            self.assertEqual("augment.py", package["augmenter"]["path"])
            self.assertIn("ade_augment/_core.py", package["augmentation_library"]["files"])
            nodes = nodes_by_id(provenance)
            for name in ("augment.py", "train_augmented.csv", "augmentation.csv", "ade_augment/_core.py"):
                self.assertIn(f"https://ade.invalid/run/{name}", nodes)
            self.assertTrue(activity_detail(provenance, "options")["data_augmentation"])

    def test_augment_script_outside_the_library_is_rejected(self):
        source = (
            "import numpy as np\n\n"
            "def augment(split_dir):\n"
            "    np.random.seed(0)\n"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline, checker = self._augmenting_pipeline(Path(temp_dir).resolve(), source)
            with self.assertRaisesRegex(ValueError, "ade_augment library"):
                pipeline.run_spec(TCM_SPEC)
            self.assertEqual([], checker.calls)

    def test_augmented_run_without_augment_outputs_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            prompt = root / "agent.md"
            prompt.write_text("System prompt", encoding="utf-8")
            (root / "augmentation.md").write_text("Augment.", encoding="utf-8")
            pipeline = DataEngineeringPipeline(
                retriever=FakeRetriever(),
                harness=FakeHarness(),
                metadata_generator=FakeMetadataGenerator(),
                processor_checker=FakeProcessorChecker(),
                config=PipelineConfig(
                    workspace_root=root,
                    prompt_path=prompt,
                    model=ModelConfig("provider", "model"),
                    data_augmentation=True,
                ),
            )
            with self.assertRaisesRegex(ValueError, "augment.py"):
                pipeline.run_spec(TCM_SPEC)

    def _pipeline(self, root, harness, *, check_runner=None, rounds=2, augmentation=False):
        prompt = root / "agent.md"
        prompt.write_text("System prompt", encoding="utf-8")
        (root / "augmentation.md").write_text("Augment.", encoding="utf-8")
        return DataEngineeringPipeline(
            retriever=FakeRetriever(),
            harness=harness,
            metadata_generator=FakeMetadataGenerator(),
            processor_checker=FakeProcessorChecker(),
            config=PipelineConfig(
                workspace_root=root,
                prompt_path=prompt,
                model=ModelConfig("provider", "model"),
                data_augmentation=augmentation,
                feedback_rounds=rounds,
            ),
            check_runner=check_runner,
        )

    def test_failed_host_checks_are_handed_back_until_fixed(self):
        class FakeRunner:
            name = "fake-mcp"

            def __init__(self):
                self.calls = []

            def call(self, tool, arguments):
                self.calls.append((tool, dict(arguments)))
                text = (to_host(arguments["run_dir"], self.root) / "train.csv").read_text()
                if tool == "validate_tabular" and "nan" in text:
                    return {"ok": False, "problems": ["train has NaN"]}
                return {"ok": True, "problems": []}

        class FixingHarness(FakeHarness):
            def run(self, request, model):
                result = super().run(request, model)
                (request.output_dir / "train.csv").write_text("feature,target\nnan,0\n")
                # The session's tool calls, as the Pi harness reports them.
                return dataclasses.replace(result, tool_calls=(
                    {"tool": "bash", "arguments": {"command": "ls"}},
                    {"tool": "mcp__ade_tools__validate_tabular",
                     "arguments": {"run_dir": "/workspace/elsewhere", "target_col": "target",
                                   "task_type": "classification"}},
                ))

            def resume(self, request, model, previous, message):
                super().resume(request, model, previous, message)
                (request.output_dir / "train.csv").write_text("feature,target\n1,0\n")
                return previous

        runner = FakeRunner()
        harness = FixingHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            runner.root = root
            result = self._pipeline(root, harness, check_runner=runner).run_spec(TCM_SPEC)

            self.assertEqual(1, len(harness.feedback))
            self.assertIn("validate_tabular: train has NaN", harness.feedback[0])
            provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
            validation = activity_detail(provenance, "host_validation")
            self.assertEqual(1, validation["feedback_rounds"])
            self.assertEqual("fake-mcp", validation["check_runner"])
            self.assertEqual([], validation["rounds"][-1]["problems"])
            # run_dir is always set by the host; check_split_manifests always runs.
            self.assertEqual(
                ["check_split_manifests", "validate_tabular"] * 2,
                [tool for tool, _ in runner.calls],
            )
            container_run = to_sandbox(result.provenance_path.parent, root)
            self.assertTrue(container_run.startswith("/workspace/output/"))
            self.assertTrue(all(args["run_dir"] == container_run for _, args in runner.calls))
            self.assertEqual(
                {"target_col": "target", "task_type": "classification"},
                validation["rounds"][-1]["checks"][1]["arguments"],
            )

    def test_missing_validator_call_fails_after_feedback_rounds(self):
        class OkRunner:
            name = "ok"

            def call(self, tool, arguments):
                return {"ok": True, "problems": []}

        harness = FakeHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = self._pipeline(Path(temp_dir).resolve(), harness, check_runner=OkRunner(), rounds=1)
            with self.assertRaisesRegex(ValueError, "after 1 feedback round.*never called validate_tabular"):
                pipeline.run_spec(TCM_SPEC)
            self.assertEqual(1, len(harness.feedback))

    def test_harness_is_closed_after_success_and_failure(self):
        class ClosingHarness(FakeHarness):
            closed = 0

            def close(self, request):
                ClosingHarness.closed += 1

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            self._pipeline(root, ClosingHarness()).run_spec(TCM_SPEC)
            self.assertEqual(1, ClosingHarness.closed)
            failing = self._pipeline(root, ClosingHarness(), check_runner=type(
                "R", (), {"name": "r", "call": lambda self, tool, args: {"ok": False, "problems": ["bad"]}}
            )(), rounds=0)
            with self.assertRaises(ValueError):
                failing.run_spec(TCM_SPEC)
            self.assertEqual(2, ClosingHarness.closed)

    def test_failed_processor_check_is_handed_back(self):
        class FlakyChecker(FakeProcessorChecker):
            def check(self, package_dir, expected, *, raw_dir=None):
                if not self.calls:
                    self.calls.append("failed")
                    raise ValueError("processor.py does not reproduce the exported train.csv")
                return super().check(package_dir, expected, raw_dir=raw_dir)

        harness = FakeHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            pipeline = self._pipeline(Path(temp_dir).resolve(), harness)
            pipeline.processor_checker = FlakyChecker()
            result = pipeline.run_spec(TCM_SPEC)
            self.assertIn("processor check: processor.py does not reproduce", harness.feedback[0])
            provenance = json.loads(result.provenance_path.read_text(encoding="utf-8"))
            self.assertIsNone(activity_detail(provenance, "host_validation")["check_runner"])

    def test_retriever_downloads_from_packaged_metadata_and_reuses_it(self):
        calls = []

        class Collection:
            def __init__(self, root):
                self.root = root

            def __iter__(self):
                return iter((SimpleNamespace(path=self.root / "img.png"),))

        class FileDataset:
            title = "From packaged record"

            def download(self, *, data_dir, force, verbose):
                target = data_dir / "Package"
                target.mkdir(parents=True, exist_ok=True)
                (target / "img.png").write_bytes(b"png")
                return Collection(target)

        spec = get_example("bearing")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            retriever = DcatApHubRetriever(
                dataset_factory=lambda _url: self.fail("URL fetch was used"),
                file_dataset_factory=lambda path: calls.append(("file", path)) or FileDataset(),
                local_dataset_factory=lambda path: calls.append(("dir", path)) or FileDataset(),
                verbose=False,
            )
            (root / "bearing" / "Package").mkdir(parents=True)
            (root / "bearing" / "Package" / "dcat-ap-sources.json").write_text(
                json.dumps({"record": "/Users/someone/project/src/x.jsonld", "sources": [], "files": {}})
            )
            first = retriever.retrieve(spec, root)
            self.assertTrue((first.data_dir / "dcat-ap-metadata.jsonld").is_file())
            # No host path survives in the sidecar the agent reads.
            sources = json.loads((first.data_dir / "dcat-ap-sources.json").read_text())
            self.assertEqual(spec.url, sources["record"])
            self.assertTrue(sources["record_file"].endswith("mimii-dg-bearing.jsonld"))
            retriever.retrieve(spec, root)

        self.assertEqual("file", calls[0][0])
        self.assertEqual(("dir", root / "bearing" / "Package"), calls[1])

    def test_pipeline_runs_url_derived_spec(self):
        retriever = FakeRetriever()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            prompt = root / "agent.md"
            prompt.write_text("System prompt", encoding="utf-8")
            pipeline = DataEngineeringPipeline(
                retriever=retriever,
                harness=FakeHarness(),
                metadata_generator=FakeMetadataGenerator(),
                processor_checker=FakeProcessorChecker(),
                config=PipelineConfig(
                    workspace_root=root,
                    prompt_path=prompt,
                    model=ModelConfig("provider", "model"),
                ),
            )
            spec = dataset_spec_from_url(
                "https://catalog.example.org/dataset/example"
            )

            result = pipeline.run_spec(spec)

            self.assertEqual(spec, result.dataset.spec)
            self.assertEqual(spec, retriever.calls[0][0])
            self.assertEqual(root / "data" / spec.key, result.dataset.data_dir)

    def test_repeated_runs_use_distinct_provider_model_output_directories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            prompt = root / "agent.md"
            prompt.write_text("System prompt", encoding="utf-8")
            pipeline = DataEngineeringPipeline(
                retriever=FakeRetriever(),
                harness=FakeHarness(),
                metadata_generator=FakeMetadataGenerator(),
                processor_checker=FakeProcessorChecker(),
                config=PipelineConfig(
                    workspace_root=root,
                    prompt_path=prompt,
                    model=ModelConfig("gwdg", "devstral/model"),
                ),
            )

            first = pipeline.run_spec(CHEMICAL_SPEC)
            second = pipeline.run_spec(CHEMICAL_SPEC)

            self.assertNotEqual(first.agent.output_dir, second.agent.output_dir)
            self.assertTrue(first.provenance_path.is_file())
            self.assertTrue(second.provenance_path.is_file())
            self.assertIn(
                "gwdg__devstral-model",
                first.agent.output_dir.name,
            )

    def test_pipeline_can_process_all_enabled_examples(self):
        retriever = FakeRetriever()
        harness = FakeHarness()
        metadata_generator = FakeMetadataGenerator()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            prompt = root / "agent.md"
            prompt.write_text("System prompt", encoding="utf-8")
            pipeline = DataEngineeringPipeline(
                retriever=retriever,
                harness=harness,
                metadata_generator=metadata_generator,
                processor_checker=FakeProcessorChecker(),
                config=PipelineConfig(
                    workspace_root=root,
                    prompt_path=prompt,
                    model=ModelConfig("provider", "model"),
                ),
            )

            results = pipeline.run_examples()

            self.assertEqual(len(EXAMPLE_DATASETS), len(results))
            self.assertEqual(set(EXAMPLE_DATASETS), {result.dataset.spec.key for result in results})
            self.assertEqual(len(EXAMPLE_DATASETS), len(harness.calls))
            self.assertEqual(len(EXAMPLE_DATASETS), len(metadata_generator.calls))

    def test_pipeline_rejects_processor_without_process_entry_point(self):
        class NoProcessHarness(FakeHarness):
            def run(self, request, model):
                result = super().run(request, model)
                (request.output_dir / "processor.py").write_text(
                    "def parse(data_dir, target_col):\n    pass\n", encoding="utf-8"
                )
                return result

        metadata_generator = FakeMetadataGenerator()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            prompt = root / "agent.md"
            prompt.write_text("System prompt", encoding="utf-8")
            pipeline = DataEngineeringPipeline(
                retriever=FakeRetriever(),
                harness=NoProcessHarness(),
                metadata_generator=metadata_generator,
                processor_checker=FakeProcessorChecker(),
                config=PipelineConfig(
                    workspace_root=root,
                    prompt_path=prompt,
                    model=ModelConfig("provider", "model"),
                ),
            )

            with self.assertRaisesRegex(ValueError, "process\\(data_dir, output_dir\\)"):
                pipeline.run_spec(TCM_SPEC)
            self.assertEqual([], metadata_generator.calls)

    def test_pipeline_rejects_false_harness_completion_before_metadata(self):
        class MissingOutputHarness:
            @property
            def name(self):
                return "missing-output"

            def run(self, request, _model):
                (request.output_dir / "processor.py").write_text(
                    "# incomplete\n",
                    encoding="utf-8",
                )
                return AgentRunResult(
                    harness=self.name,
                    run_id="false-success",
                    output_dir=request.output_dir,
                )

            def resume(self, request, model, previous, message):
                return previous

        retriever = FakeRetriever()
        metadata_generator = FakeMetadataGenerator()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            prompt = root / "agent.md"
            prompt.write_text("System prompt", encoding="utf-8")
            pipeline = DataEngineeringPipeline(
                retriever=retriever,
                harness=MissingOutputHarness(),
                metadata_generator=metadata_generator,
                processor_checker=FakeProcessorChecker(),
                config=PipelineConfig(
                    workspace_root=root,
                    prompt_path=prompt,
                    model=ModelConfig("provider", "model"),
                ),
            )

            with self.assertRaisesRegex(
                ValueError,
                r"Agent run 'false-success'.*train\.csv.*test\.csv",
            ):
                pipeline.run_spec(TCM_SPEC)
            self.assertEqual([], metadata_generator.calls)

    def test_pipeline_rejects_invalid_metadata_before_agent_run(self):
        class RejectingMetadataGenerator(FakeMetadataGenerator):
            def preflight(self, dataset):
                raise ValueError("missing Croissant source metadata")

        retriever = FakeRetriever()
        harness = FakeHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            prompt = root / "agent.md"
            prompt.write_text("System prompt", encoding="utf-8")
            pipeline = DataEngineeringPipeline(
                retriever=retriever,
                harness=harness,
                metadata_generator=RejectingMetadataGenerator(),
                processor_checker=FakeProcessorChecker(),
                config=PipelineConfig(
                    workspace_root=root,
                    prompt_path=prompt,
                    model=ModelConfig("provider", "model"),
                ),
            )

            with self.assertRaisesRegex(
                ValueError,
                "missing Croissant source metadata",
            ):
                pipeline.run_spec(CHEMICAL_SPEC)

            self.assertEqual([], harness.calls)


class OpencodeAdapterTests(unittest.TestCase):
    def test_adapter_resume_reuses_the_session(self):
        chats = []
        creates = []

        class FakeSessionApi:
            def create(self):
                creates.append(True)
                return SimpleNamespace(id="session-1")

            def chat(self, session_id, **kwargs):
                chats.append((session_id, kwargs["parts"][0]["text"]))
                return SimpleNamespace(id=f"m{len(chats)}", **kwargs["extra_body"]["model"])

            def messages(self, _session_id):
                return []

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            (root / "data").mkdir()
            output_dir = root / "output"
            output_dir.mkdir()
            for name in ("processor.py", "train.csv", "test.csv"):
                (output_dir / name).write_text("x\n", encoding="utf-8")
            spec = INDUSTRY5_SPEC
            request = AgentRequest(
                dataset=RetrievedDataset(spec, root / "data", spec.title),
                output_dir=output_dir,
                system_prompt="system",
                task_prompt="task",
            )
            harness = OpencodeHarness(
                OpencodeSettings(stream_events=False, require_sandbox_preflight=False),
                client_factory=lambda **_k: SimpleNamespace(session=FakeSessionApi()),
            )
            model = ModelConfig("p", "m")
            first = harness.run(request, model)
            second = harness.resume(request, model, first, "Fix the NaN values")

            self.assertEqual(1, len(creates))
            self.assertEqual([("session-1", "task"), ("session-1", "Fix the NaN values")], chats)
            self.assertEqual("session-1", second.run_id)
            self.assertEqual("m2", second.message_id)

    def test_adapter_translates_neutral_request_and_model(self):
        created_clients = []
        artifact_dir = None

        class FakeSessionApi:
            def __init__(self):
                self.chat_calls = []

            def create(self):
                return SimpleNamespace(id="session-1")

            def chat(self, session_id, **kwargs):
                self.chat_calls.append((session_id, kwargs))
                for name in ("processor.py", "train.csv", "test.csv"):
                    (artifact_dir / name).write_text("generated\n", encoding="utf-8")
                return SimpleNamespace(id="message-1", **kwargs["extra_body"]["model"])

            def messages(self, _session_id):
                return []

        class FakeClient:
            def __init__(self):
                self.session = FakeSessionApi()

        def client_factory(**_kwargs):
            client = FakeClient()
            created_clients.append(client)
            return client

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            data_dir = root / "data"
            data_dir.mkdir()
            output_dir = root / "output"
            artifact_dir = output_dir
            spec = INDUSTRY5_SPEC
            request = AgentRequest(
                dataset=RetrievedDataset(spec, data_dir, spec.title),
                output_dir=output_dir,
                system_prompt="system",
                task_prompt="task",
            )
            model = ModelConfig(
                provider_id="provider-x",
                model_id="model-y",
                parameters={"temperature": 0, "model": {"modelID": "wrong"}},
            )
            harness = OpencodeHarness(
                OpencodeSettings(
                    stream_events=False,
                    require_sandbox_preflight=False,
                ),
                client_factory=client_factory,
            )

            result = harness.run(request, model)

            self.assertEqual("opencode", result.harness)
            self.assertEqual("session-1", result.run_id)
            self.assertEqual("message-1", result.message_id)
            session_id, chat = created_clients[0].session.chat_calls[0]
            self.assertEqual("session-1", session_id)
            self.assertEqual("provider-x", chat["provider_id"])
            self.assertEqual("model-y", chat["model_id"])
            self.assertEqual(
                {
                    "temperature": 0,
                    "model": {"providerID": "provider-x", "modelID": "model-y"},
                    "agent": "build",
                },
                chat["extra_body"],
            )
            self.assertTrue((output_dir / "agent_transcript.md").is_file())

    def test_adapter_continues_idle_session_until_outputs_exist(self):
        created_clients = []
        artifact_dir = None

        class FakeSessionApi:
            def __init__(self):
                self.chat_calls = []

            def create(self):
                return SimpleNamespace(id="session-continuation")

            def chat(self, session_id, **kwargs):
                self.chat_calls.append((session_id, kwargs))
                if len(self.chat_calls) == 2:
                    for name in ("processor.py", "train.csv", "test.csv"):
                        (artifact_dir / name).write_text(
                            "generated\n",
                            encoding="utf-8",
                        )
                return SimpleNamespace(id=f"message-{len(self.chat_calls)}", **kwargs["extra_body"]["model"])

            def messages(self, _session_id):
                return []

        class FakeClient:
            def __init__(self):
                self.session = FakeSessionApi()

        def client_factory(**_kwargs):
            client = FakeClient()
            created_clients.append(client)
            return client

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            data_dir = root / "data"
            data_dir.mkdir()
            artifact_dir = root / "output"
            spec = TCM_SPEC
            request = AgentRequest(
                dataset=RetrievedDataset(spec, data_dir, spec.title),
                output_dir=artifact_dir,
                system_prompt="system",
                task_prompt="initial task",
            )
            harness = OpencodeHarness(
                OpencodeSettings(
                    stream_events=False,
                    max_continuations=2,
                    max_provider_retries=0,
                    require_sandbox_preflight=False,
                ),
                client_factory=client_factory,
            )

            result = harness.run(request, ModelConfig("provider", "model"))

            calls = created_clients[0].session.chat_calls
            self.assertEqual(2, len(calls))
            continuation = calls[1][1]["parts"][0]["text"]
            self.assertIn("became idle before completing", continuation)
            self.assertIn("do not read complete raw tables", continuation)
            self.assertEqual("message-2", result.message_id)

    def test_adapter_stops_after_continuation_budget(self):
        created_clients = []

        class FakeSessionApi:
            def __init__(self):
                self.chat_calls = []

            def create(self):
                return SimpleNamespace(id="session-stuck")

            def chat(self, session_id, **kwargs):
                self.chat_calls.append((session_id, kwargs))
                return SimpleNamespace(id="incomplete", **kwargs["extra_body"]["model"])

            def messages(self, _session_id):
                return []

        class FakeClient:
            def __init__(self):
                self.session = FakeSessionApi()

        def client_factory(**_kwargs):
            client = FakeClient()
            created_clients.append(client)
            return client

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            data_dir = root / "data"
            data_dir.mkdir()
            output_dir = root / "output"
            spec = TCM_SPEC
            request = AgentRequest(
                dataset=RetrievedDataset(spec, data_dir, spec.title),
                output_dir=output_dir,
                system_prompt="system",
                task_prompt="task",
            )
            harness = OpencodeHarness(
                OpencodeSettings(
                    stream_events=False,
                    max_continuations=1,
                    max_provider_retries=0,
                    require_sandbox_preflight=False,
                ),
                client_factory=client_factory,
            )

            with self.assertRaisesRegex(
                ValueError,
                r"exhausted 1 continuation attempts",
            ):
                harness.run(request, ModelConfig("provider", "model"))

            self.assertEqual(2, len(created_clients[0].session.chat_calls))
            self.assertTrue(
                (output_dir / "agent_transcript.md").is_file()
            )

    def test_adapter_retries_no_provider_available(self):
        created_clients = []
        sleep_calls = []
        artifact_dir = None

        class FakeSessionApi:
            def __init__(self):
                self.chat_calls = []

            def create(self):
                return SimpleNamespace(id="session-retry")

            def chat(self, session_id, **kwargs):
                self.chat_calls.append((session_id, kwargs))
                if len(self.chat_calls) == 1:
                    return SimpleNamespace(id=None)
                for name in ("processor.py", "train.csv", "test.csv"):
                    (artifact_dir / name).write_text("generated\n", encoding="utf-8")
                return SimpleNamespace(id="retried-message", **kwargs["extra_body"]["model"])

            def messages(self, _session_id):
                error = (
                    SimpleNamespace(
                        data=SimpleNamespace(message="No provider available")
                    )
                    if len(self.chat_calls) == 1
                    else None
                )
                return [
                    SimpleNamespace(
                        info=SimpleNamespace(role="assistant", error=error)
                    )
                ]

        class FakeClient:
            def __init__(self):
                self.session = FakeSessionApi()

        def client_factory(**_kwargs):
            client = FakeClient()
            created_clients.append(client)
            return client

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            data_dir = root / "data"
            data_dir.mkdir()
            artifact_dir = root / "output"
            spec = TCM_SPEC
            request = AgentRequest(
                dataset=RetrievedDataset(spec, data_dir, spec.title),
                output_dir=artifact_dir,
                system_prompt="system",
                task_prompt="task",
            )
            harness = OpencodeHarness(
                OpencodeSettings(
                    stream_events=False,
                    max_continuations=0,
                    max_provider_retries=1,
                    retry_backoff_seconds=0.25,
                    require_sandbox_preflight=False,
                ),
                client_factory=client_factory,
                sleeper=sleep_calls.append,
            )

            result = harness.run(request, ModelConfig("provider", "model"))

            self.assertEqual(2, len(created_clients[0].session.chat_calls))
            self.assertEqual([0.25], sleep_calls)
            self.assertEqual("retried-message", result.message_id)

    def test_adapter_preflight_accepts_matching_writable_output_mount(self):
        artifact_dir = None
        data_root = None
        attestation_reads = []

        def read_attestation(url, _expected_output):
            attestation_reads.append(url)
            return {
                "example_key": "chemical-process-safety",
                "data_root": str(data_root),
                "output_dir": str(artifact_dir),
                "data_read_only": True,
                "output_writable": True,
            }

        class FakeSessionApi:
            def create(self):
                return SimpleNamespace(id="preflight-session")

            def chat(self, _session_id, **_kwargs):
                for name in ("processor.py", "train.csv", "test.csv"):
                    (artifact_dir / name).write_text("generated\n", encoding="utf-8")
                return SimpleNamespace(id="message", **_kwargs["extra_body"]["model"])

            def messages(self, _session_id):
                return []

        class FakeClient:
            def __init__(self):
                self.session = FakeSessionApi()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            data_root = root / "data" / "chemical-process-safety"
            data_dir = data_root / "downloaded-package"
            data_dir.mkdir(parents=True)
            artifact_dir = root / "output" / "chemical-process-safety"
            spec = CHEMICAL_SPEC
            request = AgentRequest(
                dataset=RetrievedDataset(spec, data_dir, spec.title),
                output_dir=artifact_dir,
                system_prompt="system",
                task_prompt="task",
            )
            harness = OpencodeHarness(
                OpencodeSettings(stream_events=False),
                client_factory=lambda **_kwargs: FakeClient(),
                attestation_reader=read_attestation,
            )

            result = harness.run(request, ModelConfig("provider", "model"))

            self.assertEqual("preflight-session", result.run_id)
            self.assertEqual(
                [
                    "http://127.0.0.1:54322/"
                    "agentic-data-engineer-sandbox.json"
                ],
                attestation_reads,
            )

    def test_adapter_preflight_rejects_container_for_another_example(self):
        marker = {}
        session_creates = []

        class FakeSessionApi:
            def create(self):
                session_creates.append(True)
                return SimpleNamespace(id="must-not-be-created")

        class FakeClient:
            def __init__(self):
                self.session = FakeSessionApi()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir).resolve()
            marker.update(
                {
                    "example_key": "machine-predictive-maintenance-classification",
                    "data_root": str(
                        root / "data" / "machine-predictive-maintenance-classification"
                    ),
                    "output_dir": str(
                        root / "output" / "machine-predictive-maintenance-classification"
                    ),
                    "data_read_only": True,
                    "output_writable": True,
                }
            )
            data_dir = root / "data" / "chemical-process-safety"
            data_dir.mkdir(parents=True)
            output_dir = root / "output" / "chemical-process-safety"
            spec = CHEMICAL_SPEC
            request = AgentRequest(
                dataset=RetrievedDataset(spec, data_dir, spec.title),
                output_dir=output_dir,
                system_prompt="system",
                task_prompt="task",
            )
            harness = OpencodeHarness(
                OpencodeSettings(stream_events=False),
                client_factory=lambda **_kwargs: FakeClient(),
                attestation_reader=lambda _url, _expected_output: marker,
            )

            with self.assertRaisesRegex(
                ValueError,
                r"container example is 'machine-predictive-maintenance-classification'.*"
                r"start chemical-process-safety",
            ):
                harness.run(request, ModelConfig("provider", "model"))

            self.assertEqual([], session_creates)


if __name__ == "__main__":
    unittest.main()

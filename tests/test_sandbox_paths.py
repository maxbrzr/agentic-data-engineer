import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agentic_data_engineer.agent.opencode_sandbox import read_sandbox_attestation
from agentic_data_engineer.sandbox_paths import is_sandbox_path, to_host, to_sandbox


class SandboxPathTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            run = root / "output" / "bearing" / "runs" / "r1"
            run.mkdir(parents=True)
            self.assertEqual("/workspace/output/bearing/runs/r1", to_sandbox(run, root))
            self.assertEqual(run, to_host("/workspace/output/bearing/runs/r1", root))
            self.assertTrue(is_sandbox_path("/workspace/data/x"))
            self.assertFalse(is_sandbox_path(str(run)))

    def test_attestation_with_container_paths_finds_the_host_probe(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            run = root / "output" / "bearing" / "runs" / "r1"
            run.mkdir(parents=True)
            token = "0123456789abcdef0123456789abcdef"
            probe = f".opencode-sandbox-live-probe-{token}"
            (run / probe).write_text(token)
            marker = {"output_dir": "/workspace/output/bearing/runs/r1",
                      "probe_name": probe, "probe_token": token}

            class Response:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return json.dumps(marker).encode()

            with mock.patch(
                "agentic_data_engineer.agent.opencode_sandbox.urlopen", return_value=Response()
            ):
                self.assertEqual(marker, read_sandbox_attestation("http://x", run))
                self.assertFalse((run / probe).exists())
                other = root / "output" / "bearing" / "runs" / "r2"
                other.mkdir()
                with self.assertRaisesRegex(ValueError, "does not contain"):
                    read_sandbox_attestation("http://x", other)


if __name__ == "__main__":
    unittest.main()

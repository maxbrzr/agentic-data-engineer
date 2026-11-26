"""Run a dataset folder the way dcat-ap-hub's Dataset.process() (and augment) would.

Usage: run_processor.py <dataset folder>

Imports <dataset folder>/processor.py and calls its module-level
``process(data_dir, output_dir)`` with output_dir = <dataset folder>/processed.
If the folder has augment.py, it then calls ``augment(output_dir)`` with the
folder on sys.path, so the vendored ade_augment library is the one imported.
"""

import importlib.util
import inspect
import sys
from pathlib import Path


def _function(script: Path, name: str):
    """Import a script by path and return its module-level function ``name`` (or None)."""
    spec = importlib.util.spec_from_file_location(script.stem, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, name, None)
    return function if inspect.isfunction(function) else None


def main(data_dir: Path) -> int:
    """Run ``process()`` and, if present, ``augment()`` on the dataset folder."""
    output_dir = data_dir / "processed"
    output_dir.mkdir(exist_ok=True)  # a mount point in the container
    process = _function(data_dir / "processor.py", "process")
    if process is None:
        print(f"{data_dir / 'processor.py'} defines no module-level process(data_dir, output_dir)", file=sys.stderr)
        return 2
    process(data_dir, output_dir)

    augment_script = data_dir / "augment.py"
    if augment_script.is_file():
        sys.path.insert(0, str(data_dir))
        augment = _function(augment_script, "augment")
        if augment is None:
            print(f"{augment_script} defines no module-level augment(split_dir)", file=sys.stderr)
            return 2
        augment(output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))

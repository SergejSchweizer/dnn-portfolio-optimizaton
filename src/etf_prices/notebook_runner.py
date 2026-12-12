"""Execute the integrated study notebook safely and publish only a clean successful run."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

from .eda_data import resolve_project_root

TEMP_PREFIX = ".etf_study.executing."


def _cleanup_stale(notebook_dir, temp_prefix=TEMP_PREFIX):
    for path in notebook_dir.glob(f"{temp_prefix}*.ipynb"):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _validate_executed(notebook):
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if not code_cells or any(cell.execution_count is None for cell in code_cells):
        raise RuntimeError("Notebook did not execute every code cell")
    outputs = [output for cell in code_cells for output in cell.get("outputs", [])]
    if any(output.output_type == "error" for output in outputs):
        raise RuntimeError("Executed notebook contains an error output")
    if not any(output.output_type == "display_data" and "image/png" in output.data for output in outputs):
        raise RuntimeError("Executed notebook has no saved plot images")
    if not any(output.output_type in ("display_data", "execute_result") and
               any("text/plain" in getattr(output, "data", {}) for _ in [0]) for output in outputs):
        raise RuntimeError("Executed notebook has no saved table or text outputs")


def publish_notebook(notebook_path, repo_root=None, timeout=600):
    notebook_path = Path(notebook_path).resolve()
    root = Path(repo_root or resolve_project_root(notebook_path.parent)).resolve()
    if not notebook_path.is_file():
        raise FileNotFoundError(notebook_path)
    notebook_dir = notebook_path.parent
    temp_prefix = f".{notebook_path.stem}.executing."
    _cleanup_stale(notebook_dir, temp_prefix)
    fd, temp_name = tempfile.mkstemp(prefix=temp_prefix, suffix=".ipynb", dir=notebook_dir)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        notebook = nbformat.read(notebook_path, as_version=4)
        saved_kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
        # A local kernel spec guarantees the executing kernel uses this locked environment.
        with tempfile.TemporaryDirectory(prefix="etf-eda-kernel-") as kernel_root:
            kernel_dir = Path(kernel_root) / "kernels" / "etf-eda"
            kernel_dir.mkdir(parents=True)
            (kernel_dir / "kernel.json").write_text(json.dumps({
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "ETF EDA (project environment)",
                "language": "python",
            }), encoding="utf-8")
            notebook.metadata["kernelspec"] = {"display_name": "ETF EDA (project environment)", "language": "python", "name": "etf-eda"}
            old_jupyter_path = os.environ.get("JUPYTER_PATH", "")
            os.environ["JUPYTER_PATH"] = kernel_root + (os.pathsep + old_jupyter_path if old_jupyter_path else "")
            old_pythonpath = os.environ.get("PYTHONPATH", "")
            os.environ["PYTHONPATH"] = str(root / "src") + (os.pathsep + old_pythonpath if old_pythonpath else "")
            old_cwd = Path.cwd()
            try:
                os.chdir(root)
                executor = ExecutePreprocessor(timeout=timeout, kernel_name="etf-eda", allow_errors=False)
                notebook, _ = executor.preprocess(notebook, {"metadata": {"path": str(root)}})
            finally:
                os.chdir(old_cwd)
                if old_jupyter_path:
                    os.environ["JUPYTER_PATH"] = old_jupyter_path
                else:
                    os.environ.pop("JUPYTER_PATH", None)
                if old_pythonpath:
                    os.environ["PYTHONPATH"] = old_pythonpath
                else:
                    os.environ.pop("PYTHONPATH", None)
        _validate_executed(notebook)
        # Do not publish a kernelspec that points into the temporary execution directory.
        notebook.metadata["kernelspec"] = saved_kernelspec
        nbformat.write(notebook, temp_path)
        with temp_path.open("rb") as saved:
            os.fsync(saved.fileno())
        os.replace(temp_path, notebook_path)
        return notebook_path
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description="Safely execute and publish a notebook")
    parser.add_argument("--notebook", default="notebooks/etf_study.ipynb", help="Notebook path relative to the project root")
    parser.add_argument("--timeout", type=int, default=600, help="Per-cell execution timeout in seconds")
    args = parser.parse_args(argv)
    root = resolve_project_root(Path(__file__).resolve().parents[2])
    path = (root / args.notebook).resolve()
    if root not in path.parents:
        parser.error("notebook path must remain inside the project root")
    publish_notebook(path, root, timeout=args.timeout)
    print(f"Executed notebook saved to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

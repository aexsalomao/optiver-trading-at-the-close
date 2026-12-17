"""Assemble the private notebook, without competition rows or cached predictions."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path("artifacts/submission")
COMPETITION = "optiver-trading-at-the-close"
FILES = (
    "baseline.cbm",
    "raw.cbm",
    "direct.cbm",
    "full.cbm",
    "tcn_2026.pt",
    "tcn_2027.pt",
    "tcn_2028.pt",
    "norm.bin",
    "eda.bin",
    "targets.bin",
    "index.bin",
)
MODEL = "optiver-75-25-fitted-parameters"
SCALE_ROOT = Path("artifacts/scaling")
SCALE_FILES = ("scaled.cbm", "tcn_2026.pt", "tcn_2027.pt", "tcn_2028.pt", "norm.npz")
SCALE_MODEL = "optiver-all-history-fitted-parameters"
RUNTIME = "optiver-api-python310"
# Kaggle's Optiver submission demo pins this CPython 3.10 image.
IMAGE = (
    "gcr.io/kaggle-images/python@sha256:"
    "e81148ce8405a2047cf7db685a7f46009dfb9e5f4d417458d75b7ea6d4d37671"
)
KERNEL = "optiver-catboost-tcn-75-25"


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=1), encoding="utf8")


def sources(predictor: str = "analysis.submission_predict") -> dict[str, str]:
    result = {}
    pending = [predictor, "analysis.submission_api", "optiver.__init__"]
    while pending:
        name = pending.pop()
        key = name.replace(".", "/") + ".py"
        if key in result:
            continue
        path = Path(key) if key.startswith("analysis/") else Path("src") / key
        source = path.read_text(encoding="utf8")
        # The local research environment is Python 3.12. Use equivalent type hints on 3.10.
        source = source.replace("type Setting = ", "Setting = ").replace(
            "from typing import NotRequired, TypedDict",
            "from typing_extensions import NotRequired, TypedDict",
        )
        ast.parse(source, filename=key, feature_version=(3, 10))
        result[key] = source
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(("analysis.", "optiver.")):
                    pending.append(node.module)
                if node.module == "analysis":
                    pending.extend("analysis." + a.name for a in node.names)
    result["analysis/__init__.py"] = ""
    return result


def bundle(username: str, scaled: bool = False) -> None:
    directory = SCALE_ROOT if scaled else ROOT
    root = directory / "model-upload"
    root.mkdir(exist_ok=True)
    write(
        root / "dataset-metadata.json",
        dict(
            title="Optiver all history fitted parameters"
            if scaled
            else "Optiver 75 25 fitted parameters",
            id=f"{username}/{SCALE_MODEL if scaled else MODEL}",
            licenses=[{"name": "other"}],
        ),
    )
    with ZipFile(root / "optiver_models.bin", "w", ZIP_DEFLATED, compresslevel=3) as pack:
        for file in SCALE_FILES if scaled else FILES:
            pack.write(directory / "bundle" / file, file)
    if set(p.name for p in root.iterdir()) != {"optiver_models.bin", "dataset-metadata.json"}:
        raise ValueError("Unexpected file in private model folder")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def notebook(username: str, scaled: bool = False) -> None:
    directory = SCALE_ROOT if scaled else ROOT
    path = directory / "notebook"
    path.mkdir(exist_ok=True)
    digests = {
        p.name: sha(p)
        for p in (
            directory / "model-upload" / "optiver_models.bin",
            ROOT / "compat-native" / "optiver_wheels.bin",
        )
    }
    predictor = "analysis.scale_predict" if scaled else "analysis.submission_predict"
    code = sources(predictor)
    print("Inference modules", sorted(code))
    setup = """import hashlib, os, sys, tempfile
from pathlib import Path
from zipfile import ZipFile

os.environ.update(POLARS_MAX_THREADS="2",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
root = Path("/kaggle/input")
work = tempfile.TemporaryDirectory()
base = Path(work.name)
for name, expected in digests.items():
    path = next(root.rglob(name))
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Private input checksum mismatch: " + name)
    if name == "optiver_models.bin":
        with ZipFile(path) as models:
            models.extractall(base / "bundle")
    else:
        with ZipFile(path) as libs:
            libs.extractall(base)
for key, source in modules.items():
    dest = base / key
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(source, encoding="utf8")
sys.path.insert(0,str(base))
sys.path.append(str(next(root.rglob("optiver2023")).parent))
print("Kaggle Python",sys.version,flush=True)
from threadpoolctl import threadpool_limits
from analysis.submission_api import run_auction
"""
    setup += f"from {predictor} import Predictor\n"
    run = """with threadpool_limits(limits=1):
    train = next(root.rglob("optiver2023")).parent / "train.csv"
    predict = Predictor(base / "bundle", train)
    print("Loaded 75% full CatBoost + 25% independent TCN",flush=True)
    run_auction(predict)
work.cleanup()
"""
    if scaled:
        run = """with threadpool_limits(limits=1):
    predict = Predictor(base / "bundle")
    print("Loaded all-history CatBoost and three TCN seeds",flush=True)
    run_auction(predict)
work.cleanup()
"""
    desc = """# Optiver · 75% CatBoost and 25% temporal convolution
Private offline inference. The network averages three training seeds. Center within the visible
stock basket. Each time step uses the current auction prefix, previous dates and any released
outcomes. The official API runs in Kaggle's original CPython 3.10 image and writes submission.csv.
"""
    if scaled:
        desc = """# Optiver · All-history 75% CatBoost and 25% temporal convolution
Fit on every finite training target. Each update uses only the visible auction prefix.
Average three TCN seeds and center the blend on the observed index basket.
The official Python 3.10 API writes the predictions.
"""
    cells = [dict(cell_type="markdown", metadata={}, source=desc.splitlines(keepends=True))]
    for s in ("digests = " + repr(digests) + "\nmodules = " + repr(code) + "\n", setup, run):
        compile(s, "ensemble.ipynb", "exec")
        cells.append(
            dict(
                cell_type="code",
                metadata={},
                execution_count=None,
                outputs=[],
                source=s.splitlines(keepends=True),
            )
        )
    write(
        path / "ensemble.ipynb",
        dict(
            cells=cells,
            metadata=dict(
                kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                language_info=dict(name="python"),
            ),
            nbformat=4,
            nbformat_minor=4,
        ),
    )
    write(
        path / "kernel-metadata.json",
        dict(
            id=f"{username}/{KERNEL}",
            title="Optiver CatBoost TCN 75 25",
            code_file="ensemble.ipynb",
            language="python",
            kernel_type="notebook",
            docker_image=IMAGE,
            docker_image_pinning_type="original",
            is_private=True,
            enable_gpu=False,
            enable_internet=False,
            dataset_sources=[
                f"{username}/{RUNTIME}",
                f"{username}/{SCALE_MODEL if scaled else MODEL}",
            ],
            competition_sources=[COMPETITION],
            kernel_sources=[],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("username")
    parser.add_argument("--bundle", action="store_true")
    parser.add_argument("--scaled", action="store_true")
    args = parser.parse_args()
    if args.bundle:
        bundle(args.username, args.scaled)
    notebook(args.username, args.scaled)

"""Package offline inference dependencies for the original Kaggle Python 3.10 image."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from analysis.submission_package import ROOT, RUNTIME, write


def build_runtime(username: str, root: Path = ROOT) -> None:
    wheels = sorted((root / "native-wheels").glob("*.whl"))
    required = {"polars", "polars_runtime_32", "lightgbm"}
    if {w.name.partition("-")[0] for w in wheels} != required or len(wheels) != len(required):
        raise ValueError("Unexpected Linux runtime wheels")
    dest = root / "compat-native"
    dest.mkdir(exist_ok=True)
    write(
        dest / "dataset-metadata.json",
        dict(
            id=f"{username}/{RUNTIME}", title="Optiver API Python310", licenses=[{"name": "other"}]
        ),
    )
    with ZipFile(dest / "optiver_wheels.bin", "w", ZIP_DEFLATED, compresslevel=2) as out:
        for wheel in wheels:
            with ZipFile(wheel) as archive:
                for item in archive.namelist():
                    if "tests/" not in item and not item.endswith("/"):
                        out.writestr(item, archive.read(item))
    if {p.name for p in dest.iterdir()} != {"optiver_wheels.bin", "dataset-metadata.json"}:
        raise ValueError("Unexpected file in runtime upload folder")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("username")
    build_runtime(parser.parse_args().username)

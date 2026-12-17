"""Generate a private, offline Kaggle GPU job with only Python source as input."""

import argparse

from analysis.submission_package import COMPETITION, SCALE_ROOT, sources, write

ID = "optiver-expanding-ensemble-study"
RUN = """
import os, subprocess, sys, tempfile
from pathlib import Path
output=Path.cwd()/"scaling.zip"
raw=next(Path("/kaggle/input").rglob("train.csv"))
os.environ.update(POLARS_MAX_THREADS="3",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
devices=subprocess.check_output(["nvidia-smi","--query-gpu=index","--format=csv,noheader"],text=True).splitlines()
print("GPU count",len(devices),flush=True)
with tempfile.TemporaryDirectory() as folder:
    for name,src in modules.items():
        path=Path(folder)/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(src,encoding="utf8")
    cmd=[sys.executable,"-u","-m","analysis.scale_job"]
    subprocess.run(cmd+["prepare","--path",str(raw)],cwd=folder,check=True)
    try:
        jobs=[]
        for i,model in enumerate(["tree7","tcn"]):
            if i>=len(devices):
                jobs[-1].wait()
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=devices[i%len(devices)])
            jobs.append(subprocess.Popen(cmd+[model],env=env,cwd=folder))
        status=[p.wait() for p in jobs]
        print("exit codes",status,flush=True)
    finally:
        subprocess.run(cmd+["export","--path",str(output)],cwd=folder,check=True)
"""


def generate(owner):
    path = SCALE_ROOT / "training"
    path.mkdir(parents=True, exist_ok=True)
    modules = sources("analysis.scale_job")
    write(
        path / "kernel-metadata.json",
        dict(
            id=f"{owner}/{ID}",
            title="Optiver Expanding Ensemble Study",
            code_file="train.py",
            language="python",
            kernel_type="script",
            is_private=True,
            enable_gpu=True,
            enable_internet=False,
            competition_sources=[COMPETITION],
            dataset_sources=[],
            kernel_sources=[],
        ),
    )
    code = f"modules={modules!r}\n" + RUN
    compile(code, "train.py", "exec")
    (path / "train.py").write_text(code, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("owner")
    generate(parser.parse_args().owner)

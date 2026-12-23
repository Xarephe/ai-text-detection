"""Build notebooks/ruroberta_seeds_kaggle.ipynb: two more ruRoBERTa-large runs (seeds 2 and 3), one per GPU."""
import json
from pathlib import Path


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


TRAIN = '''import os, subprocess, torch
n = torch.cuda.device_count()
print("GPUs:", n)
assert n > 0, "Turn the GPU on"
# quick check of the whole pipeline; it also downloads the model once for both runs
subprocess.run("python -u src/train.py --name smoke --limit 600 --epochs 1", shell=True, check=True)
subprocess.run("rm -rf results/smoke* models/smoke submission_smoke.csv", shell=True, check=True)

def start(seed, gpu):
    cmd = f"python -u src/train.py --name ruroberta_s{seed} --epochs 2 --seed {seed} 2>&1 | tee log_s{seed}.txt"
    return subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})

if n > 1:
    runs = [start(seed, gpu) for gpu, seed in enumerate((2, 3))]
    codes = [r.wait() for r in runs]
else:
    codes = [start(seed, 0).wait() for seed in (2, 3)]
print("exit codes", codes)
subprocess.run("rm -rf models", shell=True, check=True)
assert codes == [0, 0]'''

cells = [code("!nvidia-smi -L\n!mkdir -p src")]
cells += [code(f"%%writefile src/{name}\n" + Path("src", name).read_text()) for name in ("common.py", "train.py")]
cells += [code(TRAIN), code("!zip -q -j seeds.zip results/* && ls -l && cat results/*.json")]
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}
Path("notebooks/ruroberta_seeds_kaggle.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))

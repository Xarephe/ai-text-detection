"""Build notebooks/xlmr_colab.ipynb: trains only XLM-R and downloads its predictions."""
import json
from pathlib import Path


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


cells = [code("!nvidia-smi -L\n!mkdir -p src data && unzip -o -q ruatd-2022-bi.zip -d data && ls -lh data")]
cells += [code(f"%%writefile src/{name}\n" + Path("src", name).read_text()) for name in ("common.py", "train.py")]
cells.append(code("!python -u src/train.py --name xlmr --model xlm-roberta-base --lr 2e-5 --epochs 2"))
cells.append(code("!zip -q -j xlmr.zip results/xlmr.*\nfrom google.colab import files\nfiles.download('xlmr.zip')"))
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
Path("notebooks/xlmr_colab.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))

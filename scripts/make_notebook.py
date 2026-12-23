"""Build a self-contained Kaggle notebook from the files in src/."""
from pathlib import Path

import nbformat as nbf

root = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def run(command):
    # check=True stops the whole run on the first error instead of wasting GPU time
    return code(f"import subprocess\nsubprocess.run({command!r}, shell=True, check=True)")


cells = [md("# Человек или нейросеть? (RuATD 2022)\nData: ruatd-2022-bi. Accelerator: GPU. Internet: on."),
         code("!nvidia-smi -L\n!mkdir -p src")]
for name in ["common.py", "baseline.py", "train.py", "ensemble.py", "predict.py"]:
    cells.append(code(f"%%writefile src/{name}\n" + (root / "src" / name).read_text()))
cells += [
    run("python src/train.py --name smoke --limit 600 --epochs 1 && rm -rf results/smoke* models/smoke submission_smoke.csv"),
    run("python src/baseline.py"),
    run("python src/train.py --name ruroberta"),
    run("python src/train.py --name xlmr --model xlm-roberta-base --lr 2e-5"),
    run("python src/train.py --name rubert --model DeepPavlov/rubert-base-cased --lr 2e-5"),
    run("python src/ensemble.py"),
]
meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
nbf.write(nbf.v4.new_notebook(cells=cells, metadata=meta),
          root / "notebooks" / "ruatd_kaggle.ipynb")


def download(name):
    return code(f"from google.colab import files; files.download('submission_{name}.csv')")


colab = [md("# Человек или нейросеть? (RuATD 2022, Colab)\n"
            "Загрузите архив соревнования (целиком или частями `part_*`) в панель «Файлы», затем запустите всё."),
         code("!nvidia-smi -L\n![ -f ruatd-2022-bi.zip ] || cat part_* > ruatd-2022-bi.zip\n"
              "!mkdir -p src data && unzip -o -q ruatd-2022-bi.zip -d data && ls -lh data")]
colab += cells[2:7]  # the same source files
colab += [
    code("!python -u src/train.py --name smoke --limit 600 --epochs 1 && rm -rf results/smoke* models/smoke submission_smoke.csv"),
    code("!python -u src/baseline.py"),
    code("!python -u src/train.py --name ruroberta --epochs 2"),
    download("ruroberta"),
    code("!python -u src/train.py --name rubert --model DeepPavlov/rubert-base-cased --lr 2e-5 --epochs 2"),
    code("!python -u src/ensemble.py"),
    download("ensemble"),
    code("!zip -qr results.zip results\nfrom google.colab import files; files.download('results.zip')"),
]
nbf.write(nbf.v4.new_notebook(cells=colab, metadata={"accelerator": "GPU"}),
          root / "notebooks" / "ruatd_colab.ipynb")

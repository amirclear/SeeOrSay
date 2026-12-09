"""Generate the four thin Kaggle notebooks in notebooks/. All logic lives in src/ and scripts/.
    python tools/make_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SETUP = [
    ("md", "### Setup (Kaggle: GPU T4 x1, Internet on)\n"
           "Put the repo on GitHub and set `REPO`, or upload it as a Kaggle dataset and `cd` into it. "
           "Kaggle deletes `/kaggle/working` between sessions: after each session save `results/` "
           "(*Save Version* -> output, or add it as a dataset) and copy it back here before resuming; "
           "scoring skips everything already cached."),
    ("code", "REPO = 'https://github.com/amirclear/SeeOrSay.git'\n"
             "import os\n"
             "if not os.path.exists('/kaggle/working/project'):\n"
             "    !git clone -q $REPO /kaggle/working/project\n"
             "%cd /kaggle/working/project\n"
             "!pip install -q -U 'transformers>=4.57' accelerate peft pyyaml\n"
             "!pip install -q -e .\n"
             "!python -m pytest -q tests"),
    ("code", "import torch, transformers; print(torch.__version__, transformers.__version__, "
             "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"),
]

NOTEBOOKS = {
    "01_data_and_baseline.ipynb": SETUP + [
        ("md", "## Data\nPOPE + RePOPE annotations, the 500 POPE images, COCO annotations, then the "
               "validation / LoRA splits (train2014, disjoint from POPE)."),
        ("code", "!python scripts/download_data.py --coco-ann\n!python scripts/build_splits.py\n"
                 "!python scripts/download_data.py --train-images"),
        ("md", "## Smoke test (a few items) - check `yes/no mass` is close to 1"),
        ("code", "!python scripts/score.py --model qwen3vl-2b --run-tag smoke --split test --prompts plain "
                 "--views clean --no-vcd --limit 40"),
        ("md", "## E1 - baseline, 2B and 4B, clean images"),
        ("code", "!python scripts/score.py --model qwen3vl-2b --split val --prompts plain --views clean\n"
                 "!python scripts/score.py --model qwen3vl-2b --split test --prompts plain --views clean\n"
                 "!python scripts/score.py --model qwen3vl-4b --split test --prompts plain --views clean "
                 "--no-vcd --batch-size 4"),
        ("code", "!python scripts/analyze.py --exp e1 --run-tags qwen3vl-2b qwen3vl-4b\n"
                 "import pandas as pd; pd.read_csv('results/tables/e1_baseline.csv')"),
    ],
    "02_methods_and_calibration.ipynb": SETUP + [
        ("md", "## E2 / E3 - prompting, VCD, threshold control on clean images\n"
               "Validation scores for every prompt are needed to tune tau and the VCD alpha."),
        ("code", "!python scripts/score.py --model qwen3vl-2b --split val --prompts plain conservative two_stage "
                 "--views clean\n"
                 "!python scripts/score.py --model qwen3vl-2b --split test --prompts plain conservative two_stage "
                 "--views clean"),
        ("code", "!python scripts/analyze.py --exp e2 e3\n"
                 "import pandas as pd\n"
                 "e3 = pd.read_csv('results/tables/e3_calibration_vs_grounding.csv')\n"
                 "e3[(e3.source=='pope')&(e3.subset=='adversarial')]"),
        ("md", "Read E3 as: **d_auroc** with a CI excluding 0 means the method changed how well the model "
               "separates present from absent objects; a gain in **d_f1** with d_auroc ~ 0 means it only "
               "moved the yes/no threshold. Compare every method against `threshold_ctrl`."),
    ],
    "03_robustness.ipynb": SETUP + [
        ("md", "## E4 - 5 corruptions x 5 severities\nSplit the grid across sessions if needed; "
               "each (prompt, view) file is cached."),
        ("code", "VIEWS = 'gaussian_blur@1 gaussian_blur@2 gaussian_blur@3 gaussian_blur@4 gaussian_blur@5 "
                 "gaussian_noise@1 gaussian_noise@2 gaussian_noise@3 gaussian_noise@4 gaussian_noise@5'\n"
                 "!python scripts/score.py --model qwen3vl-2b --split test --prompts plain conservative "
                 "--views $VIEWS"),
        ("code", "VIEWS = 'jpeg@1 jpeg@2 jpeg@3 jpeg@4 jpeg@5 occlusion@1 occlusion@2 occlusion@3 occlusion@4 "
                 "occlusion@5 brightness@1 brightness@2 brightness@3 brightness@4 brightness@5'\n"
                 "!python scripts/score.py --model qwen3vl-2b --split test --prompts plain conservative "
                 "--views $VIEWS"),
        ("code", "!python scripts/score.py --model qwen3vl-2b --split test --prompts two_stage --views config"),
        ("code", "!python scripts/analyze.py --exp e4 --no-ci\n"
                 "from IPython.display import Image, display\n"
                 "for m in ['f1', 'auroc', 'yes_ratio']: display(Image(f'results/figures/e4_{m}_pope.png'))"),
    ],
    "04_lora_and_error_analysis.ipynb": SETUP + [
        ("md", "## LoRA (3 seeds) - on a T4 the 2B model fits with batch 4 + gradient checkpointing.\n"
               "First confirm the target regexes match the model's layers."),
        ("code", "!python scripts/inspect_modules.py --model Qwen/Qwen3-VL-2B-Instruct"),
        ("code", "SEED = 0  # run 0, 1, 2 (one per session if needed)\n"
                 "TAG = f'qwen3vl-2b-lora-llm-s{SEED}'\n"
                 "!python scripts/train_lora.py --model qwen3vl-2b --target llm --seed $SEED\n"
                 "!python scripts/score.py --model qwen3vl-2b --adapter checkpoints/lora/$TAG --run-tag $TAG "
                 "--split test --prompts plain --views config --no-vcd"),
        ("md", "## E6 (optional) - LoRA on LLM + visual projector"),
        ("code", "!python scripts/train_lora.py --model qwen3vl-2b --target llm+projector --seed 0\n"
                 "!python scripts/score.py --model qwen3vl-2b --adapter checkpoints/lora/qwen3vl-2b-lora-llm-projector-s0 "
                 "--run-tag qwen3vl-2b-lora-llm-projector-s0 --split test --prompts plain --views clean --no-vcd"),
        ("md", "## All tables + E5 error analysis"),
        ("code", "!python scripts/analyze.py --exp e2 e3 e4\n"
                 "!python scripts/error_analysis.py --method baseline --view clean --n-sample 40\n"
                 "!python scripts/error_analysis.py --method lora_llm_s0 --view clean --n-sample 40"),
    ],
}


def cell(kind, src):
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


out = ROOT / "notebooks"
out.mkdir(exist_ok=True)
for name, cells in NOTEBOOKS.items():
    nb = {"cells": [cell(k, s) for k, s in cells], "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "accelerator": "GPU"}}
    (out / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out / name)

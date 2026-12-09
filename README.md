# SeeOrSay

**Calibration or grounding? Evaluating object-hallucination mitigations in Qwen3-VL under image corruption.**

Vision-language models sometimes say an object is in the image when it is not. Many fixes for this
have been proposed (prompting, contrastive decoding, fine-tuning), and most of them are judged by
F1 or accuracy on POPE with clean images. Those numbers depend on where the yes/no threshold sits,
so a model that simply says "no" more often can look better without seeing any better.

This repository tests prompting, VCD and LoRA on Qwen3-VL and asks two questions:

1. Does a method improve how well the model separates present from absent objects, or does it only
   move the decision threshold?
2. Does the improvement hold when the image is blurred, noisy, compressed, occluded or too bright?

## Idea

For a question like *"Is there a vase in the image?"* no text is generated. We take the logits of
the first answer token and use the margin

$$\Delta = \log\sum_{\text{Yes variants}} e^{\ell} \;-\; \log\sum_{\text{No variants}} e^{\ell}$$

and answer "yes" when $\Delta > \tau$. Accuracy and F1 change with $\tau$; the AUROC of $\Delta$
does not. If a method raises F1 but leaves AUROC unchanged, it has recalibrated the model rather
than improved its grounding.

![Moving the threshold changes accuracy and the yes-ratio but not AUROC; separating the classes raises AUROC](assets/calibration_vs_grounding.png)

*Illustration with synthetic scores. (b) uses the same scores as (a) with a different threshold:
accuracy goes up, AUROC stays at 0.78. Only (c), where the two classes are actually pulled apart,
raises AUROC.*

Every method is therefore compared with a **threshold control**: the unchanged baseline with
$\tau$ tuned on a validation set. A method that does not beat this control has not shown that it
reduces hallucination.

## Pipeline

![Pipeline](assets/pipeline.png)

The model runs once per (model, prompt, image view), and the margins are cached on disk. The
threshold control, VCD with any $\alpha$, all metrics and the significance tests are then computed
from the cache on CPU. $\tau$ and $\alpha$ are always chosen on a validation split built from COCO
train2014. POPE's test images come from val2014, and LoRA is trained on a separate set of train2014
images, so the three sets share no images.

## Corruptions

Each method is evaluated on clean images and on five corruptions at five severities. The
parameters follow ImageNet-C. All noise is seeded per image, so every run sees the same pixels.

![One POPE image under the five corruptions at five severities](assets/corruption_grid.jpg)

*COCO val2014 image 233426, one of the 500 POPE images. Regenerate with
`python tools/make_readme_figures.py`.*

## Methods

| Method | Description |
|---|---|
| `baseline` | plain prompt, $\tau = 0$ |
| `threshold_ctrl` | baseline with $\tau$ tuned on validation for a 50% yes-ratio |
| `conservative` | prompt asks the model to answer "Yes" only if it clearly sees the object |
| `two_stage` | the model first writes a short caption, then answers |
| `vcd` | $(1+\alpha)\,\Delta(x) - \alpha\,\Delta(x')$, with $x'$ the image after diffusion noise (step 500 of 1000) |
| `lora_llm_s{0,1,2}` | LoRA (r = 16) on the language model, three seeds |
| `lora_llm-projector` | LoRA on the language model and the visual merger |
| `*+tau` | each method again with its own tuned threshold |

## Experiments

| | Question | Output in `results/tables/` |
|---|---|---|
| E1 | Baseline 2B and 4B on POPE and RePOPE, all three subsets | `e1_baseline.csv` |
| E2 | All methods on clean images: F1, yes-ratio, AUROC with bootstrap CIs | `e2_methods_clean.csv` |
| E3 | Each method against the baseline and the threshold control (paired bootstrap, McNemar) | `e3_calibration_vs_grounding.csv` |
| E4 | All methods under 25 corrupted views; relative drop in F1 and AUROC | `e4_robustness.csv` + plots |
| E5 | Error analysis: small objects, co-occurring and frequent negatives, RePOPE label changes | `e5_*.csv` |
| E6 | Model size (2B vs 4B) and LoRA on the LLM only vs LLM + projector | |

Hypotheses going in: (H1) most of the gain from prompting, and possibly from VCD, is explained by
the threshold control; (H2) LoRA may also raise AUROC; (H3) under strong corruption the yes-ratio
rises and methods tuned on clean images lose more. If these turn out wrong, that is reported too.

## Status

No results yet. The code, tests and data loaders are done; experiments are running.

- [x] Scoring, metrics, corruptions and LoRA training implemented, 17 unit tests passing
- [x] POPE and RePOPE loaders checked against the released files (9,000 / 8,185 questions, 500 images)
- [ ] E1 baseline
- [ ] E2 and E3
- [ ] E4 robustness
- [ ] E5, E6 and write-up

## Usage

```bash
git clone https://github.com/amirclear/SeeOrSay.git
cd SeeOrSay
pip install -r requirements.txt && pip install -e .
python -m pytest -q tests                      # CPU only, no downloads

python scripts/download_data.py --coco-ann     # POPE + RePOPE, the 500 POPE images, COCO annotations
python scripts/build_splits.py                 # validation and LoRA splits from train2014
python scripts/download_data.py --train-images

# quick check on 40 questions: the yes/no probability mass should be close to 1
python scripts/score.py --model qwen3vl-2b --run-tag smoke --split test --prompts plain \
    --views clean --no-vcd --limit 40

python scripts/score.py --model qwen3vl-2b --split val  --prompts plain conservative two_stage
python scripts/score.py --model qwen3vl-2b --split test --prompts plain --views clean
python scripts/analyze.py --exp e1 --run-tags qwen3vl-2b
```

`scripts/reproduce.sh` runs everything, and each step picks up where it stopped. On Kaggle, run the
notebooks in `notebooks/` in order. A T4 has no bf16, so models load in fp16 there, and LoRA trains
with fp16 autocast and gradient scaling. The 8B model fits on a T4 with `--load-in-4bit`.

## Layout

```text
configs/experiments.yaml   views, prompts, methods and LoRA settings
src/hallu/
  data.py          POPE/RePOPE loading, POPE-style questions for COCO train2014
  corruptions.py   corruptions and VCD noise
  prompts.py       prompt templates (fixed; add a new name instead of editing one)
  model.py         Qwen3-VL wrapper returning the Yes/No margin
  runner.py        resumable score cache: results/scores/<run>/<split>/<prompt>/<view>.csv
  metrics.py       accuracy, F1, yes-ratio, AUROC, threshold tuning, bootstrap, McNemar
  analysis.py      decision rules on top of cached scores, E1-E4 tables
  lora.py          LoRA training on the first answer token
scripts/           download, splits, scoring, training, analysis, error analysis
notebooks/         Kaggle notebooks (generated by tools/make_notebooks.py)
tests/             unit tests
```

## Notes

- **RePOPE** drops 815 ambiguous questions and is not balanced (about 42-44% "yes"), so a 50%
  yes-ratio threshold is not neutral on it. Scores are keyed by (image, question), so one forward
  pass serves both label sets and all three subsets.
- **VCD** with only two candidate tokens does not need the adaptive plausibility constraint, so it is
  left out. The noise is added in pixel space rather than to the normalised tensor.
- Under corruption, $\tau$ and $\alpha$ keep their clean-validation values, as they would in practice.
- **Occlusion** can hide the object being asked about; those cases show up in the E5 error analysis
  instead of being relabelled.
- Bootstrap CIs resample whole images, since questions about the same image are not independent.
- Each scoring run saves `run_info.json` with library versions, GPU and the Yes/No token ids.

## Limitations

Yes/no questions measure one kind of hallucination; the conclusions do not carry over to free-form
captions without a caption-level metric such as CHAIR. COCO labels are noisy, which is why RePOPE is
reported alongside POPE. Small models may behave differently from large ones.

## References

- Li et al., *Evaluating Object Hallucination in Large Vision-Language Models* (POPE), EMNLP 2023. [arXiv:2305.10355](https://arxiv.org/abs/2305.10355)
- Neuhaus & Hein, *RePOPE: Impact of Annotation Errors on the POPE Benchmark*, 2025. [arXiv:2504.15707](https://arxiv.org/abs/2504.15707)
- Leng et al., *Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding*, CVPR 2024. [arXiv:2311.16922](https://arxiv.org/abs/2311.16922)
- Hendrycks & Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019. [arXiv:1903.12261](https://arxiv.org/abs/1903.12261)
- Qwen3-VL: [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

## Citation

```bibtex
@misc{seeorsay2026,
  title        = {SeeOrSay: Calibration or Grounding? Evaluating Object-Hallucination
                  Mitigations in Qwen3-VL under Image Corruption},
  author       = {amirclear},
  year         = {2026},
  howpublished = {\url{https://github.com/amirclear/SeeOrSay}}
}
```

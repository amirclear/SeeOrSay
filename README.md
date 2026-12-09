<p align="center">
  <img src="assets/banner.svg" alt="SeeOrSay — Calibration or Grounding? Do object-hallucination fixes make Qwen3-VL see better, or only say no more often?" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Transformers" src="https://img.shields.io/badge/transformers-%E2%89%A54.57-FFD21E?logo=huggingface&logoColor=black">
  <img alt="Model" src="https://img.shields.io/badge/model-Qwen3--VL%202B%20%7C%204B-6a4ce2">
  <img alt="Benchmarks" src="https://img.shields.io/badge/benchmarks-POPE%20%7C%20RePOPE-00b894">
  <img alt="GPU" src="https://img.shields.io/badge/runs%20on-Kaggle%20T4-20BEFF?logo=kaggle&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-17%20passing-2ea44f">
</p>

<p align="center">
  <a href="#-the-question">The question</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-stress-test-25-corrupted-views">Corruptions</a> ·
  <a href="#-experiments">Experiments</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-citation">Citation</a>
</p>

---

> **TL;DR** — **SeeOrSay** asks a simple question. Many methods claim to reduce object hallucination in vision-language models because
> they raise F1 on POPE. But F1 depends on where the yes/no threshold sits. This project uses
> **Qwen3-VL** to separate two effects: a model that **sees better** (higher AUROC of the
> Yes/No logit margin) and a model that only **answers "no" more often** (same AUROC, shifted
> threshold). It also checks whether each gain **survives blur, noise, JPEG, occlusion and
> brightness shifts**.

## 🎯 The question

Vision-language models sometimes say *"yes, there is a motorcycle"* when there is none. Prompting
tricks, contrastive decoding and fine-tuning all report fewer of these errors, usually as one F1
number on clean images.

A model that is biased towards "yes" can raise its F1 or accuracy simply by moving its decision
threshold, without telling present objects from absent ones any better:

<p align="center">
  <img src="assets/calibration_vs_grounding.png" alt="Three histograms of the Yes/No logit margin. Moving the threshold changes Yes-ratio and accuracy but leaves AUROC at 0.779; separating the two classes raises AUROC to 0.971." width="100%">
</p>

| What changed | Accuracy / F1 | Yes-ratio | **AUROC** | Verdict |
|---|:-:|:-:|:-:|---|
| Threshold moved | can go up | → 50 % | **unchanged** | calibration |
| Present vs absent separated | up | any | **up** | grounding ✅ |

So every method is compared against a **threshold-shift control**: the unchanged baseline, with
its threshold tuned on held-out data. A method that cannot beat this control has not shown that it
reduces hallucination.

## ⚙️ How it works

<p align="center">
  <img src="assets/pipeline.svg" alt="Pipeline: image view and POPE question go through Qwen3-VL once to produce the Yes/No logit margin, which is cached; decision rules and metrics are computed from the cache on CPU." width="100%">
</p>

1. **No text generation for yes/no questions.** One forward pass gives the first-token margin
   `Δ = logsumexp(logit[Yes-variants]) − logsumexp(logit[No-variants])`; the answer is "yes" iff `Δ > τ`.
2. **Score once, analyse forever.** Margins are cached per *(model, prompt, image view)*. The
   threshold control, VCD at any α, all metrics, bootstrap CIs and McNemar tests are computed
   from the cache on CPU in seconds.
3. **No test-set tuning.** τ and α are chosen on a validation split built from COCO
   *train2014* images. POPE's test images come from *val2014*, and the LoRA training images are a
   separate train2014 pool, so the three sets share no images.

## 🌪 Stress test: 25 corrupted views

Every method is evaluated on the clean image, on 5 corruptions × 5 severities (ImageNet-C
parameters), and, for VCD, on a diffusion-noised contrast view. Every view is seeded per image,
so all runs see identical pixels.

<p align="center">
  <img src="assets/corruption_grid.jpg" alt="A POPE image of flowers in vases under Gaussian blur, Gaussian noise, JPEG compression, occlusion and brightness at five severities, plus the VCD diffusion-noise view." width="100%">
</p>

<sub>Image: COCO val2014 #233426, one of the 500 POPE images (POPE objects: vase, potted plant,
dining table). Regenerate with <code>python tools/make_readme_figures.py</code>.</sub>

## 🧪 Experiments

| ID | Question | Output |
|:-:|---|---|
| **E1** | How does the baseline Qwen3-VL-2B / 4B do on POPE vs RePOPE, across the random / popular / adversarial subsets? | `results/tables/e1_baseline.csv` |
| **E2** | How do the methods compare on clean images (F1, Yes-ratio, AUROC, each with 95 % image-level bootstrap CIs)? | `e2_methods_clean.csv` |
| **E3** | Does each method beat the **threshold control**? ΔAUROC and ΔF1 with paired bootstrap, plus an exact McNemar test | `e3_calibration_vs_grounding.csv` |
| **E4** | Which gains survive corruption? F1, AUROC and Yes-ratio at each severity, plus relative drop | `e4_robustness.csv`, `figures/e4_*.png` |
| **E5** | Where do errors come from? Small objects, co-occurring and frequent negatives, RePOPE label flips, plus 40 errors for manual review | `e5_*.csv` |
| **E6** | What changes with scale (2B vs 4B) and with LoRA on the LLM only vs LLM + visual projector? | via `--target llm+projector` |

<details>
<summary><b>Methods compared</b></summary>

| Family | Method | How |
|---|---|---|
| — | `baseline` | plain prompt, τ = 0 |
| control | `threshold_ctrl` | baseline with τ tuned on validation to give 50 % "yes" |
| prompting | `conservative` | "Answer *Yes* only if you can clearly see the object…" |
| prompting | `two_stage` | the model writes a short caption, then answers |
| decoding | `vcd` | `Δ_vcd = (1+α)·Δ(x) − α·Δ(x′)`, where x′ is x with forward-diffusion noise (t = 500/1000) |
| fine-tuning | `lora_llm_s{0,1,2}` | LoRA r = 16 on LLM attention + MLP layers, 3 seeds, first-token cross-entropy |
| fine-tuning | `lora_llm-projector` | LoRA on the LLM and the visual merger (E6) |
| E3 | `*+tau` | each method again, with its own validation-tuned threshold |

</details>

<details>
<summary><b>Hypotheses</b> (to be tested, not results)</summary>

- **H1** — The threshold control explains most of the gain from prompting, and perhaps from VCD:
  AUROC stays about the same.
- **H2** — LoRA may also raise AUROC, because it changes the model and not just the decision rule.
- **H3** — Under heavy corruption the Yes-ratio rises, and methods tuned on clean images drop more.

If a hypothesis is rejected, that is a finding and will be reported as such.

</details>

## 🚀 Quick start

```bash
git clone https://github.com/amirclear/SeeOrSay.git
cd SeeOrSay
pip install -r requirements.txt && pip install -e .
python -m pytest -q tests                         # 17 CPU tests, no model or download needed

python scripts/download_data.py --coco-ann        # POPE + RePOPE, 500 POPE images, COCO annotations
python scripts/build_splits.py                    # validation + LoRA splits from train2014
python scripts/download_data.py --train-images

# smoke test: "yes/no mass" should be close to 1
python scripts/score.py --model qwen3vl-2b --run-tag smoke --split test --prompts plain \
    --views clean --no-vcd --limit 40

# E1
python scripts/score.py --model qwen3vl-2b --split val  --prompts plain conservative two_stage
python scripts/score.py --model qwen3vl-2b --split test --prompts plain --views clean
python scripts/analyze.py --exp e1 --run-tags qwen3vl-2b
```

The full pipeline is in [`scripts/reproduce.sh`](scripts/reproduce.sh); a Docker image is in
[`Dockerfile`](Dockerfile). Every scoring step resumes where it stopped.

### On Kaggle (free T4)

Open the notebooks in order. Each one is a thin wrapper around `scripts/`:

| Notebook | Does |
|---|---|
| [`01_data_and_baseline`](notebooks/01_data_and_baseline.ipynb) | data, splits, smoke test, **E1** |
| [`02_methods_and_calibration`](notebooks/02_methods_and_calibration.ipynb) | **E2**, **E3** |
| [`03_robustness`](notebooks/03_robustness.ipynb) | the 25-view grid, **E4** |
| [`04_lora_and_error_analysis`](notebooks/04_lora_and_error_analysis.ipynb) | LoRA × 3 seeds, **E5**, **E6** |

> [!TIP]
> The T4 has no bf16 support, so models load in fp16 there automatically, and LoRA trains with fp16
> autocast and gradient scaling. Qwen3-VL-8B fits a T4 with `--load-in-4bit`; on an H200 everything
> runs in bf16.

## 📊 Results

> [!NOTE]
> No experiments have been run yet. The tables and figures will be filled in from
> `results/tables/` and `results/figures/`, which `scripts/analyze.py` writes.

- [x] Pipeline, metrics, corruptions and LoRA trainer implemented; 17 unit tests passing
- [x] POPE / RePOPE loaders checked on the real files (9,000 / 8,185 questions on 500 images)
- [ ] E1 baseline (2B, 4B)
- [ ] E2 / E3 methods vs threshold control
- [ ] E4 robustness grid
- [ ] E5 error analysis · E6 scale and projector ablation
- [ ] Technical report

## 🗂 Repository layout

<details>
<summary>Show the tree</summary>

```text
configs/experiments.yaml   the whole experiment grid: views, prompts, methods, LoRA settings
src/hallu/
  data.py          POPE/RePOPE loading, POPE-style question builder for COCO train2014
  corruptions.py   5 corruptions × 5 severities (ImageNet-C), VCD diffusion noise
  prompts.py       plain / conservative / two_stage prompts (frozen strings)
  model.py         Qwen3-VL wrapper → Δ, Yes/No logits, Yes/No probability mass
  runner.py        resumable score cache: results/scores/<run>/<split>/<prompt>/<view>.csv
  metrics.py       Acc/P/R/F1/Yes-ratio, AUROC, threshold tuning, cluster bootstrap, McNemar
  analysis.py      decision rules (τ, VCD α) on top of cached scores → E1–E4 tables
  lora.py          LoRA fine-tuning on the first answer token
scripts/           download_data · build_splits · score · train_lora · analyze ·
                   error_analysis · inspect_modules · reproduce.sh
notebooks/         four Kaggle notebooks (generated by tools/make_notebooks.py)
tests/             CPU unit tests
assets/            README figures (tools/make_readme_figures.py)
results/           tables/ (CSV) and figures/ (PNG)
```

</details>

## 🔍 Design choices worth knowing

<details>
<summary><b>Why AUROC on the logit margin, and why a threshold control?</b></summary>

AUROC is invariant to any monotone shift of the score, so it measures how well the model ranks
present objects above absent ones, whatever the threshold. The threshold control (`threshold_ctrl`)
is the cheapest possible "mitigation". Any method has to beat it before it can claim to have
reduced hallucination rather than recalibrated the model.

</details>

<details>
<summary><b>POPE and RePOPE</b></summary>

RePOPE ([Neuhaus & Hein, 2025](https://arxiv.org/abs/2504.15707)) relabels POPE's MSCOCO-derived
annotations. Scores are keyed by *(image, question)*, so one forward pass serves both label sets
and all three subsets (5,127 unique questions per view). RePOPE drops 815 ambiguous questions and
is **not balanced** (about 42–44 % "yes"). Keep this in mind when reading the 50 %-Yes threshold
control on RePOPE.

</details>

<details>
<summary><b>VCD for a yes/no decision</b></summary>

With only two candidate tokens, VCD's adaptive plausibility constraint has no effect, so it is
omitted. The diffusion noise is added in [-1, 1] pixel space and re-quantised, so the model's own
preprocessing is unchanged (the original adds it to the normalised tensor). α is picked from
{0, 0.25, 0.5, 1, 2, 3} on clean validation data.

</details>

<details>
<summary><b>Corruptions: what to watch for</b></summary>

- τ and α stay at their clean-validation values under corruption, as they would in deployment.
- Occlusion can hide the queried object, which turns a correct "no" into a "wrong" one. E5 reports
  these cases rather than silently correcting labels.
- The blur σ values are ImageNet-C's, which were set for 224 px images. On COCO's ~640 px images
  the same σ is relatively milder.

</details>

<details>
<summary><b>Reproducibility</b></summary>

Every scoring run writes `run_info.json` with library versions, the GPU, and the exact Yes/No
token ids. Prompt strings are frozen in `prompts.py`: to change one, add a new prompt name. All
corruptions and noise are seeded from the image name and view. Bootstrap resamples whole images,
because the questions about one image are not independent.

</details>

## ⚠️ Limitations

- Yes/no probing measures **one** facet of hallucination. The results do not transfer to free-form
  captions without a caption-level metric such as CHAIR.
- COCO labels are noisy, which is why every result is also reported on RePOPE.
- 2B and 4B models may behave differently from much larger ones.
- Results depend on the model revision and the prompt template; both are logged.

## 📚 Citation

```bibtex
@misc{seeorsay2026,
  title  = {SeeOrSay: Calibration or Grounding? Evaluating Object-Hallucination Mitigations
            in Qwen3-VL under Image Corruption},
  author = {amirclear},
  year   = {2026},
  howpublished = {\url{https://github.com/amirclear/SeeOrSay}}
}
```

## 🙏 Built on

[POPE](https://arxiv.org/abs/2305.10355) (Li et al., 2023) ·
[RePOPE](https://arxiv.org/abs/2504.15707) (Neuhaus & Hein, 2025) ·
[VCD](https://arxiv.org/abs/2311.16922) (Leng et al., 2024) ·
[ImageNet-C](https://arxiv.org/abs/1903.12261) (Hendrycks & Dietterich, 2019) ·
[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) ·
[MS-COCO](https://cocodataset.org) · 🤗 Transformers & PEFT

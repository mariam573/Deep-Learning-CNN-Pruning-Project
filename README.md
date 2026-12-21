# 64-Prediction Pruning Study

This repository contains code and configuration for comparing label-free selection rules for compact convolutional neural networks. It compares scoring candidates with distinct clean images against rules that score clean and Gaussian-perturbed views, then evaluates selected candidates on held-out data.

Omar Osama 22101414 - Youssef Mohamed 22100512 - Mariam Mahmoud - 22100808

## Repository contents

- `study.py` — dataset loading, model training, candidate construction, selection, evaluation, tuning, and run metadata.
- `config.json` — split seed, dataset sizes, training settings, candidate widths, budgets, distortions, and tuning search spaces.
- `requirements.txt` — Python package dependencies.
- `results/` — checked-in result summaries and metadata from existing runs.
- `documentation/` — the research paper (PDF, LaTeX source, bibliography, and figures) and the full results summary.
- `Presentation.pptx` — the presentation slides.

## Requirements

- Python 3.14. The saved runs used Python 3.14.7.
- The packages in `requirements.txt`, which are pinned to the versions used for the saved runs.
- The code can use CUDA when available and otherwise runs on CPU.
- Fashion-MNIST, MNIST, and CIFAR-10 are downloaded by torchvision into the data directory on first use. The offline Digits pilot uses scikit-learn's digits dataset when available; otherwise its loader can retrieve the dataset source.
- Final CIFAR-10 evaluation additionally requires the official CIFAR-10-C `.npy` files `motion_blur.npy`, `fog.npy`, `brightness.npy`, `pixelate.npy`, and `labels.npy` in `data/CIFAR-10-C/`. The configured severity is 3.

## Setup

From the repository root, create and activate a virtual environment, then install the dependencies. Example for Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The saved runs used the CPU build of PyTorch. Use the PyTorch installation selector if you need a CUDA build.

## Running the study

Run commands from the repository root:

```bash
python study.py digits
python study.py fashion --smoke
python study.py mnist --smoke
python study.py cifar10 --smoke
python study.py tune
python study.py fashion --final
python study.py mnist --final
python study.py cifar10 --final
```

The `digits` target runs the separate offline pilot. `--smoke` reduces a benchmark to one seed, one epoch, and two calibration draws as a pipeline check. Without `--final`, benchmark runs use the development split for evaluation and write to `results/dev_run` by default. `--final` selects the held-out test evaluation path and writes to `results/main_run` by default. `--phase select` runs selection only; `--phase evaluate` evaluates previously frozen manifests; the default phase is `all`. Existing output directories may be reused, so use `--output-dir` to choose a distinct location when preserving previous runs.

The configured Fashion-MNIST and MNIST reference models are grayscale CNNs. CIFAR-10 uses a separate RGB architecture and the CIFAR-10-C corruptions at severity 3. The CIFAR-10 configuration uses widths 32 and 48; Fashion-MNIST and MNIST use widths 16 and 24.

## Configuration

`config.json` is the default configuration. Key settings include:

- split seed `113`;
- 12 candidate masks per retained width;
- prediction budgets `16`, `64`, and `128`;
- 20 calibration draws per training seed;
- Fashion-MNIST and MNIST: 12,000 training, 1,000 calibration, and 3,000 development examples, with seeds 11–20;
- CIFAR-10: same split sizes, seeds 11–15, and CIFAR-10-C severity 3;
- the Digits pilot: 1,200 training, 192 calibration, and 405 evaluation examples, with five seeds.

Pass `--config PATH` to use another JSON configuration. The data and output locations can be changed with `--data-dir` and `--output-dir`.

## Outputs and reproducibility

The paper uses the saved results in `results/main_run/`. To export its exhibits without retraining, run one command per exhibit from the repository root:

```powershell
python study.py exhibit --exhibit table
python study.py exhibit --exhibit architecture
python study.py exhibit --exhibit primary
python study.py exhibit --exhibit coverage
python study.py exhibit --exhibit budget
python study.py exhibit --exhibit profiles
```

Exports go to `results/exhibits/`. The table export contains every policy at the primary widths and budget 64 (Table 1 of the paper) and the saved paired contrasts (Table 2). The PDF exports visualize the same saved metrics. Figure styling may differ from the figures embedded in the paper. The `coverage` plot shows the coverage column of Table 3 and slide 10; the paper has no separate figure for it. Use `--results-dir` and `--output-dir` to select other locations. The architecture export describes the configured reference architectures.

The saved run used the versions recorded in `results/main_run/run_metadata.json`, which `requirements.txt` matches. Different hardware or package versions may produce small numerical differences.

Runs save split records, selection manifests, evaluation results, summaries, and run metadata under the selected output directory. Metadata records configuration and code hashes, dataset source/checksum information when available, environment details, and stage timings. Final evaluation verifies the saved selection manifest hash before evaluating candidates.

Trained checkpoints, split records, selection manifests, and per-draw evaluation files are large or can be regenerated, so they are not checked in. The SHA-256 hashes of the manifests used for the paper are in `results/main_run/run_metadata.json`.

Existing checked-in outputs are under `results/digits_pilot/` and `results/main_run/`. They are artifacts from prior runs, not a guarantee that all commands have been rerun from the current checkout.


## Building the paper

Run these commands from `documentation/`:

```powershell
pdflatex "research paper.tex"
bibtex "research paper"
pdflatex "research paper.tex"
pdflatex "research paper.tex"
```

Overleaf also works: upload the `documentation/` folder and compile `research paper.tex`.

## Data and references

- Fashion-MNIST: Zalando Research dataset.
- MNIST: Yann LeCun's MNIST dataset.
- CIFAR-10 and CIFAR-10-C: CIFAR-10 by Krizhevsky; CIFAR-10-C by Hendrycks and Dietterich.
- Digits pilot: UCI Optical Recognition of Handwritten Digits, through scikit-learn's dataset loader.
- The distinct-clean KL selection baseline adapts the scoring principle in Luo and Wu, CVPR 2020.

Please follow the dataset terms and cite the dataset and method sources when using the code or results.

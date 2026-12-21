# 64-Prediction Pruning: Distinct Images vs. Repeated Perturbed Views for Label-Free CNN Selection

Reproducible research package for **AIE 332 (64-Prediction Pruning)** testing whether scoring each equal-size pruned CNN candidate on **64 distinct clean unlabeled images** (`Distinct-Clean`, adapted from Luo & Wu, CVPR 2020 Eq. 2) selects a more corruption-robust model than scoring **32 images twice — once clean and once Gaussian-perturbed — under a worst-case rule** (`Matched-Max`).

**Authors:** Omar Osama (`22101414`), Mariam Mahmoud (`22100808`), Youssef Mohamed (`22100512`)

---

## 1. Minimal Repository Layout

```text
├── study.py                  # Self-contained two-phase study & dev-tuning runner
├── report.py                 # Summary reporter & one-command generator for every paper table and figure
├── config.json               # Pre-registered splits (seed 113), seeds, budgets, candidate rules & tuning grid
├── requirements.txt          # Pinned Python dependencies
├── cnn_pruning_study.ipynb   # Interactive notebook version of the Fashion-MNIST / MNIST protocol
├── results/                  # Frozen pilot, core (Fashion-MNIST, MNIST) & CIFAR-10-C summary outputs
├── report_template/          # Course LaTeX paper source + compiled main.pdf
└── slides/                   # 12-minute LaTeX Beamer presentation (presentation.tex + presentation.pdf)
```

---

## 2. Clean-Environment Setup

```bash
# Use Python 3.10 for the pinned course environment.
py -3.10 -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Install the CPU build specified by the implementation plan.
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

For the CIFAR-10-C extension, download the official CIFAR-10-C archive from the
dataset source cited below and extract its `.npy` files into `data/CIFAR-10-C/`.
The final evaluator requires `motion_blur.npy`, `fog.npy`, `brightness.npy`,
`pixelate.npy`, and `labels.npy`; it evaluates the severity-3 block and verifies
that labels follow the official CIFAR-10 test ID order. The CIFAR-10-C files are
not needed during the blind selection phase.

---

## 3. Running the Starter Pilot, Smoke Checks, Development Tuning & Final Runs

All starter and final entrypoints follow **Section 06 of the AIE 332 Implementation Plan**:

```bash
# 1. Offline Digits starter pilot (1,200 train / 192 cal / 405 eval, 5 seeds x 20 draws)
python study.py digits
python report.py digits_dev

# 2. Fast smoke checks (1 seed, 1 epoch, 2 draws)
python study.py fashion --smoke
python study.py mnist --smoke
python study.py cifar10 --smoke

# 3. Development-split hyperparameter tuning (strictly on 3,000-image development split)
python study.py tune

# 4. Frozen two-phase final runs (Phase 1 freezes SHA-256 manifests; Phase 2 verifies hashes & evaluates test)
# These commands write to results/main_run. Archive that folder first if it contains a run to preserve.
python study.py fashion --final
python report.py fashion_final

python study.py mnist --final
python report.py mnist_final

python study.py cifar10 --final
python report.py cifar10_final
```

---

## 4. One Command Per Paper Exhibit (Tables 1–4 & Figures 1–3)

Every exhibit in `report_template/main.pdf` is regenerated from the frozen outputs with a single command:

```bash
python report.py --exhibit table1   # Main Result (Fashion-MNIST, MNIST, CIFAR-10-C + primary contrast)
python report.py --exhibit table2   # Mechanism (all 10 rules, 832 outputs & disagreement rates)
python report.py --exhibit table3   # Appendix D (Per-distortion & secondary width breakdown + Digits pilot)
python report.py --exhibit table4   # Appendix B (Pre-registered config, tuning record & compute summary)
python report.py --exhibit fig1     # Figure 1 (Budget trade-off across widths B=16/64/128)
python report.py --exhibit fig2     # Figure 2 (Repeated-view correlation tax & distortion profiles)
python report.py --exhibit fig3     # Figure 3 (Bidirectional qualitative failure-case audit)
```

---

## 5. Compiling the LaTeX Paper

- **Graded named version (`\anonymousfalse`):** compile `report_template/main.tex` with `pdflatex` + `bibtex` (or Overleaf / `tectonic`).
- **Anonymous venue version (`\anonymoustrue`):** toggle `\anonymoustrue` in `report_template/main.tex`.

---

## 6. Dataset Sources & Licences

- **Fashion-MNIST** ([Xiao et al., 2017](https://github.com/zalandoresearch/fashion-mnist)): MIT License.
- **MNIST** ([LeCun et al., 1998](http://yann.lecun.com/exdb/mnist/)): Creative Commons Attribution-ShareAlike 3.0.
- **CIFAR-10 / CIFAR-10-C** ([Krizhevsky, 2009](https://www.cs.toronto.edu/~kriz/cifar.html); [Hendrycks & Dietterich, 2019](https://arxiv.org/abs/1903.12261)): Academic citation terms.
- **UCI Optical Digits Pilot**: CC BY 4.0.

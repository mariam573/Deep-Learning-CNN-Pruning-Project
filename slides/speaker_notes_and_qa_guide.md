# Speaker notes and Q&A guide

**Label-Free CNN Pruning and Compact Model Selection** (AIE332)
Matches `Presentation.pptx` (14 slides) and `documentation/research paper.pdf` (7 pages).

## The project in four sentences

1. We have one trained CNN and 12 smaller pruned versions of it, and we must choose the best one **without labels**.
2. We can only afford a small budget, for example 64 predictions per candidate.
3. We ask: is it better to use 64 different clean images, or 32 images twice (clean and noisy)?
4. Different clean images scored higher on all three datasets, but the difference is **not statistically significant**.

## Timing: 11:50 out of 12:00

The roles follow slide 2. Change the split if you agree on another one.

| Slides | Speaker | Time | Topic |
|---|---|---|---|
| 1 to 5 | Omar | 0:00 to 3:20 | Introduction, question, networks |
| 6 to 8 | Youssef | 3:20 to 7:00 | Method, controls, protocol |
| 9 to 12 | Mariam | 7:00 to 11:00 | Results and analysis |
| 13 | Omar | 11:00 to 11:50 | Conclusion |
| 14 | Everyone | 5 minutes | Questions |

## What to say on each slide

### Omar

**Slide 1, title (20 s).** Introduce the team and the topic: choosing a small pruned CNN when we have no labels.

**Slide 2, team (20 s).** One short sentence on what each member did.

**Slide 3, question (65 s).** We have 64 predictions per candidate. *Distinct clean* uses 64 different images. *Matched maximum* uses 32 images twice, clean and noisy, and keeps the worse score. Repeating an image tests stability, but we see fewer different images. Which is better?

**Slide 4, grayscale network (50 s).** Fashion-MNIST and MNIST use the same design, trained separately. The network has 8,738 parameters. We prune the second convolution, keeping 16 or 24 of its 32 channels.

**Slide 5, CIFAR-10 network (45 s).** CIFAR-10 has color images, so it needs a third convolution and batch normalization. It has 49,122 parameters. We prune the last convolution, keeping 32 or 48 of its 64 channels.

### Youssef

**Slide 6, method (75 s).** Four steps. Train the reference with labels. Build 12 pruned candidates of the same size, without fine-tuning. Score each one by how closely its predictions match the reference, using KL divergence and no labels. Save the choices and lock them with a hash, and only then test them.

**Slide 7, controls (75 s).** If matched maximum wins or loses, we want to know why. *Shuffled maximum* breaks the pairs. *Paired mean* removes the maximum. *Mixed distinct* keeps the noise but uses different images. *Upper-half mean* focuses on the largest scores without pairs.

**Slide 8, protocol (70 s).** Ten seeds for Fashion-MNIST and MNIST, five for CIFAR-10. Three budgets: 16, 64, and 128. We test on four corruptions that were never used for selection. We average 20 draws inside each seed, so each seed counts once.

### Mariam

**Slide 9, main result (80 s).** Distinct clean is higher on all three datasets: by 0.34 points on Fashion-MNIST, 0.17 on MNIST, and 2.59 on CIFAR-10-C. **Say clearly:** all three 95% intervals include zero, so this is a consistent direction, not a proven difference.

**Slide 10, coverage (50 s).** Clean and noisy scores of the same image are related, so the second view adds less new information. On MNIST, 64 paired views are worth about 53% of 64 different ones. This is only an approximation, and it does **not** explain CIFAR-10, which has the highest coverage but the largest loss.

**Slide 11, width and corruption (60 s).** On CIFAR-10 at width 32, distinct clean is 0.67 points below the best candidate, and matched maximum is 3.26 points below. At width 48 they are almost equal. Fog is the hardest CIFAR-10 corruption for both.

**Slide 12, evidence (50 s).** Shuffling the pairs changes almost nothing, so pairing itself does not help. The image examples show errors in both directions: on image 344 distinct clean is right, and on image 164 matched maximum is right.

### Omar

**Slide 13, conclusion (50 s).** Distinct clean is a sensible, simple default, and noisy repeats gave no benefit. Our limits: one data split, only five CIFAR-10 seeds, and small networks. Next step: more seeds, more splits, and more severity levels.

---

## Likely questions

### For everyone

**What is your main result?**
Using different clean images scored higher than using clean and noisy pairs on all three datasets, by 0.17 to 2.59 points. None of the differences is statistically significant.

**If it is not significant, what is the contribution?**
A fair test with a useful negative result. All methods had the same budget and the same candidates, and we found no reason to spend half the budget on noisy copies. The controls also show that pairing itself has almost no effect, at most 0.07 points.

**What are the main limitations?**
One data split per dataset, five CIFAR-10 seeds, small networks with one pruned layer, no fine-tuning, and one type of calibration noise.

**Did you use AI tools?**
Yes, and the paper says so. An AI tool helped with code organization, plots, writing, and checking numbers. The results come from our own runs, and we are responsible for them.

### For Omar: data and networks

**Why three datasets?**
Two simple grayscale datasets let us run ten seeds. CIFAR-10 tests the same question on color images with a different network and the official CIFAR-10-C corruptions.

**How did you split the data?**
12,000 training, 1,000 calibration, and 3,000 development images from the official training set, with no overlap. The 10,000 official test images were kept only for the final evaluation.

**Why only 12,000 training images?**
To keep the runs small enough for a CPU. This limits accuracy: the CIFAR-10 reference reaches 63.7% on clean images. All methods share the same reference, so the comparison is still fair.

**How long did it take, and on what hardware?**
About 695 seconds for the full set of runs on an AMD Ryzen 7 6800H, without a GPU. Seeds were trained in parallel by five workers.

### For Youssef: method

**What is KL divergence doing here?**
It measures how different the candidate's class probabilities are from the reference's. A low score means the small model behaves like the big one. It needs no labels.

**What did you take from Luo and Wu (CVPR 2020)?**
The idea of scoring by KL divergence on a small set. They use it while building a pruned network. We use it afterwards, to choose between finished candidates, and we do not fine-tune.

**Why no fine-tuning?**
We want to compare selection rules only. Fine-tuning would mix the effect of the choice with the effect of extra training.

**Where does 832 come from?**
At budget 64: 64 outputs from the reference plus 12 × 64 = 768 from the candidates.

**How do you know the test set did not leak into the selection?**
All choices are saved first and locked with a SHA-256 hash. The code checks the hash before evaluation and stops if the file has changed.

### For Mariam: results

**Why is the CIFAR-10 difference larger but still not significant?**
There are only five seeds and they disagree. The differences are −8.08, −3.14, +0.05, −0.28, and −1.52 points, so two seeds cause most of the average.

**Why does the pruned model beat the full one on Fashion-MNIST?**
Only because of **reduced contrast**. There the full model gets 32.39% and our choice gets 44.31%. On the black square, blur, and shift the full model is better, for example 62.13% against 58.92% on the black square. It is also better on clean images. So pruning is not better in general.

**Is KL selection better than simple magnitude pruning?**
Clearly on MNIST, by 4.72 points. On Fashion-MNIST by 1.76 points, with borderline evidence. On CIFAR-10-C only by 0.24 points, so we cannot claim a benefit there.

**Why average the 20 draws inside each seed?**
Draws from one seed share the same network and candidates, so they are not independent. Counting them separately would make the results look more certain than they are.

**Why do noisy views do badly on CIFAR-10?**
We are not sure. All rules that compare noisy views with the reference scored below random choice (43.88%). One possible reason is that Gaussian noise does not resemble fog, blur, brightness, or pixelation. Five seeds are too few to prove it.

**When can this method fail?**
When the reference is wrong, because a candidate can copy its mistakes. On image 344 the reference and matched maximum both predict T-shirt, but the true class is shirt.

## Numbers to remember

| | Fashion-MNIST | MNIST | CIFAR-10-C |
|---|---|---|---|
| Distinct clean | 63.01% | 83.32% | 45.14% |
| Matched maximum | 62.66% | 83.15% | 42.55% |
| Difference (matched − distinct) | −0.34 | −0.17 | −2.59 |
| 95% interval | −0.73 to 0.04 | −0.43 to 0.10 | −6.71 to 1.52 |
| Estimated coverage | 58.6% | 53.4% | 80.1% |
| Seeds | 10 | 10 | 5 |

The Fashion-MNIST difference is 0.34, not 0.35, because it is calculated before rounding.

## Avoid saying

- "We proved that distinct clean is better." Say "it scored higher, but not significantly".
- "Pruning makes the model more robust." It only helped on reduced contrast.
- "Coverage explains the results." It does not explain CIFAR-10.

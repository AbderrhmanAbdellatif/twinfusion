<img src="docs/banner.png" width="100%" alt="TwinFusion. Finds code that does the same job, even when it is written differently.">

Two pieces of code can do the same job and share almost no text. Both of these
give 5 for 2 and 3:

```java
int add(int a, int b) { return a + b; }

int sum(int[] v) { int t = 0; for (int x : v) t += x; return t; }
```

TwinFusion reads two Java functions and gives a score from 0 to 1 for how likely
they are to be clones, meaning that they do the same thing. It is part of my PhD
research.

## How it works

```mermaid
flowchart LR
    A[Function 1] --> E[GraphCodeBERT<br/>one shared encoder]
    B[Function 2] --> E
    E --> L[Late interaction<br/>best match for every token]
    E --> C[Cross-attention<br/>in both directions]
    L --> M[Classifier]
    C --> M
    M --> S[Score from 0 to 1]
```

1. **One encoder for both.** GraphCodeBERT turns each function into one vector per
   token, 512 tokens at most.
2. **Late interaction**, as in ColBERT. Every token looks for its best match in the
   other function, which gives one score in each direction.
3. **Cross-attention.** Each function reads the other. The two summaries, their
   difference, their product and the two scores go to a small classifier.

The first six encoder layers stay frozen and the projection is 64 wide, so that
training fits on an 8 GB graphics card.

## Results

On the first 1,000 test pairs of
[BigCloneBench](https://huggingface.co/datasets/google/code_x_glue_cc_clone_detection_big_clone_bench),
139 of them clones:

| | Threshold 0.5 | Threshold 0.95, tuned |
|---|--:|--:|
| F1 | 0.787 | 0.805 |
| Precision | 0.723 | 0.755 |
| Recall | 0.863 | 0.863 |
| Accuracy | 0.935 | 0.942 |

| Without a threshold | |
|---|--:|
| ROC AUC | 0.976 |
| PR AUC | 0.913 |

<details>
<summary>Plots of this run</summary>

![Test metrics, confusion matrix, ROC curve and precision-recall curve](results/test_plots.png)
![Loss, accuracy and validation F1 over 20 epochs](results/training_curves.png)

</details>

### How to read these numbers

- **The tuned column is optimistic.** Its threshold was chosen on the same 1,000
  pairs. The 0.5 column is the fairer one.
- **It is a small sample:** 1,000 of 415,416 test pairs, after training on the first
  5,000 of 901,028 pairs. The benchmark's published results use all of them, so
  the two cannot be compared.
- **The tested weights are those of the last epoch.** The code was meant to keep the
  best epoch, but keeps only a reference to weights that training goes on changing.
  In the validation curve above the two are close.
- **One run is recorded.** There are no repeated runs yet to show how much the
  result moves.
- **The baselines have no recorded results**, so nothing here says that TwinFusion
  is better than they are.

## What is in it

| | |
|---|---|
| [`twinfusion.py`](twinfusion.py) | the model, its training and its test |
| [`baselines/roberta.py`](baselines/roberta.py) | CodeBERT fine-tuned on both functions in one input |
| [`baselines/siamese.py`](baselines/siamese.py) | a Siamese network over frozen CodeBERT vectors |
| [`results/`](results) | the metrics, every threshold tried, and the plots |

## Run it

```bash
pip install -r requirements.txt
python twinfusion.py
```

The first run downloads the dataset and GraphCodeBERT, then trains and tests with
the settings of the run above. New results are written to the folder you run it
from. A CUDA graphics card is strongly recommended. Trained weights are not in the
repository: each file is about 475 MB.

The code loads and trains with the versions in `requirements.txt`, checked with a
tiny random model. The recorded results were made with older versions.

## Related work

- A. Abdellatif, E. İslamoğlu, A. Nizam.
  [Analysis of Code Similarity with Triplet Loss-Based Deep Learning System](https://doi.org/10.1007/978-3-031-70924-1_26).
  Springer, 2024.
- [GraphCodeBERT](https://arxiv.org/abs/2009.08366), [ColBERT](https://arxiv.org/abs/2004.12832)
  and [CodeXGLUE](https://arxiv.org/abs/2102.04664), which this builds on.

More about my work: [abdellatif.ai](https://abdellatif.ai)

# TwinFusion — Transformer-Based Code Clone Detection

TwinFusion is a research project for **semantic code clone / code-similarity detection** on the
[BigCloneBench](https://huggingface.co/datasets/code_x_glue_cc_clone_detection_big_clone_bench)
benchmark (the `code_x_glue_cc_clone_detection_big_clone_bench` dataset). Given a pair of Java
functions, the models predict whether the two snippets are clones (functionally/semantically
similar) and output a similarity score in `[0, 1]`.

The repository implements and compares **three approaches** of increasing sophistication, all built
on Microsoft's pretrained code language models (CodeBERT / GraphCodeBERT):

| Approach | File | Backbone | Core idea |
|----------|------|----------|-----------|
| **TwinFusion** (flagship) | `script.py` | GraphCodeBERT | ColBERT late-interaction + bidirectional cross-attention fusion + MLP classifier |
| **RoBERTa pair classifier** | `RobertaForSequenceClassification.py` | CodeBERT | Fine-tuned `RobertaForSequenceClassification` on `[CLS] code1 [SEP] code2 [SEP]` pairs |
| **Siamese network** | `Siamese network.py` | CodeBERT (frozen) | Shared encoder over CodeBERT embeddings + `|diff|` & product features |

---

## The TwinFusion model

The headline model (`TwinFusionSimilarity` in `script.py`) is a three-stage architecture:

1. **Shared transformer encoder** — GraphCodeBERT (`microsoft/graphcodebert-base`) encodes each
   function into contextual token embeddings, which are projected to a low-dimensional space and
   L2-normalized.
2. **ColBERT late interaction** — token-level similarity matrices produce two directional match
   scores (`s12`, `s21`) via max-over-tokens then mean, capturing fine-grained term overlap.
3. **Cross-attention fusion + classifier** — bidirectional multi-head cross-attention fuses the two
   sequences into pooled vectors `v1`, `v2`. A rich interaction feature vector
   `[v1, v2, |v1−v2|, v1·v2, s12, s21]` is fed to an MLP head that outputs the clone probability.

Training details (see `train_twin_fusion_model`): weighted `BCE` loss for class imbalance, `AdamW`
with `ReduceLROnPlateau`, gradient clipping, gradient checkpointing and optional layer freezing for
memory efficiency, F1-based early stopping, and a tuned decision threshold.

### Results (BigCloneBench test split)

Best TwinFusion checkpoint (`best_twin_fusion_model.pt`), reported in
`twin_fusion_test_results.csv`:

| Metric | Value |
|--------|-------|
| Accuracy | 0.942 |
| Balanced Accuracy | 0.909 |
| Precision | 0.755 |
| Recall | 0.863 |
| Specificity | 0.955 |
| F1 | 0.805 |
| MCC | 0.774 |
| ROC AUC | 0.976 |
| PR AUC | 0.913 |

Per-threshold metrics are in `twin_fusion_threshold_results.csv`, and training curves /
evaluation plots are saved as `twinfusion_training_metrics.png` and `test_results_detailed.png`.

---

## Repository layout

```
script.py                            # Main pipeline: CodeBERT embedder, TwinFusion, "standard" & "hybrid" models
RobertaForSequenceClassification.py  # Standalone CodeBERT pair-classification pipeline (train/test/threshold sweep)
Siamese network.py                   # Standalone Siamese network pipeline over CodeBERT embeddings
twin_fusion_test_results.csv         # Final TwinFusion test metrics
twin_fusion_threshold_results.csv    # TwinFusion metrics across decision thresholds
twinfusion_training_metrics.png      # Training/validation curves
test_results_detailed.png            # Detailed evaluation plots
```

> **Note:** Trained model weights (`*.pt`, ~475 MB each) and the cached dataset tensors
> (`dataset_cache/`, several GB) are **not** tracked in git — they exceed GitHub's 100 MB file
> limit. They are regenerated automatically when you run the pipelines (the dataset is downloaded
> and cached from Hugging Face on first run). See `.gitignore`.

---

## Getting started

### Requirements

- Python 3.9+
- A CUDA-capable GPU is strongly recommended (the transformer models are large). CPU works but is slow.

### Installation

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate

pip install torch transformers datasets scikit-learn numpy pandas matplotlib seaborn
```

The first run downloads the BigCloneBench dataset via 🤗 `datasets` and the pretrained
`microsoft/codebert-base` / `microsoft/graphcodebert-base` weights via `transformers`.

### Running the pipelines

**RoBERTa pair classifier** (self-contained, includes a threshold sweep and custom examples):

```bash
python "RobertaForSequenceClassification.py"
```

**Siamese network:**

```bash
python "Siamese network.py"
```

**TwinFusion / standard / hybrid** (via the `full_pipeline` entry point in `script.py`):

```python
from script import full_pipeline

# model_type: "twin_fusion" | "standard" | "hybrid_model"
model, embedder = full_pipeline(
    max_samples=1000,
    batch_size=32,
    num_epochs=50,
    model_type="twin_fusion",
)
```

Key knobs: `max_samples` (dataset subset size), `batch_size`, `num_epochs`, and `cache_dir`
(where downloaded dataset tensors are cached).

---

## How it works (data flow)

1. **Load & cache data** — `CodeSimilarityDataset` pulls the BigCloneBench split from Hugging Face
   and caches it locally as a `.pt` tensor for fast subsequent loads.
2. **Encode** — code is tokenized with the CodeBERT tokenizer (max length 512); long snippets are
   handled with an overlapping sliding-window chunking strategy.
3. **Model-specific similarity** — each approach computes a similarity score as described above.
4. **Train & evaluate** — models are trained with class-imbalance-aware losses and evaluated with
   accuracy, precision, recall, F1, MCC, and ROC/PR AUC, plus decision-threshold sweeps.

---

## License

No license file is currently included. Add one (e.g. MIT) if you intend others to reuse this code.

# MicroLens MMCTR: Multimodal + Graph + Mamba4Rec

Click-through-rate (CTR) prediction on the **MicroLens-1M** dataset (WWW 2025 Multimodal CTR Prediction Challenge, **Task 2**).
The pipeline builds a richer 128-D item embedding by fusing **content** (text + image) with **collaborative** signals (user–item graph), then feeds it to a **Mamba4Rec** sequential model with a DCN head.

![Pipeline](assets/pipeline.svg)

## Pipeline

| Stage | What it does | Output (in `work/`) |
|---|---|---|
| **1. Content embeddings** | Item titles → **BERT** (`bert-base-multilingual-cased`, masked mean pooling). Item images → **CLIP ViT-B/32** vision tower (pooled output). Both frozen; missing title/image → zero vector + mask. | `content_embeddings.npz` |
| **2. Collaborative embeddings** | User–item graph (clicks + history items, from `train.parquet` only) → **LightGCN** trained with BPR. Also computes top-K co-occurrence neighbours per item. | `collab_embeddings.npz` |
| **3. CrossFusion** | Bidirectional cross-attention between content tokens (title / tags / image) and collaborative tokens (`[self, K neighbours, null]`). The null token is never masked, so cold items fall back to content only (`collab_drop` trains this explicitly). Trained with BCE on click labels + BPR against random negatives; validated by AUC (content-only vs. cross-fusion). | `final_item_embeddings.npy` / `.parquet` |
| **4. Mamba4Rec + DCN** | [FuxiCTR](https://github.com/reczoo/FuxiCTR) pipeline where the history Transformer is replaced by **Mamba4Rec** layers (pure-PyTorch parallel selective scan, no `mamba_ssm` CUDA build needed). Each history step is `[history item ‖ target item]`; the last `first_k` hidden states + a masked max-pool feed a DCN head. | `submission/prediction.csv` (+ `.zip`) |

Every stage skips itself if its output already exists. Pass `force=True` to recompute.

## Repository layout

```
.
├── MMCTR_multimodal_graph_mamba4rec_fast.ipynb   # full pipeline (all 4 stages)
├── assets/pipeline.svg                           # diagram above
├── requirements.txt
├── .gitignore
└── README.md
```

## Data

The notebook uses the Kaggle dataset `yummyooo123/www2025-mmctr-data` (MicroLens-1M, MMCTR format):

```
MicroLens_1M_MMCTR/
├── item_feature.parquet        # item_id + item_title
├── item_images/item_images/    # one image per item
└── MicroLens_1M_x1/
    ├── train.parquet
    ├── valid.parquet
    ├── test.parquet
    └── item_info.parquet       # item_id, item_tags, ...
```

```python
import kagglehub
path = kagglehub.dataset_download("yummyooo123/www2025-mmctr-data")
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
# GPU: install the PyTorch build matching your CUDA first (https://pytorch.org/get-started/locally/)
pip install -r requirements.txt
```

## Usage

**On Kaggle (default):** attach the dataset, enable a GPU, and run all cells. Outputs go to `/kaggle/working`.

**Locally:** run the notebook and edit the `Paths` dataclass in the configuration cell:

```python
@dataclass
class Paths:
    data_root: str = "/path/returned/by/kagglehub/MicroLens_1M_MMCTR"
    work: str = "./work"
```

Run the cells in order: install → configuration → `ContentExtractor` → `CollabPipeline` → `FusionPipeline` → `Task2Runner`.
The final submission is written to `work/submission/prediction.csv` (columns `ID, Task1&2`, one pCTR per test row).

## Configuration

All hyper-parameters live in dataclasses in the configuration cell:

| Config | Controls | Key defaults |
|---|---|---|
| `ContentCfg` | text / image encoders | `bert-base-multilingual-cased`, `clip-vit-base-patch32`, `max_len=64` |
| `GraphCfg` | LightGCN + neighbours | `dim=128`, `layers=2`, `epochs=15`, `k_neighbors=10` |
| `FusionCfg` | CrossFusion training | `dim=128`, `mdim=256`, `heads=4`, `collab_drop=0.2`, `max_steps=10000` |
| `MambaCfg` | Mamba4Rec + DCN head | `d_model=256`, `layers=2`, `d_state=16`, `first_k=4`, `epochs=2`, `max_len=20` |

## Notes

- **NumPy 2.x compatibility:** FuxiCTR still uses aliases removed in NumPy 2.0; the notebook patches them at import time.
- **Embedding size:** `FusionCfg.dim` must match the `item_emb_d128` feature in the FuxiCTR feature config.
- **Padding:** item id `0` is padding everywhere; embedding tables are indexed by `item_id`.
- **Leakage:** the graph is built from `train.parquet` only.

## References

- He et al., *LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation*, SIGIR 2020.
- Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023.
- Liu et al., *Mamba4Rec: Towards Efficient Sequential Recommendation with Selective State Space Models*, 2024.
- Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale (MicroLens)*, 2023.
- Zhu et al., *FuxiCTR: An Open Benchmark for Click-Through Rate Prediction*, 2021.
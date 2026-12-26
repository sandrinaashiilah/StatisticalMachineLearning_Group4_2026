# Instance Segmentation of Damage, Obstacle, and Free Path on Indonesian Tactile Paving: YOLO26 vs RF-DETR in Daytime and Nighttime Images

Final project for the **Statistical Machine Learning** course, Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya.

**Group 4**

| Name | Student ID |
|---|---|
| Khairani Nur Ichlashia Chantique Ahmad | 5003241012 |
| Sandrina Putri Ashiilah | 5003241117 |
| Nazwa Aini Rofa | 5003241122 |
| Winona Tiara Kusumaningtyas | 5003241130 |

📄 Paper: [Paper_Instance Segmentation of Damage, Obstacle, and Free Path … (PDF)](Paper_Instance%20Segmentation%20of%20Damage%2C%20Obstacle%2C%20and%20Free%20Path%20on%20Indonesian%20Tactile%20Paving%20YOLO26%20vs%20RF-DETR%20in%20Daytime%20and%20Nighttime%20Images.pdf)

---

## Overview

Tactile paving (guiding blocks) in Indonesian cities is often damaged or blocked by vendors, parked vehicles, and poles, and its condition is still checked by manual field audits. This project segments the **condition** of tactile paving into three instance classes:

| Class | Meaning |
|---|---|
| `damage` | cracked, sunken, or missing tactile paving |
| `obstacle` | the part of the tactile paving covered by an object (not the whole object) |
| `free_path` | a continuous section of tactile paving that is neither damaged nor blocked |

Two real-time instance segmentation models are compared, **YOLO26x-Seg** (CNN-based) and **RF-DETR-Seg-Large** (transformer-based). Each model is trained with three seeds and evaluated separately on **real daytime** and **real nighttime** test images.

## Dataset

| Subset | Train | Val | Test | Total |
|---|---|---|---|---|
| Real daytime images | 240 | 52 | 52 | 344 |
| Real nighttime images | 83 | 18 | 18 | 119 |
| Synthetic (Gemini, fully generated), day | 113 | 0 | 0 | 113 |
| Synthetic (Gemini, fully generated), night | 114 | 0 | 0 | 114 |
| **Total images** | **550** | **70** | **70** | **690** |
| Damage instances | 175 | 18 | 22 | 215 |
| Obstacle instances | 259 | 49 | 31 | 339 |
| Free path instances | 704 | 104 | 95 | 903 |

- **Real images** come from Google Images and our own photos in Surabaya. Duplicates were removed with pHash (Hamming distance ≤ 5).
- The 463 real images are split **by group** (same location, web page, or near-duplicate) at a ratio of 70/15/15, to avoid leakage between train and test.
- **Synthetic images** are used **for training only**. The validation and test sets contain only real images.
- In the training set, each image that contains damage appears twice (one extra copy).
- Annotations are polygon masks drawn in CVAT, in COCO format ([download](https://github.com/sandrinaashiilah/StatisticalMachineLearning/blob/main/TactilePavingIndonesiaDatasets_SML.json)).

> **Web images are not redistributed**, in line with the licence of each image. The annotations are released for research use only.

## Results (real test set, mean ± SD over 3 seeds)

| Metric (%) | YOLO26x-Seg | RF-DETR-Seg-Large |
|---|---|---|
| Mask mAP50-95 | **42.63 ± 0.41** | 42.04 ± 1.01 |
| Mask mAP50 | **67.16 ± 1.78** | 66.66 ± 1.57 |
| Precision | 79.65 ± 5.52 | **83.13 ± 3.77** |
| Recall | **72.52 ± 1.95** | 68.92 ± 4.43 |
| F1-score | **75.80 ± 1.37** | 75.24 ± 2.18 |
| Unsafe-path recall (UPR, θ = 0.5) | **49.69 ± 1.09** | 45.28 ± 6.80 |
| Unsafe-path recall (UPR, θ = 0.25) | **54.72 ± 0.00** | 46.54 ± 8.92 |
| Unsafe-path precision (UPP, θ = 0.5) | **74.14 ± 8.61** | 71.92 ± 5.02 |
| MAE of obstruction ratio (pp, lower is better) | **14.79 ± 0.97** | 18.78 ± 2.34 |

**Daytime vs nighttime (mask mAP50-95)**

| Model | Day (52 images) | Night (18 images) | Δ = day − night (95% CI, 10,000 bootstrap resamples) |
|---|---|---|---|
| YOLO26x-Seg | 41.68 | 48.02 | −6.34 [−25.63, 9.14] |
| RF-DETR-Seg-Large | 39.35 | 52.71 | −13.36 [−31.33, 4.02] |

**Model size and speed** (one Tesla T4, batch 1, FP32)

| | YOLO26x-Seg | RF-DETR-Seg-Large |
|---|---|---|
| Parameters (M) | 70.49 | 35.56 |
| GFLOPs | 335.89 | – |
| ms/image (mean ± SD, 70 images × 3) | 95.42 ± 11.31 | 68.37 ± 2.10 |
| FPS | 10.48 | 14.63 |

GFLOPs were counted with PyTorch `FlopCounterMode`; the count failed for RF-DETR-Seg-Large, so it is not reported.

**Key findings**

- The two models reach a similar overall accuracy. The mAP50-95 difference of 0.59 points is not significant (paired bootstrap 95% CI for RF-DETR − YOLO26x: [−4.65, 3.54]).
- YOLO26x-Seg finds more unsafe areas (higher UPR) and estimates the share of blocked or damaged paving more closely (lower MAE).
- RF-DETR-Seg-Large is about 1.4× faster (68.4 vs 95.4 ms/image), with half the parameters.
- The day–night difference is not significant for either model. The nighttime test set is small (18 images), so the nighttime results are indicative only.
- Both models still miss about half of the damage and obstacle instances, so they can help inspectors screen street photos but cannot yet replace field inspection.

## Repository contents

| File | Content |
|---|---|
| `yolo-rfdetr.ipynb` | Main notebook: data preparation, training, and evaluation. The same notebook is run with `RUN_PART = 'yolo'`, `'rfdetr'`, or `'all'`. This copy contains the outputs of the evaluation run (`RUN_PART = 'all'`). |
| `Evaluation.ipynb` | Extra analysis on the saved predictions: per-class P/R/F1, confusion matrix, UPR at θ = 0.5 and 0.25, unsafe-path precision, 10,000× bootstrap, inference timing (70 images × 3), annotation figure, and LR-schedule check. |
| [`Paper_Instance Segmentation of … Nighttime Images.pdf`](Paper_Instance%20Segmentation%20of%20Damage%2C%20Obstacle%2C%20and%20Free%20Path%20on%20Indonesian%20Tactile%20Paving%20YOLO26%20vs%20RF-DETR%20in%20Daytime%20and%20Nighttime%20Images.pdf) | Final paper. |
| `README.md` | This file. |

**Related resources**

- Annotations (COCO, CVAT polygons): [TactilePavingIndonesiaDatasets_SML.json](https://github.com/sandrinaashiilah/StatisticalMachineLearning/blob/main/TactilePavingIndonesiaDatasets_SML.json)
- Trained weights and training logs: see [Model weights](#model-weights).
- Images are not stored in this repository (see the note on web images above).

## How to reproduce

All experiments were run in **Kaggle Notebooks** with the **GPU T4 x2** accelerator and Internet turned on.

1. **Prepare the data.** Upload the images and `metadata.csv` as a Kaggle Dataset and add it as input. The annotations are downloaded from GitHub by the notebook.
2. **Train.** Run `yolo-rfdetr.ipynb` twice, in two separate sessions, because the libraries are installed separately:
   - `RUN_PART = 'yolo'` → YOLO26x-Seg, seeds 0, 1, 2;
   - `RUN_PART = 'rfdetr'` → RF-DETR-Seg-Large, seeds 0, 1, 2.
3. **Evaluate.** Add the outputs of both training runs as inputs, set `RUN_PART = 'all'`, and run `yolo-rfdetr.ipynb` again. Training is skipped automatically when the weights are found.
4. **Extra analysis.** Add the output of the evaluation run as input, then run `Evaluation.ipynb`.

| Setting | YOLO26x-Seg | RF-DETR-Seg-Large |
|---|---|---|
| Library | Ultralytics 8.4.240 | rfdetr 1.13.2 |
| Pretrained weights | `yolo26x-seg.pt` (COCO) | RF-DETR-Seg-Large (Objects365, COCO) |
| Input size | 640 × 640 | 504 × 504 |
| Epochs (max), early stopping | 100, patience 20 | 100, patience 20 |
| Batch size | 8 | 4 × 4 gradient accumulation |
| Optimizer, learning rate | MuSGD, 0.001 | AdamW, 1e-4 (encoder 1.5e-4) |
| Seeds | 0, 1, 2 | 0, 1, 2 |

The environment used for RF-DETR was Python 3.13.16, PyTorch 2.11.0+cu130, and CUDA 13.0. Exact package versions are recorded with `pip freeze` in the training outputs on Kaggle. Results may differ slightly across library versions and hardware.

## Model weights

The trained weights are larger than the GitHub file limit, so they are hosted as Kaggle Datasets. Each dataset contains `work/runs/<model>_seed<N>/` with the best checkpoint (`weights/best.pt` for YOLO26x-Seg, `checkpoint_best_total.pth` for RF-DETR-Seg-Large) and the training logs:

- YOLO26x-Seg (seeds 0–2): [kaggle.com/datasets/sandrinaashiilah/yolo-output](https://www.kaggle.com/datasets/sandrinaashiilah/yolo-output)
- RF-DETR-Seg-Large (seeds 0–2): [kaggle.com/datasets/sandrinaashiilah/rfdetr-output](https://www.kaggle.com/datasets/sandrinaashiilah/rfdetr-output)

## Citation

```bibtex
@misc{kelompok4_tactilepaving_2026,
  title  = {Instance Segmentation of Damage, Obstacle, and Free Path on Indonesian Tactile Paving:
            YOLO26 vs RF-DETR in Daytime and Nighttime Images},
  author = {Ahmad, Khairani Nur Ichlashia Chantique and Ashiilah, Sandrina Putri and
            Rofa, Nazwa Aini and Kusumaningtyas, Winona Tiara},
  year   = {2026},
  note   = {Final project, Statistical Machine Learning, Department of Statistics,
            Institut Teknologi Sepuluh Nopember}
}
```

## Acknowledgements

We use [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/), [RF-DETR](https://github.com/roboflow/rf-detr), [CVAT](https://www.cvat.ai/), [pycocotools](https://github.com/cocodataset/cocoapi), and [ImageHash](https://github.com/JohannesBuchner/imagehash).

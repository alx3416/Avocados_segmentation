# Fruit orchard segmentation in the Monarch Butterfly Biosphere Reserve

Code, reference masks, tile metadata and test results for the semantic segmentation of fruit orchards (avocado, guava and peach) in very-high-resolution RGB imagery of the Monarch Butterfly Biosphere Reserve (MBBR), Mexico. Six encoder–decoder configurations from `segmentation_models_pytorch` are trained and evaluated on 1117 image–mask tiles with three classes: Rural, Forest and Orchard.


## Repository structure

```
.
├── 01_explore_and_split.py      # dataset exploration and 70/15/15 split (seed 42)
├── 02_visualize_samples.py      # sample figures of image–mask pairs
├── 03_train.py                  # trains the six configurations
├── 04_test.py                   # evaluates the best checkpoints on the test set
├── 05_complementary_analyses.py # bootstrap CIs, boundary, object-level, strata and spatial analyses
├── test_environnment_gpu.py     # checks that PyTorch sees the GPU
├── data/
│   ├── tiles.csv                # metadata of the 1117 tiles (see below)
│   ├── masks/{train,val,test}/  # reference masks (781 / 168 / 168 PNG)
│   └── images/{train,val,test}/ # RGB tiles, not distributed (see "Imagery")
├── output/                      # training: one folder per configuration
│   ├── <config>/history_<config>.json   # per-epoch loss, accuracy, mIoU, Dice, per-class IoU/Dice
│   ├── <config>/metrics_<config>.txt    # training summary
│   ├── <config>/curves_<config>.png|svg # training curves
│   ├── training_summary.json
│   └── samples_{train,test}.png|svg
└── results/                     # test evaluation: one folder per configuration
    ├── <config>/masks/          # predicted test masks (168 PNG, 256 × 256)
    ├── <config>/test_metrics_<config>.json|txt   # metrics and pixel confusion matrix
    ├── <config>/test_confusion_<config>.png|svg
    ├── <config>/test_comparison_<config>.png|svg
    ├── complementary/           # outputs of 05_complementary_analyses.py
    └── test_summary.json
```

`<config>` is one of `Unet_mobilenet_v2_v1`, `Unet_resnet34_v1`, `UnetPlusPlus_resnet50_v1`, `FPN_resnet50_v1`, `DeepLabV3Plus_resnet101_v1` and `MAnet_efficientnet-b3_v1`.

## Data

### Masks

Single-band 8-bit PNG files at the native tile size (about 572 × 576 pixels), with the same file names as the RGB tiles (`tile_XXXXX.png`).

| Value | Class | Description |
|---|---|---|
| 0 | Rural | Transformed non-forest land that is not a fruit orchard (annual agriculture, other commercial plantations, other rural covers) |
| 1 | Forest | Forest cover |
| 2 | Orchard | Fruit tree plantations identified by row organization, regular spacing and crown shape |
| 255 | No data | Pixels not covered by any reference polygon; ignored in the loss and the metrics |

Reference polygons were digitized by visual interpretation of Google Hybrid imagery and the Google Earth time-lapse series, and rasterized on the zoom-19 Web Mercator grid of each tile.

### Tile metadata (`data/tiles.csv`)

| Column | Description |
|---|---|
| `file_name`, `tile_id` | Tile file name and numeric identifier |
| `split` | `train` (781), `val` (168) or `test` (168) |
| `labeling_batch` | Labeling batch (1: 715 tiles, 2: 240, 3: 162) |
| `region_id` | Spatial region identifier (48 regions), used for the region-level bootstrap |
| `xmin_3857` … `ymax_3857` | Tile footprint in Web Mercator (EPSG:3857), metres |
| `width_px`, `height_px` | Native tile size in pixels |
| `zoom` | TMS zoom level (19; 0.2986 m/pixel at the equator, about 0.28 m on the ground at the study area) |
| `centroid_lon`, `centroid_lat` | Tile centroid (EPSG:4326) |
| `access_date` | Date the imagery was accessed |

### Imagery

The RGB tiles come from the Google Maps basemap (zoom 19), accessed as a Tile Map Service through GDAL. They are not redistributed in this repository, in accordance with the provider's terms of use. The footprints in `tiles.csv` locate each tile for use with imagery from other sources. To retrain the models, place 8-bit RGB PNG tiles with the same file names in `data/images/{train,val,test}/`.

Figures in `output/` and `results/` that show imagery: Imagery © Google.

## Models and training

| Configuration | Parameters (M) |
|---|---|
| U-Net / MobileNetV2 | 6.63 |
| U-Net / ResNet34 | 24.44 |
| U-Net++ / ResNet50 | 48.99 |
| FPN / ResNet50 | 26.12 |
| DeepLabV3+ / ResNet101 | 45.67 |
| MAnet / EfficientNet-B3 | 17.17 |

Common protocol: ImageNet encoder weights; tiles resized to 256 × 256 (bilinear for images, nearest neighbour for masks); augmentation with horizontal and vertical flips, ±45° rotation and colour jitter (training only); Dice + cross-entropy loss ignoring no-data; Adam (learning rate 1e-4); batch size 8; up to 50 epochs with early stopping (patience 10) on validation loss; seed 42. The checkpoint with the lowest validation loss is retained. Model checkpoints (`*.pth`) are not included in the repository.

## Test results

168 test tiles, 10,802,947 valid pixels.

| Configuration | mIoU | Mean Dice | OA | Orchard IoU |
|---|---|---|---|---|
| U-Net++ / ResNet50 | **0.6665** | **0.7977** | **0.8073** | **0.683** |
| FPN / ResNet50 | 0.6604 | 0.7931 | 0.8072 | 0.668 |
| MAnet / EfficientNet-B3 | 0.6590 | 0.7918 | 0.8062 | 0.673 |
| DeepLabV3+ / ResNet101 | 0.6522 | 0.7867 | 0.8020 | 0.675 |
| U-Net / MobileNetV2 | 0.6463 | 0.7823 | 0.7986 | 0.654 |
| U-Net / ResNet34 | 0.6450 | 0.7815 | 0.7976 | 0.660 |

### Recomputing the metrics without the imagery

The reference masks and the predicted masks are enough to reproduce the test confusion matrices exactly. The reference masks must be resized to 256 × 256 with nearest-neighbour interpolation (`cv2.INTER_NEAREST`), as in the evaluation pipeline:

```python
import numpy as np, cv2
from pathlib import Path
from PIL import Image

config = "UnetPlusPlus_resnet50_v1"
cm = np.zeros((3, 3), np.int64)
for p in sorted(Path("data/masks/test").glob("*.png")):
    gt = cv2.resize(np.array(Image.open(p)), (256, 256), interpolation=cv2.INTER_NEAREST)
    pr = np.array(Image.open(Path("results") / config / "masks" / p.name))
    valid = gt != 255
    cm += np.bincount(gt[valid].astype(np.int64) * 3 + pr[valid], minlength=9).reshape(3, 3)

iou = np.diag(cm) / (cm.sum(0) + cm.sum(1) - np.diag(cm))
print(cm)                    # rows: reference, columns: prediction
print(iou, iou.mean())       # per-class IoU (Rural, Forest, Orchard) and mIoU
```

## Running the pipeline

### Environment

The experiments were run on Windows 11 with an Intel Core i7-7700 CPU, 64 GB of RAM and an NVIDIA GeForce RTX 4070 GPU (12 GB), using Python 3.12, PyTorch 2.6 and `segmentation_models_pytorch` 0.6.0.

```bash
pip install torch torchvision          # choose the build for your CUDA version at pytorch.org
pip install segmentation-models-pytorch==0.6.0 albumentations scikit-learn numpy pandas scipy pillow matplotlib tqdm opencv-python pyproj
python test_environnment_gpu.py
```

### Steps

Configuration constants (paths, hyperparameters, list of experiments) are defined at the top of each script.

1. `01_explore_and_split.py`: set `X_DIR` and `Y_DIR` to the folders with the RGB tiles and masks, then run it to explore the data and copy the 70/15/15 split into `data/images/` and `data/masks/`. With seed 42 it reproduces the split in `tiles.csv`.
2. `02_visualize_samples.py`: writes sample figures to `output/`.
3. `03_train.py`: trains the configurations listed in `EXPERIMENTS` and writes checkpoints, histories and curves to `output/<config>/`. On Windows, set `NUM_WORKERS = 0` if multiprocessing errors appear.
4. `04_test.py`: loads `output/<config>/best_model_<config>.pth`, evaluates on the test set and writes predicted masks, metrics, confusion matrices and figures to `results/<config>/`.
5. `05_complementary_analyses.py`: computes, from the reference and predicted test masks and `tiles.csv`, the tile- and region-level bootstrap confidence intervals, paired comparisons with Holm adjustment, boundary-band errors, object-level detection, strata, Moran's I and proximity to training tiles. It needs neither the imagery nor the checkpoints and writes CSV files to `results/complementary/`.

## Citation

in progress...

## License

- Code (`*.py`): MIT License (see `LICENSE`).
- Reference masks, tile metadata, predicted masks and evaluation outputs: Creative Commons Attribution 4.0 International (CC BY 4.0) (see `LICENSE-DATA.md`).
- Imagery shown in figures: © Google, not covered by these licenses.

## Acknowledgments

Reference data were digitized by Favian Orduña Suárez, Rafael Alvarado Ibañez, David Merino Domínguez and Emilio Rojas Badillo (Computer Systems Engineering, Tecnológico Nacional de México / Instituto Tecnológico de Querétaro) under the supervision of C.R. López Moyao.

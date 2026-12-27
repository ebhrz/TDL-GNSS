# TDL-GNSS — Tightly Coupled Deep Learning and GNSS Integration Framework

`TDL-GNSS` is an open-source framework built on [**`pyrtklib`**](https://github.com/IPNL-POLYU/pyrtklib) (or [**`pyrtklib5`**](https://github.com/IPNL-POLYU/pyrtklib_demo5)) and [**`TASGNSS`**](https://github.com/PolyU-TASLAB/TASGNSS) for tightly integrating deep learning into GNSS positioning workflows in urban canyons.

- **Paper**: Published in *IEEE Transactions on Intelligent Transportation Systems* ([IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/10965937) · [arXiv](https://arxiv.org/abs/2409.12996)) — see [Citation](#citation).
- **Benchmark Dataset**: [`KLTDataset`](https://github.com/ebhrz/KLTDataset) (urban GNSS with LOS/NLOS labels & multi-sensor ground truth).

---

## What's New (`2026.12`)

**Major underlying stack upgrade (`pyrtklib` / `pyrtklib5` `v0.3.0` + `TASGNSS` `v0.1.6`)**: `TDL-GNSS` now runs on the completely rebuilt `pyrtklib` / `pyrtklib5` `v0.3.0` binding engine (`Python 3.8–3.14`) and `TASGNSS` `v0.1.6`. This major upgrade overhauls C/Python **memory safety** (eliminating raw pointer crashes, leaks, and epoch-cache `id()` reuse hazards), brings **first-class Windows path support** (Chinese / non-ASCII Unicode paths, `>260`-character long paths, `pathlib.Path`, and `/` or `\` wildcards), and introduces **brand-new zero-copy NumPy and explicit statistical weighting interfaces** (`tas.gogps_weight`, `wls_pnt_pos(..., weight=...)`). Legacy interfaces (`Arr1D*` / `.ptr`, `goGPSW`, and row-scale `w=`) are retained solely for backward compatibility with earlier scripts and trained neural network checkpoints.

- Compatible with the zero-copy `pyrtklib` / `pyrtklib5` `v0.3.0` release and `TASGNSS` `v0.1.6` (set `rtklib=demo5` before running scripts to switch to the RTKLIB demo5 `v2.5.1` backend).
- **Full Windows path support** via `pyrtklib` / `pyrtklib5` `0.3.0` and `TASGNSS` `v0.1.6`: forward slashes (`/`), backslashes (`\`), wildcard ephemeris patterns, Chinese / non-ASCII Unicode directories, and paths longer than `260` characters work out of the box on Windows.
- Fixed `baseline.py` goGPS weighting so statistical inverse-variance weights are applied once (`weight=tas.gogps_weight(...)` on `TASGNSS >= 0.1.6`, or `w=np.sqrt(tas.goGPSW(...))` on earlier versions), added configurable `"gogps_model"` (`"paper"` `a=20` default or `"matlab"` `a=30`), and skipped unconverged/rank-deficient epochs cleanly.

> Looking for earlier release notes (`2024`–`2025`)? See [**CHANGELOG.md**](https://github.com/ebhrz/TDL-GNSS/blob/main/CHANGELOG.md).

---

## Dataset & Sensor Kit

- **Benchmark Dataset**: [`KLTDataset`](https://github.com/ebhrz/KLTDataset) provides urban GNSS observation subsets (`KLT1`, `KLT2`, `KLT3`) with LOS/NLOS labels and 100 Hz ground truth.
- **Sensor Kit & Multimodal Data**: For hardware details, see the [UrbanNav dataset](https://github.com/IPNL-POLYU/UrbanNavDataset). Additional sensor recordings (camera, LiDAR, IMU ROS bags) are available in [this Dropbox folder](https://www.dropbox.com/scl/fo/qbijzmzr2iorsirwb902p/ADZzlbG8SLhG94VvnFSwIgg?rlkey=mup7s7ot1yg0qhwygdp4cxztw&st=l9s3lc44&dl=0).
- **Core GNSS Solvers**: Reusable positioning and preprocessing utilities live in [`TASGNSS`](https://github.com/PolyU-TASLAB/TASGNSS).

---

## Framework

### Training

![Training Process](image/train_process.png)

The network takes **C/N0**, **elevation angle**, **azimuth**, **GNSS constellation one-hot encoding**, and **pseudorange residuals** from an equal-weight least squares solution as inputs, predicting pseudorange corrections and observation weights that feed directly into the differentiable WLS solver. Positioning loss against ground truth is backpropagated end-to-end.

### Prediction

![Prediction Process](image/predict_process.png)

During inference, the trained network predicts corrections and weights per epoch and outputs the final WLS position estimate.

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/ebhrz/TDL-GNSS.git
   cd TDL-GNSS
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### Link `KLTDataset`

```bash
ln -s /path/to/your/KLTDataset ./KLTDataset
```

Example configurations are provided in `config/` (`config/train.json` and `config/test_klt1.json`).

### 1. Preprocess

Precompute satellite positions, atmosphere corrections, and features once (making subsequent training **10x faster**):

```bash
python3 preprocess.py config/train.json
python3 preprocess.py config/test_klt1.json
```

This writes `preprocess.pkl` into each configuration's `save_path`.

### 2. Train

```bash
python3 train.py config/train.json
```

### 3. Evaluate

```bash
python3 evaluate.py config/test_klt1.json [model_path]
```

Run `preprocess.py` first for any new dataset. `model_path` is optional and overrides `"model_path"` in the config JSON when provided.

### 4. Baseline (goGPS Weighting)

```bash
python3 baseline.py config/test_klt1.json
```

Defaults to the paper calibration (`"gogps_model": "paper"`, `a=20`). Set `"gogps_model": "matlab"` in the JSON config to use the legacy goGPS MATLAB combined SNR/elevation profile (`a=30`) with `TASGNSS >= 0.1.6`. Both apply statistical inverse-variance weighting once. Regenerate `preprocess.pkl` if an older cache contains elevations computed from a failed initial position.

---

## Configuration

### Custom (DIY) Dataset

```json
{
    "mode": "predict",
    "prefix": "data",
    "obs": [
        "whampoa_0521/UrbanNav-HK-Deep-Urban-1.ublox.f9p.obs",
        "whampoa_0521/hksc141g.21*"
    ],
    "gt": "whampoa_0521/gt.csv",
    "start_utc": 1621578528,
    "end_utc": 1621580061,
    "loss_type": "3d",
    "save_path": "result/whampoa_0521",
    "model_path": "result/0610klt3/model/2025-07-30_21_38/multinet_3d.pth",
    "device": "cpu",
    "batch": 50,
    "epoch": 80
}
```

- `mode`: `"train"` or `"predict"`.
- `prefix`: Root data directory for `obs` and `gt`.
- `obs`: List of RINEX paths — the first entry is the rover observation file, and remaining entries (wildcards supported) are navigation/ephemeris files.
- `gt`: Ground-truth CSV (`timestamp,latitude,longitude,height,roll,pitch,yaw`).
- `start_utc` / `end_utc`: Desired UTC UNIX timestamp window.
- `loss_type`: `"2d"` (horizontal loss) or `"3d"` (3D positioning loss).
- `save_path`: Output directory for `preprocess.pkl`, checkpoints, and evaluation results.
- `model_path`: Checkpoint used during `"predict"` mode (can be overridden on the CLI).
- `device`: `"cpu"` (default; often faster than GPU for sequential epoch WLS solves) or `"cuda"`.
- `epoch`: Number of training epochs (typically `< 100` for good generalization).

### `KLTDataset`

`KLTDataset` ships its own subdataset metadata files, so list them under `"datasets"` and ensure `"prefix"` contains `"KLT"`:

```json
{
    "mode": "train",
    "prefix": "KLTDataset",
    "datasets": [
        "KLTDataset/config/0610_klt3_404.json"
    ],
    "loss_type": "3d",
    "save_path": "result/0610klt3",
    "device": "cpu"
}
```

---

## Training Tips

1. **Receiver-Specific Normalization**: Input normalization statistics depend on receiver characteristics (e.g., u-blox F9P vs. smartphone GNSS), so models transfer best across similar receivers.
2. **Initial Position Guess**: Avoid initializing WLS at `(0, 0, 0)` during training to prevent abrupt geometry Jacobian jumps; an equal-weight WLS initial guess is much more stable.
3. **Hybrid Network Epochs**: Joint bias + weight networks converge faster than single-branch networks (~100 epochs recommended on `KLT3` to avoid overfitting).
4. **Windows Users**: With `pyrtklib >= 0.3.0` and `tasgnss >= 0.1.6`, Windows paths support forward slashes (`/`), Chinese / non-ASCII Unicode names, and extended paths (`>260` characters) natively without manual escaping. Only if running legacy `pyrtklib <= 0.2.7` with `tasgnss <= 0.1.5`, replace `/` with `\\` in wildcard ephemeris paths.

---

## Citation

If you find this framework useful in your research, please consider citing our paper:

```latex
@ARTICLE{10965937,
  author={Hu, Runzhi and Xu, Penghui and Zhong, Yihan and Wen, Weisong},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  title={pyrtklib: An Open-Source Package for Tightly Coupled Deep Learning and GNSS Integration for Positioning in Urban Canyons},
  year={2025},
  volume={26},
  number={7},
  pages={10652-10662},
  doi={10.1109/TITS.2025.3552691}
}
```

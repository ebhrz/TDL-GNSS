# Changelog

All notable historical changes and announcements for `TDL-GNSS` are archived in this file.

---

## 2026.12 — `pyrtklib` / `pyrtklib5` `v0.3.0` & `TASGNSS` `v0.1.6` Upgrade

- Upgraded underlying stack compatibility to `pyrtklib` / `pyrtklib5` `v0.3.0` (`Python 3.8–3.14`, zero-copy NumPy, bounds-checked `CArray`, and full Windows Unicode / long-path / `pathlib.Path` support) and `TASGNSS` `v0.1.6`.
- Fixed `baseline.py` goGPS statistical weighting so inverse-variance weights are applied once (`weight=tas.gogps_weight(...)` on `TASGNSS >= 0.1.6`, or `w=np.sqrt(tas.goGPSW(...))` on earlier versions), added configurable `"gogps_model"` (`"paper"` `a=20` default or `"matlab"` `a=30`), and skipped unconverged or rank-deficient epochs cleanly.

---

## 2025.09.15

- Published *pyrtklib: An Open-Source Package for Tightly Coupled Deep Learning and GNSS Integration for Positioning in Urban Canyons* in *IEEE Transactions on Intelligent Transportation Systems* (Vol. 26, No. 7, pp. 10652–10662, 2025, DOI: `10.1109/TITS.2025.3552691`).
- Rebuilt `TDL-GNSS` atop [`TASGNSS`](https://github.com/PolyU-TASLAB/TASGNSS) with cached preprocessing (`10x` faster training), azimuth and GNSS constellation one-hot input features, and native [`KLTDataset`](https://github.com/ebhrz/KLTDataset) + custom dataset configuration support.

## 2024.10.25

- Open-sourced the complete [`KLTDataset`](https://github.com/ebhrz/KLTDataset) benchmark with LOS/NLOS labels and multi-sensor data.

# Wildfire Susceptibility & 3-Tier Operational Early-Warning Pipeline (Nainital District, Western Himalaya)

[![Python 3.10–3.12+](https://img.shields.io/badge/Python-3.10%E2%80%933.12%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Google Earth Engine](https://img.shields.io/badge/Google%20Earth%20Engine-Multi--Sensor-4285F4?logo=googleearth&logoColor=white)](01_gee_data_extraction.ipynb)
[![Keras 3 + Scikit-Learn](https://img.shields.io/badge/Ensemble-DNN%20Stacking%20%2B%20XAI-D00000?logo=keras&logoColor=white)](03_novel_forty_spatial_cv.ipynb)
[![Baseline Paper DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.eti.2024.103655-007EC6)](https://doi.org/10.1016/j.eti.2024.103655)
[![ForTy v1 Dataset DOI](https://img.shields.io/badge/DOI-10.1038%2Fs41597--026--08299--5-2EA44F)](https://doi.org/10.1038/s41597-026-08299-5)
[![Security Policy](https://img.shields.io/badge/Security-SHA256%20Verified%20%26%20Hardened-success)](SECURITY.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Project Description:**  
> An end-to-end, leak-free geospatial machine learning, Explainable AI (**SHAP + LIME**), and **3-Tier Operational Wildfire Early-Warning Pipeline** for **Nainital District, Uttarakhand (Western Himalaya, India)**. This project extends the Western Himalayan ensemble susceptibility framework of [**Hang et al. (2024)**](https://doi.org/10.1016/j.eti.2024.103655) (*Environmental Technology & Innovation*) by integrating the 10-meter global **Forest Typology (`ForTy v1`)** satellite embedding dataset introduced by [**Neumann et al. (2026)**](https://doi.org/10.1038/s41597-026-08299-5) (*Scientific Data*), Sentinel-2 pre-monsoon canopy moisture/greenness indices (`NDVI`, `NDMI`), spatial block cross-validation, out-of-time 2024–2026 NASA FIRMS validation, zero-shot cross-district transfer to Almora District, and optimal ridge watchtower siting.

<p align="center">
  <img src="outputs/phase5_operational/fig6_real_map_3tier_zones.png" alt="Nainital District 3-Tier Wildfire Operational Zone Map" width="92%">
</p>

---

## Table of Contents

1. [Foundational Research Papers & Scientific Lineage](#1-foundational-research-papers--scientific-lineage)
2. [Methodological Advances Over Prior Literature](#2-methodological-advances-over-prior-literature)
3. [End-to-End 5-Phase Pipeline Architecture](#3-end-to-end-5-phase-pipeline-architecture)
4. [Multi-Sensor Predictor Stack & VIF Screening (14 Features)](#4-multi-sensor-predictor-stack--vif-screening-14-features)
5. [Verified Experimental Results & Benchmarks](#5-verified-experimental-results--benchmarks)
6. [Explainable AI (SHAP & LIME) & 3-Tier Operational Outputs](#6-explainable-ai-shap--lime--3-tier-operational-outputs)
7. [Repository Structure](#7-repository-structure)
8. [Installation, Security & Reproducible Execution](#8-installation-security--reproducible-execution)
9. [Citations & BibTeX](#9-citations--bibtex)
10. [License](#10-license)

---

## 1. Foundational Research Papers & Scientific Lineage

This project is directly built upon and synthesizes two peer-reviewed research works:

1. **Baseline Western Himalayan Susceptibility & XAI Methodology**  
   **Hang, H. T., Mallick, J., Alqadhi, S., Bindajam, A. A., & Abdo, H. G. (2024).**  
   *Exploring forest fire susceptibility and management strategies in Western Himalaya: Integrating ensemble machine learning and explainable AI for accurate prediction and comprehensive analysis.*  
   **Environmental Technology & Innovation**, 35, 103655.  
   DOI: [https://doi.org/10.1016/j.eti.2024.103655](https://doi.org/10.1016/j.eti.2024.103655)  
   *Contribution to this project:* Established the Nainital District study region, the 9 baseline topographic/climatic/hydrological/road-proximity conditioning factors, iterative Variance Inflation Factor ($\text{VIF} < 10$) multicollinearity filtering, and the 4-tree + Deep Neural Network (DNN) ensemble stacking benchmark replicated in **Phase 2** (`02_baseline_replication.ipynb`).

2. **10-Meter Global Forest Typology (`ForTy v1`) Remote Sensing Dataset**  
   **Neumann, M., Raichuk, A., Potapov, P., Lesiv, M., Overlan, M., Rey, M., Rajakumar, R., Conserva, M., Stanimirova, R., Sims, M. J., Carter, S., Goldman, E., Jiang, Y., Scheibenreif, L., Georgieva, I., Shchepashchenko, M., Fritz, S., Clinton, N., Stanton, C., Morris, D., et al. (2026).**  
   *Global forest typology at 10-meter resolution for forest and land-use monitoring.*  
   **Scientific Data**, 13(1), 1434.  
   DOI: [https://doi.org/10.1038/s41597-026-08299-5](https://doi.org/10.1038/s41597-026-08299-5)  
   *Contribution to this project:* Provided the 10-meter resolution **Forest Typology (`ForTy v1`, 2020 baseline)** per-class relative confidence layers via Google Earth Engine (`projects/nature-trace/assets/forest_typology/forest_typology_2020_v1_0_collection`), enabling structural differentiation between **Primary Forest**, **Naturally Regenerating Forest** (such as fire-adapted *Pinus roxburghii* / Chir Pine stands), **Plantation Forest**, and **Tree Crops / Agroforestry** in **Phases 1, 3, 4, and 5**.

---

## 2. Methodological Advances Over Prior Literature

| Dimension | Baseline Study ([Hang et al., 2024](https://doi.org/10.1016/j.eti.2024.103655)) | This Project (Hybrid `ForTy v1` + 3-Tier Operational Pipeline) |
| :--- | :--- | :--- |
| **Vegetation & Fuel Structure** | Topographic, climatic, ET & road distance only (no fine-scale forest typology or live fuel moisture) | Integrates 10 m **ForTy v1** forest typology ([Neumann et al., 2026](https://doi.org/10.1038/s41597-026-08299-5)) + Sentinel-2 dry-season `NDVI` & `NDMI` (14 VIF-clean predictors) |
| **Meta-Learner & Validation** | Random train/test split; vulnerable to spatial autocorrelation inflation | Strict **Out-of-Fold (OOF)** leak-free DNN stacking + **5-Fold Spatial Block CV** (`GroupKFold` & `StratifiedGroupKFold`) |
| **Temporal & Spatial Generalization** | Single-period in-district evaluation (2001–2021) | **Out-of-Time validation** on unseen **2024–2026** FIRMS fires (**86.96%** capture) + **Zero-Shot & Few-Shot transfer** to unseen **Almora District** (**97.83%** fire recall) |
| **Explainable AI (XAI)** | Tree-level SHAP; pixel-level local explanations omitted | Full end-to-end stacking **KernelSHAP**, 3D ecological interaction surfaces, and **4-case pixel-level LIME** diagnostics |
| **Decision Thresholding** | Default symmetric threshold ($P = 0.50$) | Calibrated **Youden's $J$ ($P = 0.5914$)**, **Max $F_1$ ($P = 0.4900$)**, and **Cost-Sensitive $F_2$ ($P = 0.5500$)** operating regimes |
| **Operational Deployment** | Static susceptibility map only | **3-Tier Operational Prototype**: (1) Dynamic heat/dryness danger modulation, (2) Live FIRMS/VIIRS thermal overlay, (3) Uncertainty-aware ridge watchtower siting (`T1`–`T10`) |

---

## 3. End-to-End 5-Phase Pipeline Architecture

```mermaid
flowchart LR
    subgraph P1["Phase 1: Multi-Sensor GEE Extraction"]
        A1["SRTM 30m + CHIRPS/ERA5/MOD16 + GRIP4 Roads"]
        A2["ForTy v1 10m Forest Typology (Neumann et al., 2026)"]
        A3["Sentinel-2 Pre-Monsoon NDVI & NDMI + NASA FIRMS"]
    end

    subgraph P2["Phase 2: Baseline Replication"]
        B1["9 Baseline Factors (Hang et al., 2024)"]
        B2["VIF < 10 Filter (8 Features) + OOF DNN Stack (AUC 0.9711)"]
    end

    subgraph P3["Phase 3: Hybrid Ablation & Spatial CV"]
        C1["3-Tier Ablation (8 -> 12 -> 14 VIF-Clean Features)"]
        C2["5-Fold Random & Spatial Block CV + Threshold Tuning"]
        C3["Production Ensemble (AUC 0.9736) + TreeSHAP"]
    end

    subgraph P4["Phase 4: District GIS & Transferability"]
        D1["50,000-Pixel Nainital Grid + FAO GAUL Clipping (GeoTIFF/HTML)"]
        D2["2024-2026 Out-of-Time Validation & Almora Domain Adaptation"]
    end

    subgraph P5["Phase 5: XAI & 3-Tier Operational System"]
        E1["End-to-End Stack KernelSHAP + 3D Interactions + 4-Case LIME"]
        E2["Tier 1 Dynamic Danger + Tier 2 Thermal + Tier 3 Watchtowers (T1-T10)"]
    end

    P1 --> P2 --> P3 --> P4 --> P5
```

---

## 4. Multi-Sensor Predictor Stack & VIF Screening (14 Features)

From an initial 3,000 stratified fire/non-fire inventory (1,500 high-confidence NASA FIRMS fire points and 1,500 non-fire points outside a 2 km exclusion buffer, yielding **2,914 valid multi-sensor samples**: 1,471 fire / 1,443 non-fire), 16 candidate bands were extracted and screened:
* `Aridity_Index` dropped during iterative multicollinearity screening ($\text{VIF} = 15.57 \ge 10$).
* `ForTy_Planted` dropped due to zero spatial variance across Nainital District.
* All **14 retained hybrid predictors** satisfy strict multicollinearity bounds ($\max \text{VIF} = 7.56 < 10$):

| # | Predictor | Category | Source / GEE Asset | Native Res. | Hybrid VIF | Mean \|SHAP\| |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: |
| 1 | `Annual_Rainfall` | Climatic | UCSB-CHG CHIRPS Daily / TerraClimate (2001–2021) | ~4–5 km | 1.66 | **1.4256** |
| 2 | `Elevation` | Topographic | USGS SRTM (`USGS/SRTMGL1_003`) | 30 m | 5.25 | **0.8604** |
| 3 | `Temperature` | Climatic | ECMWF ERA5-Land / TerraClimate (2001–2021) | ~4–9 km | 7.56 | **0.5114** |
| 4 | `ET` | Hydrological | MODIS `MOD16A2GF` / TerraClimate Evapotranspiration | 500 m | 1.55 | **0.3248** |
| 5 | `NDMI` | Fuel Moisture | Sentinel-2 SR (`COPERNICUS/S2_SR_HARMONIZED`, Mar–May) | 10–20 m | 4.74 | **0.2348** |
| 6 | `Wind_Speed` | Climatic | ECMWF ERA5-Land 10 m Wind / TerraClimate | ~4–9 km | 3.08 | **0.2303** |
| 7 | `DFR_km` | Anthropogenic | GRIP4 South-East Asia Road Euclidean Distance | 30–90 m | 1.09 | **0.2303** |
| 8 | `NDVI` | Live Biomass | Sentinel-2 SR (`COPERNICUS/S2_SR_HARMONIZED`, Mar–May) | 10 m | 5.95 | **0.1766** |
| 9 | `Slope` | Topographic | Derived from USGS SRTM 30 m DEM | 30 m | 2.48 | **0.1406** |
| 10 | `Aspect` | Topographic | Derived from USGS SRTM 30 m DEM | 30 m | 1.03 | **0.1318** |
| 11 | `ForTy_Primary` | Forest Typology | **ForTy v1** Primary Forest ([Neumann et al., 2026](https://doi.org/10.1038/s41597-026-08299-5)) | **10 m** | 2.05 | **0.1228** |
| 12 | `ForTy_NatReg` | Forest Typology | **ForTy v1** Naturally Regenerating Forest ([Neumann et al., 2026](https://doi.org/10.1038/s41597-026-08299-5)) | **10 m** | 3.11 | **0.1096** |
| 13 | `ForTy_Plantation` | Forest Typology | **ForTy v1** Plantation Forest ([Neumann et al., 2026](https://doi.org/10.1038/s41597-026-08299-5)) | **10 m** | 2.81 | **0.0702** |
| 14 | `ForTy_TreeCrop` | Forest Typology | **ForTy v1** Tree Crops & Agroforestry ([Neumann et al., 2026](https://doi.org/10.1038/s41597-026-08299-5)) | **10 m** | 1.05 | **0.0031** |

---

## 5. Verified Experimental Results & Benchmarks

### 5.1 Model-Wise Performance & Out-of-Time Capture (Nainital District)

Upgrading from the 8-feature baseline (`ROC-AUC = 0.9711`, `F1 = 0.9106`) to the **14-feature Hybrid DNN Stacking Ensemble** improves cross-validated discrimination to **`ROC-AUC = 0.9736`** (`F1 = 0.9154` at $P = 0.50$; `F1 = 0.9166`, `Kappa = 0.8346` at Youden's $J = 0.5914$):

| Model | Inputs | 5-Fold AUC | 5-Fold F1 | 2024–2026 Capture ($P \ge 0.50$) | 2024–2026 Capture ($P \ge 0.5914$) | District High + Very High ($P \ge 0.60$) | Key Hyperparameters |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random Forest** | 14 VIF Features | 0.9687 | 0.9100 | **100.00%** | 73.91% | 50.34% | `trees=300, depth=12, min_split=5` |
| **XGBoost** | 14 VIF Features | 0.9730 | **0.9164** | 82.61% | **82.61%** | 66.04% | `trees=300, depth=6, lr=0.05, sub=0.8` |
| **GBM** | 14 VIF Features | 0.9670 | 0.9098 | 73.91% | 65.22% | 47.53% | `trees=250, depth=5, lr=0.05` |
| **AdaBoost** | 14 VIF Features | 0.7857 | 0.7509 | 91.30% | 47.83% | 0.00% | `trees=200, lr=0.1` |
| **DNN Stacking (Hybrid)** | **4 OOF Base Probs** | **0.9736** | **0.9154** | **86.96%** | **82.61%** | **72.94%** | Keras MLP (`32 -> BN -> Drop -> 16 -> Drop -> Sigmoid`) |

<p align="center">
  <img src="outputs/phase5_operational/fig7_modelwise_3d_terrain_heatmaps.png" alt="Model-Wise 3D Wildfire Susceptibility Terrain Heatmaps" width="94%">
</p>

### 5.2 Cost-Sensitive Operating Thresholds (`table1_threshold_operating_points.csv`)

| Operating Regime | Threshold ($P$) | Training Recall (%) | $F_1$-Score | $F_2$-Score | Unseen 2024–2026 Fire Capture (%) | District Alert Area (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Default Symmetric Cutoff ([Hang et al., 2024](https://doi.org/10.1016/j.eti.2024.103655)) | `0.5000` | 99.93% | 0.9932 | 0.9969 | **86.96%** | 84.65% |
| **Youden's $J$ Balanced Cutoff** | **`0.5914`** | **99.86%** | **0.9973** | **0.9981** | **82.61%** | **73.78%** |
| Max $F_1$-Score Cutoff | `0.4900` | 100.00% | 0.9929 | 0.9972 | **86.96%** | 85.50% |
| **Cost-Sensitive Max $F_2$ Cutoff ($2\times$ Recall)** | **`0.5500`** | **99.93%** | **0.9969** | **0.9984** | **82.61%** | **78.35%** |
| High-Precision Patrol Target ($\ge 95\%$ Recall) | `0.8900` | 95.51% | 0.9764 | 0.9635 | 60.87% | 42.46% |

### 5.3 Official District Susceptibility Zoning, Temporal Validation & Cross-District Transfer

* **FAO GAUL Clipped Nainital District Static Susceptibility (45,616 pixels $\approx 1,966.04\text{ km}^2$ mapped inside ROI):**
  * **Very High ($0.80\text{–}1.00$):** `49.83%` (`979.66 km²`) | **High ($0.60\text{–}0.80$):** `21.28%` (`418.37 km²`) | **Moderate ($0.40\text{–}0.60$):** `19.27%` (`378.76 km²`) | **Low ($0.20\text{–}0.40$):** `8.47%` (`166.54 km²`) | **Very Low ($0.00\text{–}0.20$):** `1.16%` (`22.71 km²`).
* **Out-of-Time Temporal Validation (Unseen 2024–2026 NASA FIRMS Fires, $n = 23$ inside mapped grid):**
  * **82.61%** of unseen 2024–2026 ignitions occur inside predicted `High + Very High` zones (`69.57%` in `Very High` alone; **0.00%** in `Very Low`), with **86.96%** captured at $P \ge 0.50$.
* **Cross-District Spatial Transfer & Domain Adaptation (Almora District, $n = 1,200$ balanced samples):**
  * **Zero-Shot Transfer:** Captures **97.83%** of unseen Almora historical fire occurrences without local retraining, while revealing strong regional covariate shift in background elevation/climatology (`Zero-Shot AUC = 0.4756`).
  * **10% Few-Shot Meta-Learner Fine-Tuning (120 local samples):** Restores cross-district discrimination to `ROC-AUC = 0.5388` while recalibrating non-fire probability saturation via target Z-score re-centering.

<p align="center">
  <img src="outputs/phase4_maps/nainital_2024_2026_temporal_validation.png" alt="Out-of-Time 2024-2026 Temporal Validation" width="46%">
  <img src="outputs/phase4_maps/almora_domain_adaptation_panel.png" alt="Almora Cross-District Domain Adaptation" width="51%">
</p>

---

## 6. Explainable AI (SHAP & LIME) & 3-Tier Operational Outputs

### 6.1 End-to-End Stacking KernelSHAP, 3D Ecological Interactions & 4-Case Pixel LIME

* **Global Stack Attribution (`fig2_end_to_end_stack_shap.png`):** Explains the full composite function (Raw 14 features $\rightarrow$ StandardScaler $\rightarrow$ 4 tree ensembles $\rightarrow$ Keras DNN meta-learner).
* **3D Ecological Response Surfaces (`fig4_3d_ecological_interactions.png`):** Captures nonlinear ignition thresholds across `NDMI × Temperature`, `ForTy_Primary × Elevation`, and `ForTy_NatReg × DFR_km`.
* **Local Pixel-Level LIME (`fig3_lime_4case_diagnostics.png`):** Contrasts local feature drivers across (1) Terai Foothill Hotspot, (2) Upper Chir Pine Ridge, (3) Urban/Lake Safe Zone, and (4) Missed 2024–2026 Ignition.

<p align="center">
  <img src="outputs/phase5_operational/fig2_end_to_end_stack_shap.png" alt="End-to-End DNN Stacking SHAP Summary" width="47%">
  <img src="outputs/phase5_operational/fig3_lime_4case_diagnostics.png" alt="4-Case Pixel-Level LIME Diagnostics" width="49%">
</p>

<p align="center">
  <img src="outputs/phase5_operational/fig4_3d_ecological_interactions.png" alt="3D Ecological Interaction Surfaces" width="96%">
</p>

### 6.2 3-Tier Operational Wildfire Early-Warning System

1. **Tier 1 — Dynamic Pre-Monsoon Fire Danger Surface:** Modulates static DNN stacking log-odds with real-time canopy dryness stress ($\max(0, 0.15 - \text{NDMI})$) and standardized temperature anomalies:
   $$P_{\text{dynamic}} = \sigma\!\left(\operatorname{logit}(P_{\text{static}}) + 0.45\,Z_{\text{temp}} + 1.25\,S_{\text{dryness}}\right)$$
   *(Clipped Nainital District distribution: `50.41%` Very High, `22.21%` High, `18.00%` Moderate, `8.54%` Low, `0.84%` Very Low).*
2. **Tier 2 — Active Satellite Thermal Anomaly Overlay:** Integrates NASA FIRMS / VIIRS 2024–2026 thermal detections over the dynamic hazard surface.
3. **Tier 3 — Uncertainty-Guided Ridge Watchtower & Edge-Camera Siting (`T1`–`T10`):** Optimizes watchtower placement ($\ge 4\text{ km}$ separation, $5\text{ km}$ optical/thermal visibility rings) by combining dynamic fire danger ($0.50$), base-learner epistemic uncertainty $\sigma$ ($0.25$), and $15 \times 15$-window topographic ridge prominence ($0.25$):

| Rank | Site ID | Latitude (°N) | Longitude (°E) | Elevation (m) | Static $P(\text{Fire})$ | Dynamic Danger | Uncertainty ($\sigma$) | Priority Score |
| :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **T1** | `29.305` | `79.681` | 2,045.0 | 0.981 | 0.981 | 0.205 | **0.846** |
| 2 | **T2** | `29.341` | `79.731` | 2,058.0 | 0.979 | 0.977 | 0.226 | **0.833** |
| 3 | **T3** | `29.251` | `79.709` | 2,034.0 | 0.977 | 0.980 | 0.207 | **0.819** |
| 4 | **T4** | `29.471` | `79.395` | 2,408.0 | 0.982 | 0.966 | 0.218 | **0.817** |
| 5 | **T5** | `29.547` | `79.711` | 2,069.0 | 0.984 | 0.983 | 0.225 | **0.808** |
| 6 | **T6** | `29.487` | `79.701` | 2,000.0 | 0.986 | 0.982 | 0.217 | **0.800** |
| 7 | **T7** | `29.517` | `79.305` | 2,348.0 | 0.977 | 0.958 | 0.212 | **0.792** |
| 8 | **T8** | `29.403` | `79.749` | 2,131.0 | 0.971 | 0.959 | 0.201 | **0.785** |
| 9 | **T9** | `29.491` | `79.345` | 2,455.0 | 0.959 | 0.922 | 0.200 | **0.785** |
| 10 | **T10** | `29.257` | `79.749` | 1,974.0 | 0.980 | 0.980 | 0.196 | **0.778** |

---

## 7. Repository Structure

```text
Wildfire-susceptibility-India/
├── 01_gee_data_extraction.ipynb             # Phase 1: 16-band GEE stack (SRTM, Climate, Roads, ForTy v1, Sentinel-2, FIRMS)
├── 02_baseline_replication.ipynb            # Phase 2: Replication of Hang et al. (2024) 8-feature VIF + OOF DNN Stacking
├── 03_novel_forty_spatial_cv.ipynb          # Phase 3: 3-tier ForTy v1 ablation, 5-fold Spatial Block CV & TreeSHAP
├── 04_wildfire_susceptibility_map.ipynb     # Phase 4: 50,000-pixel GeoTIFF/HTML mapping, 2024–2026 OOT & Almora transfer
├── 05_xai_3tier_operational_pipeline.ipynb  # Phase 5: End-to-end KernelSHAP, 4-case LIME, 3D surfaces & 3-tier watchtowers
├── wildfire_security.py                     # SHA-256 artifact verification, safe_mode Keras loader & portable GEE auth
├── data/
│   └── nainital_wildfire_dataset.csv        # Clean 2,914-sample multi-sensor training/evaluation dataset (19 columns)
├── checkpoints/                             # Fault-tolerant GEE extraction & ablation checkpoints (batches + 10 grid strips)
├── models/
│   ├── SHA256SUMS.json                      # Cryptographic SHA-256 integrity manifest for all 15 serialized model files
│   ├── phase2_baseline/                     # Saved 8-feature baseline scaler, 4 tree models (.joblib) & Keras meta-learner
│   └── phase3_novel/                        # Production 14-feature scaler, 4 tree models, Keras meta-learner & thresholds
├── outputs/
│   ├── phase2_baseline/                     # Baseline VIF table, benchmark metrics CSV & ROC curve PNG
│   ├── phase3_novel/                        # Ablation CSV/barplot, spatial blocks map, SHAP beeswarm & dependence plots
│   ├── phase4_maps/                         # 2-band GeoTIFF, 3D draped maps, interactive Folium HTMLs, OOT & Almora results
│   └── phase5_operational/                  # End-to-end SHAP, 4-case LIME, 3D interactions, 3-tier maps & interactive 3D HTML
├── .github/
│   ├── dependabot.yml                       # Automated weekly pip & GitHub Actions security updates
│   └── workflows/ci-security.yml            # Secret scan, Python 3.12 notebook AST check, SHA-256 & pip-audit CI pipeline
├── CITATION.cff                             # GitHub citation metadata referencing Hang et al. (2024) & Neumann et al. (2026)
├── LICENSE                                  # MIT License
├── SECURITY.md                              # Credential hygiene & safe model deserialization policy
├── .env.example                             # Environment template for GEE_PROJECT & WILDFIRE_PROJECT_DIR
└── requirements.txt                         # Complete dependency list with CVE-patched minimum version floors
```

---

## 8. Installation, Security & Reproducible Execution

### 8.1 Environment Setup

```bash
git clone https://github.com/Harish097-afk/Wildfire-susceptibility-India.git
cd Wildfire-susceptibility-India

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 8.2 Configure Google Earth Engine (Zero Hardcoded Credentials)

Phases **2** and **3** (and cached cells of Phases **4** and **5**) run **100% offline** using the checkpointed CSVs in `data/`, `checkpoints/`, and `outputs/`. To re-run live Google Earth Engine queries in Phases **1**, **4**, or **5**, export your registered noncommercial or cloud GEE project ID:

```bash
cp .env.example .env
export GEE_PROJECT="your-registered-gee-project-id"
```

*(On **Google Colab**, store `GEE_PROJECT` in **Colab Secrets** under the key `GEE_PROJECT`; all 5 notebooks auto-detect Colab vs. local execution automatically).*

### 8.3 Verify Model Artifact Integrity (SHA-256)

Before loading serialized `.joblib` or `.keras` models, verify cryptographic checksums against [`models/SHA256SUMS.json`](models/SHA256SUMS.json):

```bash
python3 -c "
import json
from wildfire_security import verify_artifact_sha256
manifest = json.load(open('models/SHA256SUMS.json'))
for path in manifest:
    verify_artifact_sha256(path, '.')
print(f'Verified all {len(manifest)} model artifacts successfully!')
"
```

---

## 9. Citations & BibTeX

If you build upon this pipeline, code, or analysis, please cite this repository together with the two foundational studies that enabled it:

```bibtex
@article{hang2024exploring,
  title   = {Exploring forest fire susceptibility and management strategies in Western Himalaya: Integrating ensemble machine learning and explainable AI for accurate prediction and comprehensive analysis},
  author  = {Hang, Hoang Thi and Mallick, Javed and Alqadhi, Saeed and Bindajam, Ahmed Ali and Abdo, Hazem Ghassan},
  journal = {Environmental Technology \& Innovation},
  volume  = {35},
  pages   = {103655},
  year    = {2024},
  doi     = {10.1016/j.eti.2024.103655},
  url     = {https://doi.org/10.1016/j.eti.2024.103655}
}

@article{neumann2026global,
  title   = {Global forest typology at 10-meter resolution for forest and land-use monitoring},
  author  = {Neumann, Maxim and Raichuk, Anton and Potapov, Peter and Lesiv, Myroslava and Overlan, Matthew and Rey, Maximilien and Rajakumar, Rishi and Conserva, Marco and Stanimirova, Radost and Sims, Michelle J. and Carter, Sarah and Goldman, Elizabeth and Jiang, Yuchang and Scheibenreif, Linus and Georgieva, Ivelina and Shchepashchenko, Maria and Fritz, Steffen and Clinton, Nicholas and Stanton, Charlotte and Morris, Dan and others},
  journal = {Scientific Data},
  volume  = {13},
  number  = {1},
  pages   = {1434},
  year    = {2026},
  doi     = {10.1038/s41597-026-08299-5},
  url     = {https://doi.org/10.1038/s41597-026-08299-5}
}

@software{harish2026wildfire_himalaya,
  title   = {Wildfire Susceptibility \& 3-Tier Operational Early-Warning Pipeline for Nainital District, Western Himalaya},
  author  = {Harish},
  year    = {2026},
  license = {MIT},
  url     = {https://github.com/Harish097-afk/Wildfire-susceptibility-India}
}
```

---

## 10. License

This project is licensed under the **MIT License** — see the [`LICENSE`](LICENSE) file for full terms.


# Wildfire Susceptibility & 3-Tier Operational Early-Warning Pipeline (Nainital District, Western Himalaya)

An end-to-end, leak-free geospatial machine learning, Explainable AI (XAI), and operational wildfire monitoring framework for **Nainital District, Uttarakhand (Western Himalaya)**. Built to resolve spatial leakage, missing fuel/forest layers, omitted LIME diagnostics, and static-only mapping limitations in baseline literature (*Hang et al., 2024*).

## Key Contributions & Verified Results

* **Multi-Sensor Feature Stack:** 2,914 balanced Google Earth Engine (GEE) & NASA FIRMS samples screened via VIF into **14 predictors** (8 baseline climatic/topographic/anthropogenic variables + 4 10 m Google DeepMind `ForTy v1` forest typology bands + 2 Sentinel-2 spectral indices `NDVI`/`NDMI`).
* **Leak-Free DNN Stacking:** Strict Out-of-Fold (OOF) meta-training (Random Forest, XGBoost, GBM, AdaBoost → Keras DNN meta-learner) with Spatial Block Cross-Validation (`StratifiedGroupKFold`), improving CV **ROC-AUC from 0.9711 (baseline) to 0.9736 (hybrid)**.
* **Out-of-Time & Cross-District Generalization:**
  * **Unseen 2024–2026 Nainital Fires (n = 23):** **82.61%** fire capture at Youden's $J = 0.5914$ and **86.96%** at $P = 0.50$.
  * **Zero-Shot Spatial Transfer (Almora District):** **97.83%** fire recall without local retraining.
* **Complete XAI Diagnostics:** End-to-end stacking **KernelSHAP**, 3D ecological interaction surfaces (`NDMI × Temperature`, `ForTy_Primary × Elevation`), and 4-case pixel-level **LIME** local explanations.
* **3-Tier Operational Prototype (FAO GAUL Clipped):**
  * **Tier 1 (Dynamic Fire Danger):** `50.41%` Very High, `22.21%` High, `18.00%` Moderate, `8.54%` Low, `0.84%` Very Low.
  * **Tier 2 (Active Thermal Overlay):** NASA FIRMS / VIIRS 2024–2026 detections.
  * **Tier 3 (Watchtower Siting):** Top 10 optimal ridge watchtowers (`T1`–`T10`) ranked by dynamic danger, epistemic uncertainty ($\sigma$), and terrain prominence with 5 km visibility rings.

## Model-Wise Comparison (Nainital District)

| Model | 5-Fold AUC | 5-Fold F1 | 2024–2026 Capture (P ≥ 0.50) | 2024–2026 Capture (P ≥ 0.59) | District High + Very High (P ≥ 0.60) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.9687 | 0.9100 | 100.00% | 73.91% | 50.34% |
| XGBoost | 0.9730 | 0.9164 | 82.61% | 82.61% | 66.04% |
| GBM | 0.9670 | 0.9098 | 73.91% | 65.22% | 47.53% |
| AdaBoost | 0.7857 | 0.7509 | 91.30% | 47.83% | 0.00% |
| **DNN Stacking (Hybrid)** | **0.9736** | *OOF Stack* | **86.96%** | **82.61%** | **72.94%** |

## Key Visual Outputs

* `outputs/phase5_operational/fig2_end_to_end_stack_shap.png` — End-to-End Stacking SHAP Summary
* `outputs/phase5_operational/fig3_lime_4case_diagnostics.png` — 4-Case Pixel-Level LIME Diagnostics
* `outputs/phase5_operational/fig4_3d_ecological_interactions.png` — 3D Ecological Interaction Surfaces
* `outputs/phase5_operational/fig6_real_map_3tier_zones.png` — Clipped Real-World 3-Tier Operational Zone Map
* `outputs/phase5_operational/fig7_modelwise_3d_terrain_heatmaps.png` — Model-Wise 3D SRTM Terrain Heatmaps
* `outputs/phase5_operational/nainital_3tier_operational_map.html` — Interactive Google Satellite Web Map
* `outputs/phase5_operational/nainital_3d_interactive_heatmap.html` — Interactive 3D Plotly Terrain Heatmap

## Setup

```bash
pip install -r requirements.txt
```

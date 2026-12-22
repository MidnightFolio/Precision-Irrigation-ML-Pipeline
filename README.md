# General Multi-Crop Irrigation Prediction & Dispatch Pipeline

This is a Python machine-learning and rule-based dispatch script that trains a `HistGradientBoostingClassifier` inside a scikit-learn `Pipeline` to predict categorical irrigation need (`Low`, `Medium`, `High`) from `irrigation_prediction.csv`, translates those predictions into guardrailed dispatch volumes, pump hours, and cost estimates, and saves a two-panel summary chart (`general_irrigation_summary.png`).

> **Approximate / Placeholder Parameters Notice:** As noted at the top of the script, **several agronomic multipliers, thresholds, pump specs, and unit costs are baseline approximations—not site-calibrated field measurements**. Update them with soil lab data, local weather feeds, measured pump curves, and current fuel/utility tariffs before deploying to an active farm.

---

## Quick Start

### Requirements

```bash
pip install numpy pandas matplotlib scikit-learn
```

### Run

```bash
python Irrigation_Predictions_Multiple_Crops.py
```

Expected inputs and outputs in the working directory:
- **Input:** `irrigation_prediction.csv` (must include target column `Irrigation_Need` plus `Crop_Type`, `Crop_Growth_Stage`, `Mulching_Used`, `Irrigation_Type`, `Rainfall_mm`, `Field_Area_hectare`, and numeric/categorical features).
- **Console output:** Confusion matrix (`Low`, `Medium`, `High`), classification report (3 decimals), and test-set totals for water volume (`m³`), pump hours (`hr`), and estimated cost.
- **Chart output:** `general_irrigation_summary.png` (confusion matrix on the left, dispatched water volume by crop on the right).

---

## How the Script Works

1. **Feature Split & Preprocessing (`ColumnTransformer`):** Automatically separates numeric (`"numeric"` → `"passthrough"`) and non-numeric (`"categories"` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`) columns.
2. **Stratified Train/Test Split:** Holds out 20% of records (`test_size=0.2`, `random_state=42`, `stratify=targets`) for evaluation.
3. **Model Pipeline (`Pipeline`):** Chains `"preprocess"` and `"classifier_model"` (`HistGradientBoostingClassifier`, `max_iter=300`, `learning_rate=0.06`, `class_weight="balanced"`, `random_state=42`) so transformations stay bound to the training fold.
4. **Guardrailed Dispatch Calculation:**
   - Maps `Prediction_Need` to `BASE_DEPTH_MM`, scales by `STAGE_FACTOR` (defaulting unseen stages to `1.0`) and `MULCH_FACTOR_YES` (when `Mulching_Used == "Yes"`).
   - Zeroes `adjusted_depth` when `Irrigation_Type == "Rainfed"` or `Rainfall_mm >= RAIN_SKIP_THRESHOLD_MM`.
   - Converts depth (`mm`) and area (`ha`) to volume (`1 mm` over `1 ha` = `10 m³`), computes runtime via `PUMP_FLOW_M3_PER_HR`, caps runtime at `MAX_PUMP_HOURS`, recalculates capped volume, and multiplies by `COST_PER_M3`.
5. **Audit & Visualization:** Keeps `Actual_Need` alongside `Prediction_Need` in `dispatch` for offline error analysis and exports `general_irrigation_summary.png`.

---

## Configurable Parameters & Reference Origins

| Constant | Script Value | Unit | Origin / Benchmark Reference | Field Calibration Note |
| :--- | :--- | :--- | :--- | :--- |
| `BASE_DEPTH_MM` | `Low: 0.0`, `Medium: 15.0`, `High: 30.0` | mm | Soil water balance averages; FAO-56 / soil-water calculators show Readily Available Water (RAW) often spans ~35–95 mm at 1 m depth depending on texture and MAD | Replace with site-specific `AWC`, rooting depth, and allowable depletion |
| `STAGE_FACTOR` | `Sowing: 0.90`, `Vegetative: 1.00`, `Flowering: 1.20`, `Harvest: 0.70` | multiplier | Approximated from FAO-56 Table 12 crop coefficient (`Kc`) ranges across growth stages | Swap for per-crop `Kc` curves adjusted for local humidity and wind |
| `MULCH_FACTOR_YES` | `0.85` | multiplier | ~15% evaporation-reduction credit; aligns with FAO-56 (`x0490e0g.htm`) plastic mulch `Kc` reductions (~10–30%) | Separate organic vs. plastic mulch and surface-cover percentage |
| `RAIN_SKIP_THRESHOLD_MM` | `100.0` | mm | Heuristic cutoff; FAO CROPWAT / USDA-SCS effective-rainfall methods and local normals (e.g., Lagos/NiMet) | Switch from seasonal/annual totals to rolling 24–72 h effective rain |
| `PUMP_FLOW_M3_PER_HR` | `40.0` | m³/hr | Pump nameplate/operating discharge (e.g., centrifugal/submersible datasheets such as Pedrollo 50 Hz) | Enter measured discharge at the field's actual operating head |
| `MAX_PUMP_HOURS` | `6.0` | hr | Operational runtime cap (shift length, recharge, fuel, or solar window) | Adjust to duty-cycle, tank/borehole recharge, or daylight limits |
| `COST_PER_M3` | `120.0` | currency/m³ | Local pumping/energy tariff estimate (comparable to ~50 m-head diesel pumping benchmarks in Lagos as of Dec 2026) | Bind to current fuel/electricity tariffs, water fees, and O&M |

---

## Pre-Deployment Caveats

- **Leakage & validation:** High holdout scores on tabular irrigation data should be double-checked for synthetic target rules or leakage using grouped/time-aware cross-validation and `early_stopping=True`.
- **Offline audit column:** `Actual_Need` is included solely for test-set inspection—never feed ground-truth labels into live dispatch decisions.
- **Efficiency & unmet demand:** Capping runtime at `MAX_PUMP_HOURS` clips dispatched volume (`Water_Volume_m3`); log any shortfall (`raw_volume_m3 - capped_volume_m3`) if you need to carry deficits into the next cycle.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# NOTE THAT WE APPROXIMATE SOME OF THESE VALUES!!!!!!
# NOTE THAT WE APPROXIMATE SOME OF THESE VALUES!!!!!!
# NOTE THAT WE APPROXIMATE SOME OF THESE VALUES!!!!!!
# NOTE THAT WE APPROXIMATE SOME OF THESE VALUES!!!!!!
# NOTE THAT WE APPROXIMATE SOME OF THESE VALUES!!!!!!


irrigation_dataset = pd.read_csv("irrigation_prediction.csv")
features = irrigation_dataset.drop(columns=["Irrigation_Need"])
targets = irrigation_dataset["Irrigation_Need"]
#print(targets)

numerical_col = features.select_dtypes(include=[np.number]).columns.tolist()
categories_col = features.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", numerical_col),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories_col)
    ]
)

features_train, features_test, targets_train, targets_test = train_test_split(
    features, targets, test_size=0.2, random_state=42, stratify=targets
)

model = Pipeline([
    ("preprocess", preprocessor),
    ("classifier_model",
        HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42)
     )
])

model.fit(features_train, targets_train)
predictions = model.predict(features_test)

labels = ["Low", "Medium", "High"]
conf_matx = confusion_matrix(targets_test, predictions, labels=labels)
print("===This is a General Multi-Crop Model===")
print("The Confusion Matrix (Low, Medium, High) is:")
print(conf_matx)
print("\nClassification Report:")
print(classification_report(targets_test, predictions, digits=3))


#These guardrails are based on some constants and standards, which can be replaced with actual operational values.

BASE_DEPTH_MM = {"Low": 0.0, "Medium": 15.0, "High": 30.0} # Gotten from Soil Water Balance Average
STAGE_FACTOR = {
    "Sowing": 0.90,
    "Vegetative": 1.00,
    "Flowering": 1.20,
    "Harvest": 0.70
} # These are gotten from a range of values in the FAO-56 Crop Coefficient table at different stages of growth
MULCH_FACTOR_YES = 0.85   #This is Chosen as a rough 15% evaporation-reduction credit
RAIN_SKIP_THRESHOLD_MM = 100.0
PUMP_FLOW_M3_PER_HR = 40.0 #Gotten from the pump
MAX_PUMP_HOURS = 6.0 #This can vary because it depends on the operational limit, the amount of hours it is actually used on the field.
COST_PER_M3 = 120.0 #This is also varying because it's a local cost or electricity used on the pump per m^3 of water its pumps

dispatch = features_test.copy()
dispatch["Actual_Need"] = targets_test.values
dispatch["Prediction_Need"] = predictions

base_depth = dispatch["Prediction_Need"].map(BASE_DEPTH_MM)
stage_multiplier = dispatch["Crop_Growth_Stage"].map(STAGE_FACTOR).fillna(1.0)
mulch_multiplier = np.where(dispatch["Mulching_Used"] == "Yes", MULCH_FACTOR_YES, 1.0)

adjusted_depth = base_depth * stage_multiplier * mulch_multiplier
skip_feed = (dispatch["Irrigation_Type"] == "Rainfed") | (
        dispatch["Rainfall_mm"] >= RAIN_SKIP_THRESHOLD_MM
)
adjusted_depth = np.where(skip_feed, 0.0, adjusted_depth)

raw_volume_m3 = adjusted_depth * dispatch["Field_Area_hectare"] * 10.0
raw_pump_hours = raw_volume_m3 / PUMP_FLOW_M3_PER_HR
capped_pump_hours = np.minimum(raw_pump_hours, MAX_PUMP_HOURS)
capped_volume_m3 = capped_pump_hours * PUMP_FLOW_M3_PER_HR
est_cost = capped_volume_m3 * COST_PER_M3

dispatch["Adjusted_Depth_mm"] = np.round(adjusted_depth, 2)
dispatch["Water_Volume_m3"] = np.round(capped_volume_m3, 1)
dispatch["Estimated_Pump_Hours"] = np.round(capped_pump_hours, 2)
dispatch["Estimated_Cost"] = np.round(est_cost, 0)

print(f"\nTotal Test Water Volume (m3): {dispatch['Water_Volume_m3'].sum():,.1f}")
print(f"Total Test Pump Hours (hr): {dispatch['Estimated_Pump_Hours'].sum():,.1f}")
print(f"Total Test Estimated Cost: {dispatch['Estimated_Cost'].sum():,.0f}")

crop_water = (
    dispatch.groupby("Crop_Type")["Water_Volume_m3"].sum().sort_values(ascending=True)
)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
fig.suptitle(
    "General Irrigation Model: Evaluation and Water Dispatch (Test Set, n=2,000)",
    fontweight="bold"
)
display = ConfusionMatrixDisplay(confusion_matrix=conf_matx, display_labels=labels)
display.plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("General Actual against Predicted Irrigation_Need")

axes[1].barh(crop_water.index, crop_water.values, color="#2b7bba")
axes[1].set_xlabel("Dispatched Water Volume (m³)")
axes[1].set_title("Water Volume by Crop After Guardrails")
axes[1].grid(axis="x", linestyle="--", alpha=0.4)


plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("general_irrigation_summary.png", dpi=150)
plt.show()
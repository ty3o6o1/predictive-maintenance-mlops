import hashlib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("predictive-maintenance")
MODEL_ADI = "predictive-maintenance-rf"

# 1. Veri hazirligi ve MD5
CSV_YOLU = "data/raw/ai4i2020.csv"
with open(CSV_YOLU, "rb") as f:
    data_md5 = hashlib.md5(f.read()).hexdigest()

data = pd.read_csv(CSV_YOLU)
data_model = data.drop(columns=["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]).rename(columns={
    "Type": "type",
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure"
})

data_model["type"] = data_model["type"].map({"L": 0, "M": 1, "H": 2})
data_model["power_w"] = data_model["torque"] * data_model["rotational_speed"] * (2 * np.pi / 60)
data_model["temp_diff_k"] = data_model["process_temperature"] - data_model["air_temperature"]

X = data_model.drop(columns=["machine_failure"])
y = data_model["machine_failure"]
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. Hucre A: Aday A (F1 kazanani) -> v1
model_a = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=200, max_depth=20, class_weight=None, random_state=42, n_jobs=-1))
])
model_a.fit(x_train, y_train)

with mlflow.start_run(run_name="RF_A_f1_registry"):
    y_pred_a = model_a.predict(x_test)
    metrikler_a = {
        "accuracy": float(accuracy_score(y_test, y_pred_a)),
        "precision": float(precision_score(y_test, y_pred_a, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred_a)),
        "f1": float(f1_score(y_test, y_pred_a))
    }
    mlflow.log_metrics(metrikler_a)
    mlflow.set_tag("data_md5", data_md5)
    mlflow.sklearn.log_model(
        sk_model=model_a,
        name="model",
        input_example=x_test.head(5),
        registered_model_name=MODEL_ADI,
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )
print("Aday A (v1) kaydedildi:", metrikler_a)

# 3. Hucre B: Aday B (Recall kazanani) -> v2
model_b = Pipeline([
    ("scaler", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1))
])
model_b.fit(x_train, y_train)

with mlflow.start_run(run_name="RF_B_Recall_registry"):
    y_pred_b = model_b.predict(x_test)
    metrikler_b = {
        "accuracy": float(accuracy_score(y_test, y_pred_b)),
        "precision": float(precision_score(y_test, y_pred_b, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred_b)),
        "f1": float(f1_score(y_test, y_pred_b))
    }
    mlflow.log_metrics(metrikler_b)
    mlflow.set_tag("data_md5", data_md5)
    mlflow.sklearn.log_model(
        sk_model=model_b,
        name="model",
        input_example=x_test.head(5),
        registered_model_name=MODEL_ADI,
        skops_trusted_types=["sklearn.tree._tree.Tree"]
    )
print("Aday B (v2) kaydedildi:", metrikler_b)

# 4. Hucre C: Etiketleri (alias) yapistir
client = MlflowClient()
client.set_registered_model_alias(MODEL_ADI, "champion", "1")
client.set_registered_model_alias(MODEL_ADI, "challenger", "2")
print("Etiketler yapistirildi: v1=@champion, v2=@challenger")

# 5. Hucre D: Sampiyonu yukle ve dogrula
yuklu = mlflow.sklearn.load_model(f"models:/{MODEL_ADI}@champion")
print("DOGRULAMA - Yuklenen @champion recall skoru:", recall_score(y_test, yuklu.predict(x_test)))

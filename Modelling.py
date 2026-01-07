# ============================================================
# Full pipeline + SHAP (XGB + BASE ANN only)
# - Train: RF (Trial and Error), XGB (early stopping), ANN (scaled + early stopping)
# - SHAP global: XGB (TreeExplainer), ANN (GradientExplainer)
# - Meta-ANN stacking: 5-fold CV
# ============================================================

import os, warnings, random
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.losses import MeanSquaredLogarithmicError

# -----------------------------
# Reproducibility
# -----------------------------
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# -----------------------------
# Helpers
# -----------------------------
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def evaluate(model_name, y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    r  = float(rmse(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    print(f"\n{model_name}")
    print(f"MAE : {mae:.6f}")
    print(f"RMSE: {r:.6f}")
    print(f"R2  : {r2:.6f}")
    return mae, r, r2

def new_fig(title, xlabel=None, ylabel=None):
    fig = plt.figure()
    ax = plt.gca()
    ax.set_title(title)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    plt.tight_layout()
    return fig, ax

# Store plot makers and call them at the end
PLOT_JOBS = []

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv("flood.csv")
TARGET_COL = "FloodProbability"

X = df.drop(columns=[TARGET_COL]).copy()
y = df[TARGET_COL].copy()

X["orig_index"] = np.arange(len(df))
feature_cols = [c for c in X.columns if c != "orig_index"]

# -----------------------------
# Train / Val / Test split (60/20/20)
# -----------------------------
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=RANDOM_SEED
)

idx_train = X_train["orig_index"].values
idx_val   = X_val["orig_index"].values
idx_test  = X_test["orig_index"].values

X_train_f = X_train[feature_cols]
X_val_f   = X_val[feature_cols]
X_test_f  = X_test[feature_cols]

# ============================================================
# 1) RANDOM FOREST — Trial and Error
# ============================================================
print("\n=== Random Forest: Trial-and-Error (Train vs Validation RMSE) ===")

rf_configs = [
    {"n_estimators": 50,   "max_depth": 5,  "min_samples_split": 10, "min_samples_leaf": 5},
    {"n_estimators": 100,  "max_depth": 5,  "min_samples_split": 10, "min_samples_leaf": 5},
    {"n_estimators": 150,  "max_depth": 8,  "min_samples_split": 10, "min_samples_leaf": 5},
    {"n_estimators": 200,  "max_depth": 8,  "min_samples_split": 10, "min_samples_leaf": 5},
    {"n_estimators": 300,  "max_depth": 10, "min_samples_split": 6,  "min_samples_leaf": 3},
    {"n_estimators": 500,  "max_depth": 15, "min_samples_split": 4,  "min_samples_leaf": 2},
    {"n_estimators": 700,  "max_depth": 20, "min_samples_split": 2,  "min_samples_leaf": 1},
    {"n_estimators": 1000, "max_depth": 25, "min_samples_split": 2,  "min_samples_leaf": 1},
]

rf_train_rmse, rf_val_rmse = [], []
best_rf, best_cfg, best_val = None, None, float("inf")

for i, cfg in enumerate(rf_configs, start=1):
    rf = RandomForestRegressor(random_state=RANDOM_SEED, n_jobs=-1, **cfg)
    rf.fit(X_train_f, y_train)

    tr = rmse(y_train, rf.predict(X_train_f))
    va = rmse(y_val,   rf.predict(X_val_f))

    rf_train_rmse.append(tr)
    rf_val_rmse.append(va)

    print(f"Iter {i:02d} | {cfg} -> Train RMSE: {tr:.6f} | Val RMSE: {va:.6f}")

    if va < best_val:
        best_val = va
        best_rf = rf
        best_cfg = cfg

print(f"\nBest RF config: {best_cfg} | Best Val RMSE: {best_val:.6f}")
rf_test_pred = best_rf.predict(X_test_f)
_ = evaluate("Random Forest (Best Trial)", y_test, rf_test_pred)

def plot_rf_trials():
    fig, ax = new_fig(
        "Random Forest Trial-and-Error: Training vs Validation RMSE",
        xlabel="Trial (simple → complex)", ylabel="RMSE"
    )
    ax.plot(range(1, len(rf_train_rmse) + 1), rf_train_rmse, marker="o", label="Train RMSE")
    ax.plot(range(1, len(rf_val_rmse) + 1), rf_val_rmse, marker="o", label="Val RMSE")
    ax.legend()
    plt.tight_layout()

PLOT_JOBS.append(plot_rf_trials)

# ============================================================
# 2) XGBoost — Early stopping (tracks Train/Val RMSE curve)
# ============================================================
print("\n=== XGBoost with Early Stopping ===")

xgb_model = XGBRegressor(
    n_estimators=5000,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    random_state=RANDOM_SEED,
    n_jobs=-1,
    tree_method="hist",
    eval_metric="rmse",
    early_stopping_rounds=50
)

xgb_model.fit(
    X_train_f, y_train,
    eval_set=[(X_train_f, y_train), (X_val_f, y_val)],
    verbose=False
)

print(f"Best score {xgb_model.best_score:.6f}, Best iteration {xgb_model.best_iteration}")
xgb_test_pred = xgb_model.predict(X_test_f)
_ = evaluate("XGBoost (Early Stopping)", y_test, xgb_test_pred)

evals = xgb_model.evals_result()
xgb_train_curve = evals["validation_0"]["rmse"]
xgb_val_curve   = evals["validation_1"]["rmse"]
xgb_best_it = xgb_model.best_iteration

def plot_xgb_curve():
    fig, ax = new_fig(
        "XGBoost Early Stopping (RMSE vs Boosting Rounds)",
        xlabel="Boosting rounds", ylabel="RMSE"
    )
    ax.plot(xgb_train_curve, label="Train RMSE")
    ax.plot(xgb_val_curve, label="Val RMSE")
    ax.axvline(x=xgb_best_it, linestyle="--", label="Best iteration")
    ax.legend()
    plt.tight_layout()

PLOT_JOBS.append(plot_xgb_curve)

# ============================================================
# 3) ANN — Scaled + Early stopping (tracks loss curves)
# ============================================================
print("\n=== ANN with Early Stopping (scaled features) ===")

scaler_base = StandardScaler()
X_train_scaled = scaler_base.fit_transform(X_train_f).astype(np.float32)
X_val_scaled   = scaler_base.transform(X_val_f).astype(np.float32)
X_test_scaled  = scaler_base.transform(X_test_f).astype(np.float32)

y_train_np = np.asarray(y_train, dtype=np.float32)
y_val_np   = np.asarray(y_val, dtype=np.float32)
y_test_np  = np.asarray(y_test, dtype=np.float32)

def build_base_ann(input_dim: int):
    m = Sequential([
        Input(shape=(input_dim,)),
        Dense(160, activation="relu", kernel_initializer="normal"),
        Dropout(0.2),
        Dense(480, activation="relu", kernel_initializer="normal"),
        Dropout(0.2),
        Dense(256, activation="relu", kernel_initializer="normal"),
        Dense(1, activation="linear", kernel_initializer="normal"),
    ])
    m.compile(optimizer=Adam(learning_rate=0.01), loss=MeanSquaredLogarithmicError())
    return m

ann = build_base_ann(X_train_scaled.shape[1])
ann_es = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)

history = ann.fit(
    X_train_scaled, y_train_np,
    validation_data=(X_val_scaled, y_val_np),
    epochs=300, batch_size=64,
    callbacks=[ann_es],
    verbose=0
)

_ = ann.predict(X_train_scaled[:2], verbose=0)

ann_test_pred = ann.predict(X_test_scaled, verbose=0).ravel()
_ = evaluate("ANN (Early Stopping)", y_test_np, ann_test_pred)

ann_loss = history.history["loss"]
ann_val_loss = history.history["val_loss"]

def plot_ann_loss():
    fig, ax = new_fig(
        "ANN Early Stopping (Loss vs Epochs)",
        xlabel="Epochs", ylabel="Loss"
    )
    ax.plot(ann_loss, label="Train Loss")
    ax.plot(ann_val_loss, label="Val Loss")
    ax.legend()
    plt.tight_layout()

PLOT_JOBS.append(plot_ann_loss)

# ============================================================
# SHAP (XGB + BASE ANN only)
# ============================================================
print("\n=== SHAP Analysis (XGBoost + BASE ANN ONLY, reduced samples) ===")

SHAP_CACHE = {}


import shap
shap.initjs()

SHAP_SAMPLES_XGB = min(300, len(X_train_f))
SHAP_SAMPLES_ANN = min(200, len(X_train_f))
BG_SAMPLES_ANN   = min(50,  len(X_train_f))

# ---- XGB SHAP (TreeExplainer) on raw features
X_shap_xgb = X_train_f.sample(n=SHAP_SAMPLES_XGB, random_state=RANDOM_SEED)
xgb_explainer = shap.TreeExplainer(xgb_model)
xgb_vals = xgb_explainer.shap_values(X_shap_xgb)

SHAP_CACHE["xgb_vals"] = xgb_vals
SHAP_CACHE["X_shap_xgb"] = X_shap_xgb

# ---- ANN SHAP (GradientExplainer ONLY) on scaled features (BASE ANN)
X_shap_ann = X_train_f.sample(n=SHAP_SAMPLES_ANN, random_state=RANDOM_SEED)
X_shap_ann_scaled = scaler_base.transform(X_shap_ann[feature_cols]).astype(np.float32)

X_bg = X_train_f.sample(n=BG_SAMPLES_ANN, random_state=RANDOM_SEED)
X_bg_scaled = scaler_base.transform(X_bg[feature_cols]).astype(np.float32)

ann_explainer = shap.GradientExplainer(ann, X_bg_scaled)
ann_vals = ann_explainer.shap_values(X_shap_ann_scaled)
if isinstance(ann_vals, list):
    ann_vals = ann_vals[0]

ann_vals = np.asarray(ann_vals)
if ann_vals.ndim == 3 and ann_vals.shape[-1] == 1:
    ann_vals = ann_vals[..., 0]  # (N,F,1) -> (N,F)

SHAP_CACHE["ann_vals"] = ann_vals
SHAP_CACHE["X_shap_ann_scaled"] = X_shap_ann_scaled
SHAP_CACHE["ann_feature_names"] = feature_cols

# Optional debug print
mean_abs = np.mean(np.abs(ann_vals), axis=0)
mean_abs = np.ravel(mean_abs)
top_idx = np.argsort(mean_abs)[::-1][:5]
for j in top_idx:
    jj = int(j)
    print(f"  {feature_cols[jj]}: {mean_abs[jj]:.6e}")

def plot_shap_all():
    # ---- XGB beeswarm
    plt.figure()
    plt.gca().clear()
    shap.summary_plot(SHAP_CACHE["xgb_vals"], SHAP_CACHE["X_shap_xgb"],
                        show=False, max_display=20)
    plt.gca().set_title("SHAP Summary (XGBoost)")
    plt.tight_layout()

    # ---- XGB bar
    plt.figure()
    plt.gca().clear()
    shap.summary_plot(SHAP_CACHE["xgb_vals"], SHAP_CACHE["X_shap_xgb"],
                        plot_type="bar", show=False, max_display=20)
    plt.gca().set_title("SHAP Feature Importance (XGBoost)")
    plt.tight_layout()

    # ---- ANN beeswarm (scaled features)
    plt.figure()
    plt.gca().clear()
    shap.summary_plot(SHAP_CACHE["ann_vals"],
                        features=SHAP_CACHE["X_shap_ann_scaled"],
                        feature_names=SHAP_CACHE["ann_feature_names"],
                        show=False, max_display=20)
    plt.gca().set_title("SHAP Summary (Base ANN)")
    plt.tight_layout()

    # ---- ANN bar (scaled features)
    plt.figure()
    plt.gca().clear()
    shap.summary_plot(SHAP_CACHE["ann_vals"],
                        features=SHAP_CACHE["X_shap_ann_scaled"],
                        feature_names=SHAP_CACHE["ann_feature_names"],
                        plot_type="bar", show=False, max_display=20)
    plt.gca().set_title("SHAP Feature Importance (BASE ANN)")
    plt.tight_layout()

PLOT_JOBS.append(plot_shap_all)

# ============================================================
# Build in-memory predictions dataset
# ============================================================
pred_train_rfr = best_rf.predict(X_train_f)
pred_train_xgb = xgb_model.predict(X_train_f)
pred_train_ann = ann.predict(X_train_scaled, verbose=0).ravel()

pred_val_rfr = best_rf.predict(X_val_f)
pred_val_xgb = xgb_model.predict(X_val_f)
pred_val_ann = ann.predict(X_val_scaled, verbose=0).ravel()

pred_test_rfr = best_rf.predict(X_test_f)
pred_test_xgb = xgb_model.predict(X_test_f)
pred_test_ann = ann.predict(X_test_scaled, verbose=0).ravel()

pred_df = pd.concat([
    pd.DataFrame({"id": idx_train, "y_true": np.asarray(y_train),
                  "pred_rfr": pred_train_rfr, "pred_xgb": pred_train_xgb, "pred_ann": pred_train_ann}),
    pd.DataFrame({"id": idx_val, "y_true": np.asarray(y_val),
                  "pred_rfr": pred_val_rfr, "pred_xgb": pred_val_xgb, "pred_ann": pred_val_ann}),
    pd.DataFrame({"id": idx_test, "y_true": np.asarray(y_test),
                  "pred_rfr": pred_test_rfr, "pred_xgb": pred_test_xgb, "pred_ann": pred_test_ann}),
], ignore_index=True)

pred_df = pred_df.sort_values("id").reset_index(drop=True)
pred_df["id"] = pred_df.index + 1

# ============================================================
# META-ANN with 5-Fold CV (k=5)
# Inputs: pred_rfr, pred_xgb
# Target: y_true
# ============================================================
print("\n=== Meta-ANN (Stacking) with 5-Fold CV (k=5) ===")

X_meta = pred_df[["pred_rfr", "pred_xgb"]].to_numpy(dtype=np.float32)
y_meta = pred_df["y_true"].to_numpy(dtype=np.float32)

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

def build_meta_ann():
    m = Sequential([
        Input(shape=(2,)),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dropout(0.1),
        Dense(16, activation="relu"),
        Dense(1, activation="linear")
    ])
    m.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
    return m

fold_rows = []
for fold, (tr_idx, va_idx) in enumerate(kf.split(X_meta), start=1):
    scaler_meta = StandardScaler()
    X_tr = scaler_meta.fit_transform(X_meta[tr_idx]).astype(np.float32)
    X_va = scaler_meta.transform(X_meta[va_idx]).astype(np.float32)

    y_tr = y_meta[tr_idx]
    y_va = y_meta[va_idx]

    meta = build_meta_ann()
    meta_es = EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)

    meta.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=300, batch_size=64,
        callbacks=[meta_es],
        verbose=0
    )

    preds = meta.predict(X_va, verbose=0).ravel()
    fold_mae = float(mean_absolute_error(y_va, preds))
    fold_rmse = float(np.sqrt(mean_squared_error(y_va, preds)))
    fold_r2 = float(r2_score(y_va, preds))

    fold_rows.append((fold, fold_mae, fold_rmse, fold_r2))
    print(f"Fold {fold} | MAE={fold_mae:.6f} | RMSE={fold_rmse:.6f} | R2={fold_r2:.6f}")

metrics_df = pd.DataFrame(fold_rows, columns=["fold", "MAE", "RMSE", "R2"])
print("\n===== Meta-ANN (5-Fold CV Average Performance) =====")
print(f"Average MAE : {metrics_df['MAE'].mean():.6f}")
print(f"Average RMSE: {metrics_df['RMSE'].mean():.6f}")
print(f"Average R2  : {metrics_df['R2'].mean():.6f}")

# ============================================================
# SHOW ALL PLOTS AT THE END
# ============================================================
for job in PLOT_JOBS:
    job()
plt.show()

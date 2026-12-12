"""
test_dataset.py
---------------
Script kiểm tra và đánh giá chất lượng dataset cho 3 lớp:
    normal, smoke, spray (tạm bỏ qua vape nếu có).

Dựa trên pipeline đặc trưng và mô hình Random Forest trong train_real.py,
chạy đồng thời 2 bài test:
  1. Test chuẩn giống train_real.py (5-fold Stratified CV + 80/20 Random Split).
  2. Test chống rò rỉ thời gian (Episode / Time-Block Split):
     kiểm tra trên các đợt khói/xịt mới mà mô hình chưa từng thấy khi học.

Cách chạy:
    python3 test_dataset.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "dataset", "filtered_labeled.csv")
OUT_DIR = os.path.join(BASE_DIR, "test_output")
os.makedirs(OUT_DIR, exist_ok=True)

TARGET_CLASSES = ["normal", "smoke", "spray"]
NUMERIC_COLS = ["temp", "humidity", "gas_res", "pressure", "pm1", "pm2_5", "pm10"]
FEATURES = [
    "temp", "humidity", "gas_res", "log_gas_res",
    "pm1", "pm2_5", "pm10", "log_pm2_5", "log_pm10",
    "pm_ratio", "delta_pm2_5", "delta_pm10", "delta_gas", "delta_hum",
]


def load_and_prepare(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    label_col = "true_label" if "true_label" in df.columns else "label"
    if label_col not in df.columns:
        raise ValueError(f"Không tìm thấy cột nhãn ('true_label' hoặc 'label') trong {csv_path}")

    df = df[df["timestamp"] != "timestamp"].copy()
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()
    df = df[df[label_col].isin(TARGET_CLASSES)].copy()

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ts_parsed"] = pd.to_datetime(df["timestamp"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=NUMERIC_COLS + [label_col, "ts_parsed"]).copy()
    df = df.sort_values("ts_parsed").reset_index(drop=True)
    df["target"] = df[label_col]

    dropped = before - len(df)
    if dropped:
        print(f"-> Đã loại bỏ {dropped} dòng lỗi/rỗng.")

    # Tính delta chuẩn theo thời gian; nếu khoảng cách > 15s (đứt quãng phiên đo) đặt delta = 0
    dt = df["ts_parsed"].diff().dt.total_seconds().fillna(0.0)
    continuous = (dt > 0) & (dt <= 15.0)

    df["delta_pm2_5"] = np.where(continuous, df["pm2_5"].diff().fillna(0.0), 0.0)
    df["delta_pm10"] = np.where(continuous, df["pm10"].diff().fillna(0.0), 0.0)
    df["delta_gas"] = np.where(continuous, df["gas_res"].diff().fillna(0.0), 0.0)
    df["delta_hum"] = np.where(continuous, df["humidity"].diff().fillna(0.0), 0.0)

    df["log_pm2_5"] = np.log1p(df["pm2_5"].clip(lower=0))
    df["log_pm10"] = np.log1p(df["pm10"].clip(lower=0))
    df["log_gas_res"] = np.log1p(df["gas_res"].clip(lower=0))

    df["pm_ratio"] = np.where(df["pm10"] > 0, df["pm2_5"] / df["pm10"], 1.0)
    df["blk"] = (df["target"] != df["target"].shift()).cumsum()
    return df


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def save_confusion_matrix(y_true, y_pred, classes, title: str, out_path: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel="Nhan thuc te (True)",
        xlabel="Nhan du doan (Pred)",
    )
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11, fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def run_random_split_test(df: pd.DataFrame):
    print("=" * 72)
    print("TEST 1: 5-FOLD CV & RANDOM 80/20 SPLIT (GIỐNG train_real.py)")
    print("=" * 72)
    X = df[FEATURES]
    le = LabelEncoder()
    y_enc = le.fit_transform(df["target"])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(make_rf(), X, y_enc, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"5-fold CV Accuracy (toàn bộ {len(df):,} dòng): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    model = make_rf()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n--- Classification Report (80/20 Random Split) ---")
    print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4))

    save_confusion_matrix(
        y_test, y_pred, le.classes_,
        "Confusion Matrix (Random 80/20 Split - 3 lop)",
        os.path.join(OUT_DIR, "confusion_matrix_random.png"),
    )

    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(8, 5.5))
    importances.plot(kind="barh", color="#0284c7")
    plt.title("Feature Importance (3 lop: normal, smoke, spray)")
    plt.xlabel("Trong so dong gop")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "feature_importance.png"), dpi=140)
    plt.close()

    joblib.dump(model, os.path.join(OUT_DIR, "test_model_3class.pkl"))
    joblib.dump(le, os.path.join(OUT_DIR, "test_label_encoder.pkl"))
    joblib.dump(FEATURES, os.path.join(OUT_DIR, "test_feature_names.pkl"))
    return model, le


def run_episode_holdout_test(df: pd.DataFrame):
    print("=" * 72)
    print("TEST 2: TIME-BLOCK / EPISODE HOLDOUT (CHỐNG RÒ RỈ THỜI GIAN)")
    print("=" * 72)

    blks = df.groupby("blk").agg(
        target=("target", "first"),
        n=("target", "size"),
        start=("ts_parsed", "min"),
        end=("ts_parsed", "max"),
    )
    smoke_blks = blks[blks["target"] == "smoke"].index.tolist()
    spray_blks = blks[blks["target"] == "spray"].index.tolist()
    normal_blks = blks[blks["target"] == "normal"].index.tolist()

    # Tách tập Test theo sự kiện độc lập:
    # - Giữ nguyên 1-2 đợt smoke cuối chưa từng thấy để test
    # - Với spray (nếu chỉ có 1 đợt dài), cắt 30% cuối thời gian của đợt đó làm test
    # - Với normal, lấy 20% cuối theo thời gian làm test
    holdout_smoke = smoke_blks[-2:] if len(smoke_blks) >= 3 else smoke_blks[-1:]
    is_test = df["blk"].isin(holdout_smoke)

    if len(spray_blks) >= 2:
        is_test = is_test | df["blk"].isin(spray_blks[-1:])
    else:
        spray_idx = df[df["target"] == "spray"].index
        cut = int(len(spray_idx) * 0.7)
        is_test = is_test | df.index.isin(spray_idx[cut:])

    if len(normal_blks) >= 2:
        normal_test_blk = normal_blks[-1:]
        is_test = is_test | df["blk"].isin(normal_test_blk)
    else:
        norm_idx = df[df["target"] == "normal"].index
        cut = int(len(norm_idx) * 0.8)
        is_test = is_test | df.index.isin(norm_idx[cut:])

    train_df = df[~is_test].copy()
    test_df = df[is_test].copy()

    print("Train distribution:\n", train_df["target"].value_counts().to_dict())
    print("Test  distribution:\n", test_df["target"].value_counts().to_dict())

    le = LabelEncoder()
    le.fit(TARGET_CLASSES)
    y_train = le.transform(train_df["target"])
    y_test = le.transform(test_df["target"])

    model = make_rf()
    model.fit(train_df[FEATURES], y_train)
    y_pred = model.predict(test_df[FEATURES])

    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy trên đợt chưa từng thấy: {acc:.4f}")
    print("\n--- Classification Report (Episode Holdout) ---")
    print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4))

    save_confusion_matrix(
        y_test, y_pred, le.classes_,
        "Confusion Matrix (Episode Holdout - 3 lop)",
        os.path.join(OUT_DIR, "confusion_matrix_episode.png"),
    )


def main():
    df = load_and_prepare(CSV_PATH)
    print(f"Dataset: {CSV_PATH}")
    print(f"Tổng số dòng hợp lệ (3 lớp): {len(df):,}")
    print("Phân bố lớp:")
    print(df["target"].value_counts())

    print("\nCác đợt sự kiện (smoke / spray):")
    blks = df.groupby("blk").agg(
        target=("target", "first"),
        n=("target", "size"),
        start=("ts_parsed", "min"),
        end=("ts_parsed", "max"),
    )
    print(blks[blks["target"] != "normal"].to_string())

    print("\n--- KIỂM TRA SỨC KHỎE DỮ LIỆU (DATA QUALITY AUDIT) ---")
    dirty_normal = df[(df["target"] == "normal") & (df["pm2_5"] > 50)]
    zero_gas = df[df["gas_res"] <= 0]
    print(f"• Số dòng nhãn 'normal' nhưng PM2.5 > 50 (nghi dính đuôi/đầu khói): {len(dirty_normal):,} / {(df['target']=='normal').sum():,}")
    if len(dirty_normal) > 0:
        print("  Chi tiết theo block:", dirty_normal.groupby("blk")["pm2_5"].agg(["count", "max"]).to_dict("index"))
    print(f"• Số dòng có gas_res <= 0 (cảm biến gas chưa đốt xong): {len(zero_gas):,}")
    print()

    run_random_split_test(df)
    run_episode_holdout_test(df)
    print(f"\n✅ Đã lưu biểu đồ & model test tại: {OUT_DIR}")


if __name__ == "__main__":
    main()

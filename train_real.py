"""
train_real.py
-------------
Chương trình huấn luyện mô hình Random Forest 4 lớp (Normal, Vape, Smoke, Spray)
từ dữ liệu cảm biến PMS5003 + BME688.

Yêu cầu thư viện:
    pip install pandas numpy scikit-learn joblib matplotlib seaborn
"""

# ==============================================================================
# KHAI BÁO CÁC THƯ VIỆN CẦN THIẾT
# ==============================================================================
import pandas as pd           # Thư viện đọc và xử lý bảng dữ liệu (DataFrame)
import numpy as np            # Thư viện tính toán toán học (log, mảng số)
from sklearn.ensemble import RandomForestClassifier  # Thuật toán Rừng ngẫu nhiên
from sklearn.model_selection import (
    train_test_split,         # Hàm chia tập dữ liệu thành 2 phần: Học (Train) và Thi (Test)
    StratifiedKFold,          # Kỹ thuật chia dữ liệu thành K phần có cùng tỷ lệ các lớp
    cross_val_score           # Hàm tự động chạy thi thử K vòng để tính điểm trung bình
)
from sklearn.metrics import (
    classification_report,    # Báo cáo chi tiết: Precision (Độ chuẩn), Recall (Độ nhạy), F1
    confusion_matrix          # Ma trận nhầm lẫn (Thống kê đoán đúng/nhầm giữa các lớp)
)
from sklearn.preprocessing import LabelEncoder  # Công cụ đổi nhãn chữ thành số (vape -> 3)
import joblib                 # Thư viện lưu mô hình đã train thành file .pkl để dùng sau
import matplotlib.pyplot as plt  # Thư viện vẽ biểu đồ
import seaborn as sns            # Thư viện vẽ biểu đồ nhiệt (Heatmap) đẹp mắt


# ──────────────────────────────────────────────────────────────────────────────
# 1. NẠP VÀ LÀM SẠCH DỮ LIỆU (DATA PREPROCESSING & CLEANING)
# ──────────────────────────────────────────────────────────────────────────────

CSV_PATH = "data/real_sensor_data.csv"

# Đọc file CSV chứa 2,005 dòng dữ liệu cảm biến thu thập từ phần cứng
df = pd.read_csv(CSV_PATH)

# LỌC BỎ DÒNG RÁC: Nếu trong quá trình ghi dữ liệu có dòng tiêu đề bị lặp lại thì loại bỏ
df = df[df["timestamp"] != "timestamp"].copy()

# Danh sách các cột cảm biến đo lường định lượng
NUMERIC_COLS = ["temp", "humidity", "gas_res", "pressure", "pm1", "pm2_5", "pm10"]

# ÉP KIỂU DỮ LIỆU: Đảm bảo tất cả các cột cảm biến đều là số thực (float)
# Nếu có ô nào bị lỗi ký tự lạ, errors="coerce" sẽ biến nó thành rỗng (NaN)
for col in NUMERIC_COLS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# LÀM SẠCH DỮ LIỆU (CLEANING): Xóa bỏ các dòng bị thiếu số liệu (NaN) ở cảm biến hoặc nhãn
before = len(df)
df = df.dropna(subset=NUMERIC_COLS + ["true_label"]).reset_index(drop=True)
dropped = before - len(df)
if dropped:
    print(f"-> Đã loại bỏ {dropped} dòng dữ liệu bị lỗi/trống số liệu.")

print(f"-> Đã tải thành công {len(df)} dòng dữ liệu sạch hoàn chỉnh.")
print("Phân bố số lượng mẫu giữa 4 lớp:")
print(df["true_label"].value_counts())
print()


# ──────────────────────────────────────────────────────────────────────────────
# 2. TRÍCH XUẤT ĐẶC TRƯNG (FEATURE ENGINEERING - TẠO MANH MỐI CHO AI)
# ──────────────────────────────────────────────────────────────────────────────

# Sắp xếp lại dữ liệu theo đúng trình tự thời gian tăng dần để tính biến thiên
df = df.sort_values("timestamp").reset_index(drop=True)

# ── ĐẶC TRƯNG 1: TỐC ĐỘ BIẾN THIÊN TỨC THỜI (DELTA - Δ) ───────────────────────
# Dùng hàm .diff() để lấy số đo LẦN NÀY trừ đi số đo LẦN TRƯỚC (cách nhau 10 giây).
# Khói và vape luôn bùng phát cực nhanh làm Delta tăng vọt, trong khi bụi tự nhiên tăng chậm.
df["delta_pm2_5"] = df["pm2_5"].diff().fillna(0)     # Tốc độ tăng/giảm của bụi mịn PM2.5
df["delta_pm10"]  = df["pm10"].diff().fillna(0)      # Tốc độ tăng/giảm của bụi thô PM10
df["delta_gas"]   = df["gas_res"].diff().fillna(0)   # Tốc độ sụt giảm điện trở khí (âm sâu khi xịt cồn)
df["delta_hum"]   = df["humidity"].diff().fillna(0)  # Tốc độ thay đổi độ ẩm

# ── ĐẶC TRƯNG 2: BIẾN ĐỔI NÉN LOGARIT (LOG1P) ─────────────────────────────────
# Nồng độ bụi có thể nhảy từ 15 lên tận 3,000 (quá chênh lệch).
# np.log1p(x) = ln(1 + x) giúp nén dải số lớn thành dải hẹp mượt mà (từ 2 đến 8).
df["log_pm2_5"]   = np.log1p(df["pm2_5"])
df["log_pm10"]    = np.log1p(df["pm10"])
df["log_gas_res"] = np.log1p(df["gas_res"])

# ── ĐẶC TRƯNG 3: TỶ LỆ KÍCH THƯỚC HẠT (PM RATIO) ──────────────────────────────
# Đây là vũ khí phân biệt VAPE vs KHÓI CHÁY (SMOKE):
# - Hơi Vape: Hạt sương li ti đồng đều (PM2.5 ≈ PM10) -> Tỷ lệ xấp xỉ 1.0 (90% - 100%).
# - Khói cháy: Nhiều hạt muội than thô to PM10 -> Tỷ lệ thấp hơn hẳn (< 85%).
df["pm_ratio"] = df["pm2_5"] / df["pm10"].replace(0, np.nan)
df["pm_ratio"] = df["pm_ratio"].fillna(1.0)          # Tránh lỗi chia cho 0

# TỔNG HỢP 14 ĐẶC TRƯNG ĐƯỢC CHỌN ĐỂ DẠY MÁY
# (Lưu ý: Cột 'pressure' đã được chủ động loại bỏ để tránh máy bị học vẹt theo căn phòng)
FEATURES = [
    "temp", "humidity", "gas_res", "log_gas_res",
    "pm1", "pm2_5", "pm10", "log_pm2_5", "log_pm10",
    "pm_ratio", "delta_pm2_5", "delta_pm10", "delta_gas", "delta_hum",
]

# Tách biệt:
X = df[FEATURES]          # X: Dữ liệu đầu vào (14 cột đặc trưng để máy soi)
y = df["true_label"]      # y: Đáp án đúng mục tiêu (cột nhãn để máy đoán)

# ── MÃ HÓA NHÃN CHỮ THÀNH SỐ (LABEL ENCODING) ─────────────────────────────────
# Máy tính chỉ hiểu số, không hiểu chữ -> Đổi: normal->0, smoke->1, spray->2, vape->3
le = LabelEncoder()
y_enc = le.fit_transform(y)

print("Bảng mã hóa nhãn (Chữ -> Số):", dict(zip(le.classes_, le.transform(le.classes_))))
print()


# ──────────────────────────────────────────────────────────────────────────────
# 3. ĐÁNH GIÁ CHÉO 5 VÒNG (5-FOLD CROSS-VALIDATION)
# ──────────────────────────────────────────────────────────────────────────────
# Mục đích: Bắt máy làm 5 đề thi xoay vòng độc lập để kiểm tra xem máy học giỏi thật
# hay chỉ là ăn may trúng đề dễ.

# Khởi tạo mô hình Random Forest "thí sinh" để đi thi thử:
model_cv = RandomForestClassifier(
    n_estimators=200,          # Rừng gồm 200 cây quyết định độc lập
    max_depth=12,              # Mỗi cây sâu tối đa 12 tầng (tránh cây quá sâu bị học vẹt)
    min_samples_leaf=3,        # Mỗi node lá phải có ít nhất 3 mẫu (giúp lọc nhiễu ngẫu nhiên)
    class_weight="balanced",   # Tự động cân bằng trọng số giữa 4 lớp
    random_state=42,           # Cố định hạt giống ngẫu nhiên để kết quả luôn tái lập được
)

# Chia toàn bộ dữ liệu làm 5 phần bằng nhau (n_splits=5):
# - Stratified: Đảm bảo cả 5 phần đều có cùng tỷ lệ 4 lớp (Normal, Vape, Smoke, Spray)
# - shuffle=True: Xáo trộn ngẫu nhiên dữ liệu trước khi chia
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Chạy tự động 5 vòng thi luân phiên và tính điểm số độ chính xác (Accuracy):
cv_scores = cross_val_score(model_cv, X, y_enc, cv=cv, scoring="accuracy")

# In ra điểm thi: Điểm trung bình (mean) ± độ lệch phong độ (std)
print(f"Điểm thi 5-fold CV Accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
print()


# ──────────────────────────────────────────────────────────────────────────────
# 4. CHIA TẬP HỌC (TRAIN) VÀ THI (TEST) CHÍNH THỨC
# ──────────────────────────────────────────────────────────────────────────────

# Chia 80% dữ liệu để HỌC (Train set) và 20% dữ liệu cất riêng để THI (Test set)
# stratify=y_enc đảm bảo tỷ lệ 4 lớp ở cả 2 tập đều giống hệt nhau
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# Khởi tạo mô hình Random Forest chính thức
model = RandomForestClassifier(
    n_estimators=200,          # 200 cây quyết định
    max_depth=12,              # Độ sâu tối đa 12
    min_samples_leaf=3,        # Số mẫu tối thiểu ở node lá
    class_weight="balanced",   # Cân bằng trọng số lớp
    random_state=42,           # Cố định ngẫu nhiên
)

# BẮT ĐẦU HUẤN LUYỆN (FIT): Cho mô hình học trên 80% dữ liệu train
model.fit(X_train, y_train)
print("-> Đã huấn luyện xong mô hình Random Forest!")
print()


# ──────────────────────────────────────────────────────────────────────────────
# 5. ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH TRÊN TẬP THI (TEST SET)
# ──────────────────────────────────────────────────────────────────────────────

# Cho mô hình làm bài thi trên 20% dữ liệu chưa từng nhìn thấy trước đó (X_test)
y_pred = model.predict(X_test)

# In báo cáo phân loại chi tiết:
# - Precision: Đoán là Vape thì trúng bao nhiêu %?
# - Recall: Có 100 lần có Vape thì máy bắt được bao nhiêu lần?
# - F1-score: Điểm tổng hợp cân bằng giữa Precision và Recall.
print("=== BÁO CÁO PHÂN LOẠI CHI TIẾT (CLASSIFICATION REPORT) ===")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ── VẼ MA TRẬN NHẦM LẪN (CONFUSION MATRIX) ────────────────────────────────────
# Xem mô hình đoán đúng những gì và nhầm lớp nào sang lớp nào
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=le.classes_,
            yticklabels=le.classes_, cmap="Blues")
plt.title("Ma trận nhầm lẫn (Confusion Matrix)")
plt.ylabel("Nhãn thực tế (True label)")
plt.xlabel("Nhãn máy dự đoán (Predicted label)")
plt.tight_layout()
plt.savefig("confusion_matrix.png")  # Lưu biểu đồ ra file ảnh
print("-> Đã lưu biểu đồ ma trận nhầm lẫn: confusion_matrix.png")

# ── VẼ ĐỘ QUAN TRỌNG CỦA CÁC ĐẶC TRƯNG (FEATURE IMPORTANCE) ───────────────────
# Xem trong 14 đặc trưng, cảm biến nào đóng góp nhiều công sức nhất cho việc bắt Vape
importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
plt.figure(figsize=(8, 6))
importances.plot(kind="barh", color="#1f77b4")
plt.title("Độ quan trọng của các đặc trưng (Feature Importance)")
plt.xlabel("Trọng số đóng góp (%)")
plt.tight_layout()
plt.savefig("feature_importance.png")  # Lưu biểu đồ ra file ảnh
print("-> Đã lưu biểu đồ độ quan trọng đặc trưng: feature_importance.png")


# ──────────────────────────────────────────────────────────────────────────────
# 6. ĐÓNG GÓI VÀ LƯU MÔ HÌNH ĐỂ TRIỂN KHAI (EXPORT ARTIFACTS)
# ──────────────────────────────────────────────────────────────────────────────

# Dùng joblib lưu lại thành các file nhị phân (.pkl) để sau này nhúng vào Backend API / ESP32:
joblib.dump(model,    "vape_detector.pkl")   # 1. Lưu trọng số bộ não của 200 cây quyết định
joblib.dump(le,       "label_encoder.pkl")  # 2. Lưu bộ từ điển dịch ngược từ số (0,1,2,3) ra chữ
joblib.dump(FEATURES, "feature_names.pkl")  # 3. Lưu danh sách và thứ tự chuẩn của 14 cột đặc trưng

print()
print("🎉 ĐÃ LƯU THÀNH CÔNG 3 FILE ĐÓNG GÓI:")
print("  - vape_detector.pkl  : Mô hình AI hoàn chỉnh")
print("  - label_encoder.pkl  : Bộ giải mã nhãn")
print("  - feature_names.pkl  : Danh sách thứ tự đặc trưng")
print(f"Các lớp phân loại: {list(le.classes_)}")

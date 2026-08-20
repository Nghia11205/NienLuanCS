import sys
import os
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report
import warnings

# --- Import dùng chung từ utils.py (fix DRY violation) ---
from utils import text_preprocessing, intent_mapping

# Đảm bảo UTF-8 cho Windows Console
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

warnings.filterwarnings("ignore")

print("=" * 70)
print("   BÁO CÁO ĐÁNH GIÁ VÀ SO SÁNH NĂNG LỰC CÁC MÔ HÌNH MACHINE LEARNING")
print("=" * 70)

# ==========================================
# 1. ĐỌC DỮ LIỆU
# ==========================================
# Tự động xác định đường dẫn file tương đối với vị trí của script này.
# Không hardcode đường dẫn tuyệt đối để code chạy được trên mọi máy.
script_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(script_dir, 'dataset_chatbot.xlsx')

if not os.path.exists(dataset_path):
    print(f"[ERROR] Không tìm thấy file dataset tại: {dataset_path}")
    sys.exit(1)

df = pd.read_excel(dataset_path)
df['Y_Dinh_Gop'] = df['Y_Dinh'].replace(intent_mapping)
df['Cau_Hoi_Clean'] = df['Cau_Hoi'].apply(text_preprocessing)

# ==========================================
# 2. CHIA TẬP TRAIN / TEST
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    df['Cau_Hoi_Clean'], df['Y_Dinh_Gop'],
    test_size=0.2, random_state=42
)

# ==========================================
# 3. ĐỊNH NGHĨA CÁC BỘ PHÂN LOẠI CẦN SO SÁNH
# ==========================================
classifiers = {
    'LinearSVC':                  LinearSVC(C=1.0, random_state=42),
    'LogisticRegression':         LogisticRegression(C=10.0, random_state=42, max_iter=1000),
    'MultinomialNB':              MultinomialNB(alpha=0.1),
    'RandomForest':               RandomForestClassifier(random_state=42),
    'MLPClassifier (Neural Net)': MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
}

results = []

# ==========================================
# 4. ĐÁNH GIÁ TỪNG MÔ HÌNH BẰNG PIPELINE (FIX DATA LEAKAGE)
# ==========================================
# Mỗi mô hình được đóng gói trong Pipeline (TF-IDF + Classifier).
# Nhờ vậy, trong mỗi fold của Cross-Validation, bộ TF-IDF chỉ được
# fit trên dữ liệu TRAIN của fold đó, KHÔNG "nhìn thấy" dữ liệu test.
# Đây là cách đúng để đảm bảo Cross-Validation không bị data leakage.
print("\nĐang đánh giá các mô hình... (có thể mất vài phút)\n")

for name, clf in classifiers.items():
    # Mỗi thuật toán được bọc trong Pipeline độc lập
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ('clf', clf)
    ])

    # Đánh giá trên tập Test cố định (train trên X_train, test trên X_test)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred) * 100

    # Cross-Validation 5-fold trên toàn bộ dataset
    # Pipeline đảm bảo TF-IDF fit riêng trong từng fold → KHÔNG data leakage
    cv_scores = cross_val_score(pipeline, df['Cau_Hoi_Clean'], df['Y_Dinh_Gop'], cv=5)
    cv_mean = cv_scores.mean() * 100

    print(f"  ✅ {name}: Test={test_acc:.2f}%  |  CV-5Fold={cv_mean:.2f}%")

    results.append({
        'Model': name,
        'Test Accuracy (%)': round(test_acc, 2),
        'Cross-Val 5-Fold (%)': round(cv_mean, 2)
    })

df_res = pd.DataFrame(results).sort_values(by='Cross-Val 5-Fold (%)', ascending=False)

print("\n--- BẢNG SO SÁNH ĐỘ CHÍNH XÁC CÁC MÔ HÌNH ---")
print(df_res.to_string(index=False))

best_model_name = df_res.iloc[0]['Model']
best_score = df_res.iloc[0]['Cross-Val 5-Fold (%)']
print(f"\n🏆 MÔ HÌNH XUẤT SẮC NHẤT: {best_model_name} (Đạt độ chính xác CV: {best_score}%)")
print("=" * 70)

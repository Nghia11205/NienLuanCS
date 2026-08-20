import sys
import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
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

# Tắt các cảnh báo không cần thiết để Terminal sạch đẹp
warnings.filterwarnings("ignore")

# ==========================================
# 1. ĐỌC VÀ TIỀN XỬ LÝ DỮ LIỆU
# ==========================================
print("Đang đọc và tiền xử lý dữ liệu...")
df = pd.read_excel('dataset_chatbot.xlsx')

# Áp dụng từ điển gộp nhóm (15 ý định gốc → 8 nhóm)
df['Y_Dinh_Gop'] = df['Y_Dinh'].replace(intent_mapping)
df['Cau_Hoi_Clean'] = df['Cau_Hoi'].apply(text_preprocessing)

X_train, X_test, y_train, y_test = train_test_split(
    df['Cau_Hoi_Clean'],
    df['Y_Dinh_Gop'],
    test_size=0.2,
    random_state=42
)

# ==========================================
# 2. XÂY DỰNG PIPELINE VÀ TÌM KIẾM SIÊU THAM SỐ
# ==========================================
print("\nĐang khởi tạo Pipeline huấn luyện...")
print("Pipeline bao gồm: TfidfVectorizer -> LinearSVC (Support Vector Machine).")
chatbot_model = Pipeline([
    # sublinear_tf=True giúp giảm sức mạnh của các từ lặp lại nhiều lần
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),

    # LinearSVC: Thuật toán Support Vector Machine chạy rất nhẹ và hiệu quả cao cho Text
    ('clf', LinearSVC(random_state=42))
])

print("\n--- ĐÁNH GIÁ NĂNG LỰC THỰC TẾ (CROSS-VALIDATION) ---")
print("Hệ thống đang tự bốc 5 đề thi khác nhau để chấm điểm trung bình...")
cv_scores = cross_val_score(chatbot_model, df['Cau_Hoi_Clean'], df['Y_Dinh_Gop'], cv=5)
print(f"-> Điểm số 5 lần thi: {[round(score*100, 2) for score in cv_scores]}")
print(f"-> ĐỘ CHÍNH XÁC TRUNG BÌNH THỰC TẾ: {cv_scores.mean() * 100:.2f}%")
print("------------------------------------------------------\n")

# Định nghĩa các tham số để GridSearchCV thử nghiệm
parameters = {
    'tfidf__ngram_range': [(1, 1), (1, 2)],  # Thử chỉ dùng unigram hoặc cả unigram và bigram
    'tfidf__min_df': [1, 2],                  # Thử bỏ qua các từ xuất hiện quá ít
    'clf__C': [0.1, 1, 10, 100]              # Thử các giá trị của hệ số C
}

# n_jobs=-1 để sử dụng tất cả các nhân CPU, tăng tốc quá trình tìm kiếm
grid_search = GridSearchCV(chatbot_model, parameters, cv=5, n_jobs=-1, verbose=1)

print("\nBắt đầu quá trình tìm kiếm siêu tham số tốt nhất (Grid Search)...")
print("Quá trình này có thể mất vài phút...")
# GridSearchCV sẽ được huấn luyện trên tập DỮ LIỆU HUẤN LUYỆN (train set)
# để tìm ra bộ tham số tốt nhất mà không bị "nhìn" thấy dữ liệu kiểm thử (test set).
# Điều này đảm bảo kết quả đánh giá cuối cùng là khách quan.
grid_search.fit(X_train, y_train)

print("\n--- KẾT QUẢ TÌM KIẾM ---")
print(f"Cấu hình tốt nhất đạt độ chính xác: {grid_search.best_score_ * 100:.2f}%")
print("Các tham số tốt nhất được tìm thấy:")
print(grid_search.best_params_)
print("--------------------------\n")

# ==========================================
# 3. HUẤN LUYỆN CHÍNH THỨC & LƯU MÔ HÌNH
# ==========================================
# Lấy mô hình với bộ tham số tốt nhất đã được tự động huấn luyện lại trên toàn bộ tập train
best_chatbot_model = grid_search.best_estimator_

print("Đánh giá mô hình tốt nhất trên tập dữ liệu kiểm thử (Test)...")
y_pred = best_chatbot_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n✅ Hoàn tất! Độ chính xác thử nghiệm trên tập Test cuối: {accuracy * 100:.2f}%")
print("\nBáo cáo chi tiết từng NHÓM Ý ĐỊNH:")
print(classification_report(y_test, y_pred, zero_division=0))

# Tạo thư mục models/ nếu chưa tồn tại
os.makedirs('models', exist_ok=True)

# Lưu não bộ với cấu hình tốt nhất
joblib.dump(best_chatbot_model, 'models/linear_svc_chatbot.pkl')
print("\nĐã lưu não bộ AI thành công vào file 'models/linear_svc_chatbot.pkl'!")

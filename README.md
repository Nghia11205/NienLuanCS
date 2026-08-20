# 🛵 Chatbot Tư Vấn Sửa Chữa Xe Máy

> Ứng dụng **Học Máy (Machine Learning)** và **Xử lý Ngôn ngữ Tự nhiên (NLP)**  
> vào bài toán chẩn đoán sự cố xe máy, tư vấn bảo dưỡng và tra cứu thông số kỹ thuật.

---

## 📋 Tổng Quan Kiến Trúc

Hệ thống được xây dựng theo mô hình **Hybrid 2 tầng**:

```
Câu hỏi người dùng
        ↓
[Bộ lọc từ chối] → (ngoài phạm vi) → Thông báo từ chối
        ↓
[Tầng 1 - Rule-Based] → (khớp từ khóa) → Phản hồi tức thì
        ↓
[Tầng 2 - ML Fallback (LinearSVC)] → Phân loại ý định → Phản hồi
```

| Tầng | Công nghệ | Ưu điểm |
|------|-----------|---------|
| Rule-Based | Keyword Matching + Scoring | Nhanh, chính xác cho câu hỏi phổ biến |
| ML Fallback | LinearSVC + TF-IDF | Xử lý câu mô tả tự nhiên, chung chung |

---

## 🧰 Yêu Cầu Hệ Thống

- Python 3.8 trở lên
- Các thư viện trong `requirements.txt`

## 🚀 Cài Đặt

```bash
# Bước 1: Clone hoặc tải project về máy

# Bước 2: Cài đặt toàn bộ dependencies
pip install -r requirements.txt
```

---

## 📁 Cấu Trúc Dự Án

```
NienLuan_Chatbot_XeMay/
│
├── utils.py                 # ★ Module dùng chung (text_preprocessing, stopwords, intent_mapping)
├── train_model.py           # Huấn luyện LinearSVC bằng GridSearchCV
├── evaluate_models.py       # So sánh 5 thuật toán ML
├── chat.py                  # Engine chatbot (chạy Terminal/CLI)
├── app.py                   # Giao diện web Streamlit
│
├── responses.json           # Cơ sở tri thức (Knowledge Base) - Rule-Based
├── dataset_chatbot.xlsx     # Tập dữ liệu (1.127 mẫu, 15 ý định → 8 nhóm)
│
├── models/
│   └── linear_svc_chatbot.pkl   # Mô hình ML đã huấn luyện
│
├── requirements.txt         # Danh sách thư viện cần cài
├── .gitignore
└── README.md
```

---

## ▶️ Cách Chạy

### 1. Huấn luyện mô hình (lần đầu hoặc khi cập nhật dataset)
```bash
python train_model.py
```

### 2. Giao diện web (Streamlit) — Khuyến nghị
```bash
streamlit run app.py
```
Sau đó truy cập trình duyệt tại: `http://localhost:8501`

### 3. Chạy qua Terminal (CLI)
```bash
python chat.py
```

### 4. So sánh các mô hình ML
```bash
python evaluate_models.py
```

---

## 🧠 Chi Tiết Kỹ Thuật

### Tiền xử lý văn bản (`utils.py`)
1. **Lowercasing** – Chuyển toàn bộ về chữ thường
2. **Loại ký tự đặc biệt** – Chỉ giữ lại chữ cái và khoảng trắng
3. **Tokenize** – Phân tách từ ghép tiếng Việt bằng `underthesea`
4. **Lọc Stopwords** – Loại bỏ 80+ từ dừng tiếng Việt

### Biểu diễn văn bản
- **TF-IDF** với `ngram_range=(1,2)` — kết hợp unigram và bigram
- `sublinear_tf=True` — giảm ảnh hưởng của từ lặp lại quá nhiều

### Mô hình ML
- **LinearSVC** được chọn qua `GridSearchCV` (5-fold Cross-Validation)
- Siêu tham số tìm kiếm: `C ∈ {0.1, 1, 10, 100}`, `ngram_range`, `min_df`

### Phân loại ý định (Intent Classification)
- **15 ý định gốc** được gộp thành **8 nhóm** để tăng độ chính xác:

| Nhóm | Ý định gốc |
|------|-----------|
| `nhom_dien_ac_quy` | lỗi hệ thống điện, lỗi bình ắc quy |
| `nhom_dong_co_nhien_lieu` | lỗi động cơ hao nhớt, lỗi FI, lỗi làm mát |
| `nhom_truyen_dong_noi` | lỗi hệ thống truyền động |
| `nhom_ngoai_vi_banh_phanh` | lỗi dàn áo, bánh xe, phanh/phuộc |
| `nhom_tu_van_dich_vu` | bảo dưỡng, giá cả, thông số kỹ thuật |
| `nhom_chao_hoi` | chào hỏi giao tiếp |
| `nhom_cam_on` | cảm ơn giao tiếp |
| `nhom_dia_chi_lien_he` | hỏi địa chỉ liên hệ |

---

## 📊 Dữ Liệu Huấn Luyện

| Thông số | Giá trị |
|---------|---------|
| Tổng số mẫu | 1.127 câu hỏi |
| Số ý định gốc | 15 |
| Số nhóm sau gộp | 8 |
| Tỷ lệ Train/Test | 80% / 20% |
| Ngôn ngữ | Tiếng Việt (thông thường) |

---

## 👤 Tác Giả

> Dự án Niên Luận — Ứng dụng Machine Learning & NLP trong lĩnh vực sửa chữa xe máy

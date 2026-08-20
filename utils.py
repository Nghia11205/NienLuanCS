"""
utils.py - Module dùng chung cho toàn bộ dự án NienLuan_Chatbot_XeMay
=======================================================================
Tập trung các tài nguyên được chia sẻ giữa train_model.py, evaluate_models.py
và chat.py để tuân thủ nguyên tắc DRY (Don't Repeat Yourself).

Bất kỳ thay đổi nào về cách tiền xử lý văn bản hoặc ánh xạ ý định
chỉ cần thực hiện ở đây và sẽ tự động được áp dụng cho tất cả module.
"""
import re
import unicodedata
from underthesea import word_tokenize


def remove_accents(text: str) -> str:
    """Loại bỏ dấu tiếng Việt chuẩn Unicode (NFD)."""
    text = unicodedata.normalize('NFD', str(text))
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    return text.replace('đ', 'd').replace('Đ', 'D')



# ==========================================
# DANH SÁCH STOPWORDS TIẾNG VIỆT
# ==========================================
vietnamese_stopwords = [
    'a', 'à', 'á', 'ả', 'ã', 'ạ', 'ai', 'ăn', 'anh', 'bao', 'bao nhiêu', 'bây', 'bây giờ',
    'biết', 'bởi', 'cả', 'các', 'cái', 'cần', 'càng', 'chỉ', 'chiếc', 'cho', 'chứ', 'có',
    'có thể', 'cứ', 'cùng', 'cũng', 'của', 'đã', 'đang', 'đây', 'để', 'đến', 'đó', 'được',
    'em', 'gì', 'hay', 'hết', 'khi', 'là', 'làm', 'lại', 'lên', 'lúc', 'mà', 'mình', 'mỗi',
    'một', 'muốn', 'này', 'nên', 'nếu', 'ngay', 'nhiều', 'như', 'nhưng', 'những', 'nào',
    'nơi', 'nữa', 'phải', 'qua', 'ra', 'rằng', 'rất', 'rồi', 'sau', 'sẽ', 'số', 'sự', 'tại',
    'theo', 'thì', 'trên', 'trước', 'từ', 'từng', 'và', 'vẫn', 'vào', 'vậy', 'vì', 'việc',
    'với', 'vừa', 'xe', 'đi', 'nó', 'ạ', 'ơi', 'hả', 'nhỉ'
]


# ==========================================
# BẢN ĐỒ GOM NHÓM Ý ĐỊNH (15 → 8 NHÓM)
# ==========================================
intent_mapping = {
    # Nhóm Điện & Ắc Quy
    'loi_he_thong_dien':         'nhom_dien_ac_quy',
    'loi_binh_ac_quy':           'nhom_dien_ac_quy',
    # Nhóm Động Cơ & Nhiên Liệu
    'loi_dong_co_hao_nhot':      'nhom_dong_co_nhien_lieu',
    'loi_he_thong_phun_xang_fi': 'nhom_dong_co_nhien_lieu',
    'loi_he_thong_lam_mat':      'nhom_dong_co_nhien_lieu',
    # Nhóm Truyền Động
    'loi_he_thong_truyen_dong':  'nhom_truyen_dong_noi',
    # Nhóm Ngoại Vi, Bánh & Phanh
    'loi_dan_ao_khung_suon':     'nhom_ngoai_vi_banh_phanh',
    'loi_banh_xe_lop_xe':        'nhom_ngoai_vi_banh_phanh',
    'loi_he_thong_phanh_phuoc':  'nhom_ngoai_vi_banh_phanh',
    # Nhóm Tư Vấn Dịch Vụ
    'bao_duong_dinh_ky':         'nhom_tu_van_dich_vu',
    'hoi_gia_ca_chi_phi':        'nhom_tu_van_dich_vu',
    'hoi_thong_so_ky_thuat':     'nhom_tu_van_dich_vu',
    # Các nhóm giao tiếp
    'hoi_dia_chi_lien_he':       'nhom_dia_chi_lien_he',
    'cam_on_giao_tiep':          'nhom_cam_on',
    'chao_hoi_giao_tiep':        'nhom_chao_hoi'
}


# ==========================================
# HÀM TIỀN XỬ LÝ VĂN BẢN TIẾNG VIỆT
# ==========================================
def text_preprocessing(text: str) -> str:
    """
    Tiền xử lý văn bản tiếng Việt theo quy trình chuẩn:
      1. Chuyển toàn bộ thành chữ thường (lowercasing)
      2. Loại bỏ ký tự đặc biệt, giữ lại chữ cái và khoảng trắng
      3. Tokenize bằng underthesea (phân tách từ ghép tiếng Việt)
      4. Lọc bỏ stopwords từ danh sách vietnamese_stopwords

    Args:
        text (str): Văn bản đầu vào tiếng Việt (câu hỏi của người dùng).

    Returns:
        str: Chuỗi văn bản đã được làm sạch, sẵn sàng cho TF-IDF.
    """
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = word_tokenize(text, format="text").split()
    filtered_tokens = [word for word in tokens if word not in vietnamese_stopwords]
    return ' '.join(filtered_tokens)

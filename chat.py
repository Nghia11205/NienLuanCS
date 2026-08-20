import sys
import os
import joblib
import json
import re
import random
import warnings

# Đảm bảo hiển thị Tiếng Việt không bị lỗi encoding trên Windows Console
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Tắt cảnh báo để Terminal sạch đẹp
warnings.filterwarnings("ignore")

# Ngưỡng độ tin cậy tối thiểu cho ML Fallback (dựa trên LinearSVC decision_function score)
# Nếu max score <= 0.0 → tất cả các lớp đều nằm trong miền âm (mô hình không đủ tự tin/ngoài phạm vi)
CONFIDENCE_THRESHOLD = 0.0

# ==========================================
# 1. BỘ CÔNG CỤ XỬ LÝ NGÔN NGỮ
# (Tập trung tại utils.py để dùng chung - tránh lặp code DRY)
# ==========================================
from utils import text_preprocessing, remove_accents

# ==========================================
# 2. KHỞI ĐỘNG NÃO BỘ VÀ CƠ SỞ TRI THỨC
# ==========================================
print("Đang khởi động Trợ lý AI chẩn đoán bệnh xe máy...")
try:
    # Load mô hình (Kiểm tra cả đường dẫn thư mục models/ và thư mục gốc)
    model_path = os.path.join('models', 'linear_svc_chatbot.pkl')
    if not os.path.exists(model_path):
        model_path = 'linear_svc_chatbot.pkl'

    model = joblib.load(model_path)

    # Load cơ sở tri thức JSON
    with open('responses.json', 'r', encoding='utf-8') as f:
        responses_data = json.load(f)

    print("Khởi động thành công! (Gõ 'thoát' hoặc 'exit' để kết thúc)\n")
    print("=" * 70)
except Exception as e:
    print(f"Lỗi tải dữ liệu: {e}")
    print("Vui lòng kiểm tra lại xem file linear_svc_chatbot.pkl (trong thư mục models/) "
          "và responses.json đã ở đúng vị trí chưa!")
    sys.exit(1)  # Dùng sys.exit(1) thay vì exit() - đúng chuẩn production

# ==========================================
# 3. ĐỘNG CƠ XỬ LÝ LOGIC (CHAT ENGINE HYBRID CẢI TIẾN)
# ==========================================
def get_bot_response(user_input):
    user_input_lower = user_input.lower().strip()

    # Bước 0: BỘ LỌC TỪ CHỐI (Xử lý các câu hỏi ngoài vùng dữ liệu)
    tu_khoa_ngoai_le = ["gps", "định vị", "chống trộm", "độ xe", "mua bán", "mua xe", "bán xe", "cầm đồ", "trả góp"]
    for word in tu_khoa_ngoai_le:
        if word in user_input_lower:
            return "Dạ hiện tại tiệm mình chưa cung cấp dịch vụ này, mình chủ yếu tập trung tư vấn sửa chữa và bảo dưỡng xe máy ạ."

    # Bước 1: Dọn dẹp câu hỏi của khách hàng
    cleaned_input = text_preprocessing(user_input)

    # Bắt lỗi nếu khách gõ toàn từ khóa vô nghĩa bị lọc sạch
    if not cleaned_input:
        return "Xin lỗi, câu hỏi của bạn chưa đủ thông tin. Bạn có thể mô tả rõ hơn triệu chứng xe được không ạ?"

    # Bước 2: Thuật toán Rule-First (Soi từ khóa trên toàn bộ Tri thức với cơ chế điểm số thông minh)
    max_score = 0
    best_bike_responses = []
    best_generic_responses = []

    bike_brands = [
        "exciter", "airblade", "air blade", "vision", "winner", "sh", "lead",
        "vario", "wave", "ab", "ex", "vro", "janus", "grande", "nvx", "vespa",
        "sirius", "jupiter", "future"
    ]

    user_input_unaccented = remove_accents(user_input_lower)

    for intent_name, intent_data in responses_data.items():
        for keyword_string, response_list in intent_data.get("keywords", {}).items():
            keywords = [k.strip() for k in keyword_string.split(",")]
            score = 0
            for kw in keywords:
                kw_lower = kw.lower()
                kw_unaccented = remove_accents(kw_lower)
                if re.search(r'\b' + re.escape(kw_lower) + r'\b', user_input_lower) or \
                   re.search(r'\b' + re.escape(kw_unaccented) + r'\b', user_input_unaccented):
                    score += 1

            if score > 0:
                is_bike_key = any(b in keyword_string for b in bike_brands)

                # Nếu tìm thấy nhóm có ĐIỂM SỐ CAO HƠN -> Cập nhật max_score mới
                if score > max_score:
                    max_score = score
                    if is_bike_key:
                        best_bike_responses = list(response_list)
                        best_generic_responses = []
                    else:
                        best_generic_responses = list(response_list)
                        best_bike_responses = []
                # Nếu ĐIỂM SỐ HÒA (EQUAL SCORE) -> Gom cả 2 nhóm để ưu tiên phân loại tie-breaker
                elif score == max_score:
                    if is_bike_key:
                        best_bike_responses.extend(response_list)
                    else:
                        best_generic_responses.extend(response_list)

    # QUY TẮC CHỌN ĐÁP ÁN:
    # 1. Chọn nhóm có ĐIỂM SỐ CAO NHẤT (Ví dụ: "bảo dưỡng định kỳ" 3 điểm > "AirBlade" 1 điểm)
    # 2. Nếu ĐIỂM SỐ HÒA NHAU -> ƯU TIÊN nhóm Tên Xe (Tie-breaker)
    if max_score > 0:
        if best_bike_responses:
            return random.choice(best_bike_responses)
        elif best_generic_responses:
            return random.choice(best_generic_responses)

    # Bước 3: AI Machine Learning Fallback
    # (Nhúng tay dự đoán nếu người dùng mô tả chung chung không chứa từ khóa trực tiếp)

    # --- KIỂM TRA ĐỘ TIN CẬY (Confidence Threshold) ---
    # LinearSVC.decision_function trả về score cho mỗi class.
    # Max score càng cao → mô hình càng chắc chắn về dự đoán.
    # Nếu max score < CONFIDENCE_THRESHOLD → câu hỏi có thể ngoài domain xe máy
    # → trả lời "chưa hiểu" thay vì predict sai (ví dụ: hỏi thời tiết nhưng bot nói về nhớt)
    decision_scores = model.decision_function([cleaned_input])[0]
    confidence = float(max(decision_scores))

    if confidence < CONFIDENCE_THRESHOLD:
        return (
            "Xin lỗi, câu hỏi này có vẻ ngoài phạm vi tư vấn của mình. "
            "Bạn mô tả triệu chứng xe cụ thể hơn được không? "
            "(Ví dụ: tiếng kêu lạ, đề không nổ, hao nhớt, phanh kêu...)"
        )

    predicted_intent = model.predict([cleaned_input])[0]
    intent_data = responses_data.get(predicted_intent, {})
    if not intent_data:
        # Log cảnh báo để dễ phát hiện và cải thiện knowledge base sau này
        print(f"[WARN] Không tìm thấy intent '{predicted_intent}' trong responses.json")
        return "Hệ thống đang gặp lỗi trích xuất dữ liệu, vui lòng thử lại sau."

    # Tìm sub-block khớp nhất trong intent này để trả lời chuyên biệt thay vì dùng câu default chung chung
    best_sub_responses = []
    max_overlap = 0
    for keyword_string, response_list in intent_data.get("keywords", {}).items():
        keywords = [k.strip() for k in keyword_string.split(",")]
        overlap = 0
        for kw in keywords:
            kw_lower = kw.lower()
            kw_unaccented = remove_accents(kw_lower)
            if re.search(r'\b' + re.escape(kw_lower) + r'\b', user_input_lower) or \
               re.search(r'\b' + re.escape(kw_unaccented) + r'\b', user_input_unaccented):
                overlap += len(kw_lower.split())
        if overlap > max_overlap:
            max_overlap = overlap
            best_sub_responses = list(response_list)

    if best_sub_responses:
        return random.choice(best_sub_responses)

    return random.choice(intent_data.get("default", ["Xin lỗi, mình chưa nhận diện rõ được triệu chứng này."]))

# ==========================================
# 4. VÒNG LẶP TRÒ CHUYỆN (TERMINAL)
# ==========================================
if __name__ == "__main__":
    while True:
        user_msg = input("\nKhách hàng: ")

        if user_msg.lower().strip() in ['thoát', 'thoat', 'exit', 'quit', 'q']:
            print("Trợ lý AI: Cảm ơn bạn đã sử dụng dịch vụ. Chúc bạn thượng lộ bình an!")
            break

        bot_reply = get_bot_response(user_msg)
        print(f"Trợ lý AI: {bot_reply}")
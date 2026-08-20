import streamlit as st
import os
import sys

# Đảm bảo UTF-8 cho hệ thống Windows
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Import hàm xử lý câu phản hồi từ chat.py
# Bọc trong try/except để bắt SystemExit (sys.exit trong chat.py)
# → Tránh crash toàn bộ Streamlit server khi model không tồn tại
BOT_LOADED = False
BOT_ERROR_MSG = ""
try:
    from chat import get_bot_response
    BOT_LOADED = True
except SystemExit:
    BOT_ERROR_MSG = (
        "❌ Không tìm thấy file mô hình AI (`models/linear_svc_chatbot.pkl`) "
        "hoặc `responses.json`. Vui lòng chạy `python train_model.py` trước."
    )
except Exception as e:
    BOT_ERROR_MSG = f"❌ Lỗi khởi động hệ thống AI: {e}"

# 1. CẤU HÌNH TRANG STREAMLIT
st.set_page_config(
    page_title="Trợ Lý AI Xe Máy - Chẩn Đoán & Tư Vấn Kỹ Thuật",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. CUSTOM CSS VỚI PHONG CÁCH CHUYÊN NGHIỆP, NỔI BẬT & SINH ĐỘNG (GLASSMORPHISM & GRADIENTS)
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    
    html, body, .stApp, button, input, textarea, p, div, span {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* Hero Banner Header */
    .hero-container {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 24px 30px;
        border-radius: 16px;
        color: white;
        box-shadow: 0 10px 25px rgba(30, 60, 114, 0.15);
        margin-bottom: 25px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    
    .hero-title {
        font-size: 26px;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    
    .hero-subtitle {
        font-size: 14px;
        color: #e0e7ff;
        margin-top: 6px;
        margin-bottom: 0;
    }
    
    /* Online Pulse Status Indicator */
    .status-badge {
        display: inline-flex;
        align-items: center;
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(8px);
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #10B981;
        border-radius: 50%;
        margin-right: 8px;
        box-shadow: 0 0 10px #10B981;
        animation: pulse 1.8s infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }
        70% { transform: scale(1); box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
        100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #f8fafc;
        border-right: 1px solid #e2e8f0;
    }
    
    .stat-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        padding: 14px;
        border-radius: 12px;
        margin-bottom: 12px;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.03);
    }
    
    .stat-label {
        font-size: 11px;
        text-transform: uppercase;
        color: #64748b;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    
    .stat-value {
        font-size: 15px;
        font-weight: 700;
        color: #0f172a;
        margin-top: 2px;
    }
    
    .sidebar-section-title {
        font-size: 13px;
        font-weight: 700;
        color: #334155;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    /* Style Chat Message Customization */
    .stChatMessage {
        border-radius: 14px !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03) !important;
        margin-bottom: 12px !important;
    }
    
    /* Quick Pill Suggestions */
    div.stButton > button {
        border-radius: 10px !important;
        border: 1px solid #cbd5e1 !important;
        background-color: #ffffff !important;
        color: #1e293b !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
        width: 100% !important;
        text-align: left !important;
        padding: 8px 12px !important;
    }
    
    div.stButton > button:hover {
        border-color: #2563eb !important;
        color: #2563eb !important;
        background-color: #eff6ff !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.1) !important;
    }
    
    /* Smooth Scrollbar */
    ::-webkit-scrollbar {
        width: 6px;
        height: 6px;
    }
    ::-webkit-scrollbar-thumb {
        background: #cbd5e1;
        border-radius: 4px;
    }
    </style>
""", unsafe_allow_html=True)

# Hiển thị thông báo lỗi thân thiện nếu không load được AI engine
# (thay vì crash với trang trắng không có thông báo nào)
if not BOT_LOADED:
    st.error(BOT_ERROR_MSG)
    st.info(
        "💡 **Hướng dẫn khắc phục:**\n\n"
        "1. Mở terminal tại thư mục dự án\n"
        "2. Chạy lệnh: `python train_model.py`\n"
        "3. Sau khi hoàn tất, reload lại trang này."
    )
    st.stop()  # Dừng render, KHÔNG crash server — người dùng vẫn thấy trang lỗi bình thường

# 3. KHỞI TẠO LỊCH SỬ CHAT (SESSION STATE)
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "👋 **Chào bạn! Tôi là Trợ Lý AI Chẩn Đoán Xe Máy.**\n\nBạn đang gặp thắc mắc hoặc tiếng kêu bất thường gì ở xe? Hãy mô tả triệu chứng (ví dụ: *xe chạy bị rung giật, thắng đĩa kêu két két, hay cần xem thông số nhớt AirBlade...*), tôi sẵn sàng tư vấn cho bạn!"
        }
    ]

# 4. THANH BÊN (SIDEBAR) - THÔNG TIN MÔ HÌNH & GỢI Ý NHANH (ĐÃ BỎ ĐỊA CHỈ)
with st.sidebar:
    st.markdown("### 🛵 AI Moto Assistant")
    st.markdown("<div class='status-badge'><div class='pulse-dot'></div>Sẵn sàng tư vấn 24/7</div>", unsafe_allow_html=True)
    
    st.markdown("<div class='sidebar-section-title'>📊 Thông tin hệ thống AI</div>", unsafe_allow_html=True)
    
    # Các thẻ thông số kỹ thuật hệ thống
    st.markdown("""
        <div class='stat-card'>
            <div class='stat-label'>Thuật toán lõi</div>
            <div class='stat-value'>LinearSVC + Rule-First</div>
        </div>
        <div class='stat-card'>
            <div class='stat-label'>Bộ dữ liệu huấn luyện</div>
            <div class='stat-value'>1.127 mẫu (15 Nhóm ý định)</div>
        </div>
        <div class='stat-card'>
            <div class='stat-label'>Tốc độ phản hồi</div>
            <div class='stat-value'>⚡ Tức thì (~0.05s)</div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='sidebar-section-title'>💡 Thắc mắc phổ biến</div>", unsafe_allow_html=True)
    
    # Nút bấm gợi ý nhanh gọn đẹp
    prompt_to_send = None
    if st.button("🛵 Đề xe không nổ & chớp xi nhan"):
        prompt_to_send = "Xe để qua đêm đề không nổ, xi nhan yếu là bị sao"
    if st.button("⚙️ Rung giật ga đầu xe tay ga"):
        prompt_to_send = "Xe tay ga chạy bị rung giật ga đầu do nồi hay dây curoa"
    if st.button("🛢️ Nhớt & Lốp xe AirBlade 125"):
        prompt_to_send = "Dung tích nhớt máy với áp suất lốp xe AirBlade 125 là bao nhiêu"
    if st.button("🔧 Khói trắng ở bô & hao nhớt"):
        prompt_to_send = "Xe xả khói trắng kêu to và hao nhớt là lỗi gì"
    if st.button("⛓️ Tiếng kêu lách cách bộ nsd"):
        prompt_to_send = "Xe số chạy kêu lách cách chắc chùng sên hay mòn nhông dĩa"
        
    st.markdown("---")
    
    # Nút xóa lịch sử trò chuyện
    if st.button("🧹 Xóa cuộc trò chuyện", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "👋 **Chào bạn! Tôi là Trợ Lý AI Chẩn Đoán Xe Máy.**\n\nBạn đang gặp thắc mắc hoặc tiếng kêu bất thường gì ở xe? Hãy mô tả triệu chứng (ví dụ: *xe chạy bị rung giật, thắng đĩa kêu két két, hay cần xem thông số nhớt AirBlade...*), tôi sẵn sàng tư vấn cho bạn!"
            }
        ]
        st.rerun()

# 5. GIAO DIỆN CHÍNH (HERO BANNER & CHAT AREA)
st.markdown("""
    <div class="hero-container">
        <div>
            <h1 class="hero-title">🛠️ Trợ Lý AI Chẩn Đoán & Tư Vấn Xe Máy</h1>
            <p class="hero-subtitle">Ứng dụng Học Máy (Machine Learning) & Xử lý Ngôn ngữ Tự nhiên (NLP) hỗ trợ chẩn đoán sự cố kỹ thuật</p>
        </div>
        <div class="status-badge" style="background: rgba(255,255,255,0.2);">
            v2.5 Hybrid Core
        </div>
    </div>
""", unsafe_allow_html=True)

# Hiển thị lịch sử tin nhắn trò chuyện
for message in st.session_state.messages:
    avatar = "🛠️" if message["role"] == "assistant" else "👤"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# Ô nhập tin nhắn từ người dùng
user_input = st.chat_input("Nhập triệu chứng xe hoặc thắc mắc kỹ thuật của bạn...")

if prompt_to_send and not user_input:
    user_input = prompt_to_send

if user_input:
    # 1. Thêm tin nhắn của User vào lịch sử & hiển thị ngay
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    # 2. Xử lý phản hồi từ AI (bọc try/except để app không crash khi gặp lỗi bất ngờ)
    try:
        with st.spinner("🔍 AI đang phân tích dữ liệu kỹ thuật..."):
            bot_response = get_bot_response(user_input)
    except Exception:
        bot_response = (
            "⚠️ Xin lỗi, hệ thống gặp sự cố khi xử lý câu hỏi này. "
            "Bạn thử mô tả lại triệu chứng xe theo cách khác nhé!"
        )

    # 3. Thêm phản hồi của AI vào lịch sử & hiển thị
    st.session_state.messages.append({"role": "assistant", "content": bot_response})
    with st.chat_message("assistant", avatar="🛠️"):
        st.markdown(bot_response)

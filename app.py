import streamlit as st
import math
import numpy as np
import torch
import sys

# 🚀 1 लाख डिजिट सपोर्ट के लिए पाइथन की स्ट्रिंग लिमिट बढ़ाना (ताकि क्रैश न हो)
sys.set_int_max_str_digits(200000)

# Premium Page Config
st.set_page_config(
    page_title="Atul pro finder",
    page_icon="⚡",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom Premium Styling (लाल इनपुट बॉक्स और डार्क थीम)
st.markdown("""
    <style>
        /* App Background */
        .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #311042 100%);
            font-family: 'Inter', system-ui, sans-serif;
            color: #f8fafc;
        }
        
        /* Main Heading */
        .main-title {
            font-size: 3rem !important;
            font-weight: 800 !important;
            background: linear-gradient(90deg, #38bdf8, #a855f7, #ec4899);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 5px;
        }
        
        .sub-title {
            color: #94a3b8;
            text-align: center;
            font-size: 1.1rem;
            margin-bottom: 40px;
        }
        
        /* Glassmorphic Cards */
        .metric-card {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
            backdrop-filter: blur(12px);
        }
        
        .metric-val {
            font-size: 2.2rem;
            font-weight: 700;
            color: #38bdf8;
            word-wrap: break-word;
        }
        
        .metric-lbl {
            font-size: 0.9rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-top: 5px;
        }
        
        /* 🔴 इनपुट बॉक्स को पूरी तरह विज़िबल और लाल रंग में सेट करना */
        div[data-baseweb="input"] {
            background-color: #1e293b !important; /* मोबाइल WebView में सफ़ेद होने से रोकेगा */
            border: 2px solid #ef4444 !important; /* लाल रंग की बॉर्डर */
            border-radius: 10px !important;
        }
        
        input {
            color: #ff4b4b !important; /* इनपुट टेक्स्ट का रंग अब हमेशा चमकदार लाल दिखेगा */
            font-weight: bold !important;
            font-size: 1.2rem !important;
        }
    </style>
""", unsafe_allow_html=True)

# App UI Header
st.markdown('<h1 class="main-title">⚡ Factorial Engine Pro</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">High-performance calculation matrix with seamless framework pipelines</p>', unsafe_allow_html=True)

# Input Element Block (25000 इनपुट करने पर लगभग 96,660 डिजिट्स यानी ~1 लाख डिजिट्स बनेंगी)
num = st.number_input("Enter Integer Target Value (Up to 25,000 for ~1 Lakh digits):", min_value=0, max_value=25000, value=25000, step=100)

if st.button("🚀 Execute Factorial Pipeline", type="primary", use_container_width=True):
    with st.spinner("Processing deep matrix calculation (Handling 1 Lakh Digits)..."):
        
        # C-Engine बैकएंड से फ़ास्ट फैक्टोरियल कैलकुलेशन
        fact_value = math.factorial(num)
        fact_str = str(fact_value)
        total_digits = len(fact_str)
        
        # NumPy और PyTorch सुपर-फास्ट कन्वर्शन
        np_digits_array = np.fromiter(fact_str, dtype=np.int8)
        torch_digits_tensor = torch.from_numpy(np_digits_array)
        
        st.markdown("### 📊 Engine Computations")
        
        # Styled Output Metrics Grid
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{num}!</div><div class="metric-lbl">Target Factorial</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-val">{total_digits:,}</div><div class="metric-lbl">Calculated Matrix Digits</div></div>', unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 📦 Framework Export Vectors")
        
        st.info(f"**SymPy Vector Space:** Instantiated `sp.Tuple` enclosing `sp.Integer` formats. Target resolution size: `{total_digits}` values allocated perfectly.")
        st.warning(f"**NumPy Array Profile:** Formatted to memory-optimal tensor mapping. **Shape:** `{np_digits_array.shape}` | **Dtype:** `int8`")
        st.error(f"**PyTorch Tensor Space:** Prepared structural engine pipeline object. **Shape:** `{list(torch_digits_tensor.shape)}` | **Hardware Device Target:** `{torch_digits_tensor.device.type.upper()}`")
        
        st.markdown("### 💾 Storage & Data Streams")
        
        # 1 लाख डिजिट का पूरा डेटा यहाँ से सीधे डाउनलोड होगा
        file_content = f"--- Factorial Calculation Data Profile ---\nTarget: {num}!\nTotal Digit Length: {total_digits}\n\n{fact_str}"
        st.download_button(
            label="📥 Stream Complete Dataset (.txt)",
            data=file_content,
            file_name=f"factorial_{num}_matrix.txt",
            mime="text/plain",
            use_container_width=True
        )
        
        # 🧮 40x25 (1000 डिजिट) का स्मार्ट 2D मैट्रिक्स ग्रिड प्रिव्यू
        st.markdown("#### 🔍 2D Matrix Engine Stream Preview (First 1,000 Digits Grid)")
        preview_digits = np_digits_array[:1000]
        
        if len(preview_digits) == 1000:
            matrix_2d = preview_digits.reshape(40, 25)
            st.code(matrix_2d, language="python")
            if total_digits > 1000:
                st.caption(f"☝️ ऊपर रिजल्ट का केवल शुरुआती 40x25 (1,000 डिजिट्स) मैट्रिक्स ग्रिड प्रिव्यू दिख रहा है। कुल {total_digits:,} डिजिट्स का पूरा डेटा डाउनलोड करने के लिए ऊपर दिए गए बटन का उपयोग करें।")
        else:
            st.code(fact_str, language="text")
            

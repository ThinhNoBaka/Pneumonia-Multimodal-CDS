import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2
import uuid
from datetime import datetime
import os
import csv
from dotenv import load_dotenv
import joblib
import pandas as pd


# --- IMPORT MODULES NỘI BỘ TỪ THƯ MỤC SRC ---
from src.config import DEVICE, MODEL_NAME
from src.model import XRayFusionModel
from src.llm_agent import MedicalRAGAgent # Gọi bộ não LLM bạn vừa
from src.explainers import GradCAMAnalyzer
from src.report_export import export_report_pdf
from src.dataset import auto_crop_and_mask

load_dotenv()

st.set_page_config(page_title="AI Viêm Phổi - Đa Phương Thức", page_icon="🫁", layout="wide")
st.title("Hệ Thống Hỗ Trợ Chẩn Đoán Viêm Phổi")
st.caption("**Lưu ý y khoa:** Hệ thống chỉ hỗ trợ quyết định (CDS). Bác sĩ phải rà soát và ký duyệt bản nháp báo cáo.")

# --- KHỞI TẠO HỆ THỐNG MỘT LẦN ---
@st.cache_resource
def init_system():
    # 1. Khởi tạo AI Phân tích Ảnh & Số
    model = XRayFusionModel().to(DEVICE)
    try:
        model.load_state_dict(torch.load('FUSION_seresnet50_best.pth', map_location=DEVICE, weights_only=True))
        print("Tai thang cong tep trong so.")
    except Exception as e:
        st.error(f"Cảnh báo: Chưa có tệp trọng số huấn luyện. Vui lòng chạy train.py trước. Lỗi: {e}")
        pass
    
    model.eval()
    
    # 2. Khởi tạo AI Ngôn ngữ & Đọc PDF
    agent = MedicalRAGAgent()
    agent.initialize()
    
    try:
        scaler = joblib.load('clinical_scaler.pkl')
    except Exception:
        st.error("CẢNH BÁO: Không tìm thấy file clinical_scaler.pkl")
        scaler = None
    
    return model, agent, scaler

model, rag_agent, scaler = init_system()


# --- GIAO DIỆN CHÍNH ---
st.sidebar.header("Hồ Sơ Bệnh Nhân")
uploaded_file = st.sidebar.file_uploader("1. Tải X-Quang ngực", type=["jpg", "png"])
st.sidebar.markdown("---")
age = st.sidebar.slider("Tuổi (Năm)", 0, 100, 5)
gender = st.sidebar.selectbox("Giới tính", ["Nam", "Nữ"])
wbc = st.sidebar.number_input("Bạch cầu (WBC) - x10^9/L", value=12.5)
crp = st.sidebar.number_input("Chỉ số viêm (CRP) - mg/L", value=15.0)

if uploaded_file is not None:
    raw_image = Image.open(uploaded_file).convert('RGB')
    
    # 1. Cắt ảnh và lấy Mask vật lý
    import torchvision.transforms.functional as TF
    cropped_image, mask_np = auto_crop_and_mask(raw_image)
    
    # 2. Chuyển đổi sang Tensor giống hệt dataset.py
    mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8))
    
    image_tensor = TF.to_tensor(TF.resize(cropped_image, (224, 224)))
    mask_tensor = TF.to_tensor(TF.resize(mask_pil, (224, 224)))
    
    # 3. BẮT BUỘC: HARD MASKING (Xóa nền đen y như lúc Train)
    image_masked = image_tensor * mask_tensor
    
    # 4. Normalize sau khi Mask
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    img_tensor = normalize(image_masked).unsqueeze(0).to(DEVICE)
    
    # Xử lý dữ liệu lâm sàng
    gender_val = 1 if gender == "Nam" else 0
    if scaler is not None:
        clinical_values = np.array([[age, wbc, crp]])
        scaled_values = scaler.transform(clinical_values)[0]
        meta_tensor = torch.tensor([[scaled_values[0], gender_val, scaled_values[1], scaled_values[2]]], dtype=torch.float).to(DEVICE)
    else:
        meta_tensor = torch.tensor([[age, gender_val, wbc, crp]], dtype=torch.float).to(DEVICE)

    if st.sidebar.button("Chẩn Đoán & Sinh Báo Cáo", type="primary"):
        with st.spinner("Hệ thống đang nội soi X-Quang và viết báo cáo y khoa..."):
            
            # --- 1. CHẠY AI DỰ ĐOÁN & LƯU VẾT ---
            outputs = model(img_tensor, meta_tensor)
            probs = F.softmax(outputs, dim=1)[0]
            prob_pneumonia = probs[1].item() * 100
            target_class = 1 if prob_pneumonia > 50 else 0

            episode_id = f"EP-{str(uuid.uuid4())[:8].upper()}"
            uncertainty_flag = "CÓ" if 40 <= prob_pneumonia <= 60 else "KHÔNG"
            
            with open('audit_log.csv', mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if os.stat('audit_log.csv').st_size == 0: writer.writerow(['Thời gian', 'Mã Ca', 'Tuổi', 'Giới', 'WBC', 'CRP', 'Dự đoán', 'Uncertainty'])
                writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), episode_id, age, gender, wbc, crp, f"{prob_pneumonia:.2f}", uncertainty_flag])

            # --- 2. XỬ LÝ ẢNH GRAD-CAM (ĐÃ SỬA LỖI LEM MÀU) ---
            cam_analyzer = GradCAMAnalyzer(model, DEVICE, target='layer4', method='gradcam++')
            
            # Gọi hàm generate_with_lung_mask để gọt sạch heatmap dư thừa ngoài phổi
            cam, _ = cam_analyzer.generate_with_lung_mask(img_tensor, meta_tensor, mask_np, target_class)

            # Phóng to bản đồ nhiệt bằng kích thước ảnh đã crop
            crop_w, crop_h = cropped_image.size
            cam_resized = cv2.resize(cam, (crop_w, crop_h))

            heatmap_color = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

            # Để hiển thị đẹp trên UI, ta hiển thị GradCAM chiếu lên bức ảnh gốc (đã crop) 
            # thay vì chiếu lên bức ảnh đen thui của Hard Mask.
            cropped_img_np = np.array(cropped_image).astype(np.uint8)
            overlay_img = cv2.addWeighted(cropped_img_np, 0.6, heatmap_rgb, 0.4, 0)

            # ==========================================
            # === 3. GIAO DIỆN HIỂN THỊ MỚI (UI) ===
            # ==========================================

            # A. THANH KẾT QUẢ TRÀN 2 CỘT (Nằm trên cùng)
            st.markdown("### 🎯 Kết luận từ Hệ thống CDS")
            if prob_pneumonia > 60:
                st.error(f"NGUY CƠ CAO (HIGH_RISK): Khả năng viêm phổi {prob_pneumonia:.2f}%", icon="🚨")
            elif prob_pneumonia >= 40:
                st.warning(f"VÙNG XÁM (UNCERTAINTY): Khả năng viêm phổi {prob_pneumonia:.2f}%", icon="⚠️")
            else:
                st.success(f"NGUY CƠ THẤP (LOW_RISK): Khả năng viêm phổi {prob_pneumonia:.2f}%", icon="✅")

            st.markdown("---") # Kẻ ngang phân cách

            # B. CHIA 2 CỘT ẢNH BẰNG NHAU
            col_img1, col_img2 = st.columns(2)

            with col_img1:
                st.markdown("**👁️ Ảnh X-Quang (Vùng phổi)**")
                st.image(cropped_image, use_container_width=True)
                st.caption("Ảnh đã cắt vùng lồng ngực — khớp với input của mô hình.")

            with col_img2:
                st.markdown("**🔥 Bản đồ Nhiệt (Grad-CAM)**")
                # Đưa caption xuống dưới dùng st.caption để không bị ẩn chữ
                st.image(overlay_img, use_container_width=True)
                st.caption(f"**Mã ca khám:** {episode_id}  \n*Vùng màu đỏ/vàng là nơi AI tập trung dự đoán tổn thương.*")

            st.markdown("---") # Kẻ ngang phân cách
            st.subheader("BẢN NHÁP BÁO CÁO Y KHOA (RAG-LLM)")

            # C. ĐỌC PHÁC ĐỒ VÀ SINH BÁO CÁO (LLM) NẰM TRỌN BÊN DƯỚI
            report = rag_agent.generate_report(episode_id, age, gender, wbc, crp, prob_pneumonia, uncertainty_flag)
            st.markdown(report)

            # --- 4. XUẤT PDF VÀ CẬP NHẬT AUDIT LOG ---
            risk_label = "HIGH_RISK" if prob_pneumonia > 60 else ("UNCERTAINTY" if prob_pneumonia >= 40 else "LOW_RISK")
            meta_dict = {
                "Ma ho so": episode_id,
                "Benh nhan": f"{gender}, {age} tuoi",
                "WBC": f"{wbc} x10^9/L",
                "CRP": f"{crp} mg/L",
                "AI du doan": f"{prob_pneumonia:.2f}% ({risk_label})",
            }
            pdf_path = export_report_pdf(episode_id, report, metadata=meta_dict)

            # Cập nhật Report_File vào dòng cuối audit_log.csv
            if pdf_path:
                with open('audit_log.csv', 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                if len(lines) > 1:
                    last_line = lines[-1].rstrip('\n')
                    # Bỏ qua Report_File nếu đã có, rồi ghi lại
                    parts = last_line.split(',')
                    if len(parts) >= 9:
                        parts[8] = pdf_path  # Cột thứ 9 = Report_File
                    else:
                        # Thêm cột trống cho đủ 8 cột trước khi ghi PDF path
                        while len(parts) < 8:
                            parts.append('')
                        parts.append(pdf_path)
                    lines[-1] = ','.join(parts) + '\n'
                    with open('audit_log.csv', 'w', encoding='utf-8', newline='') as f:
                        f.writelines(lines)
                st.success(f"Đã lưu báo cáo PDF: {pdf_path}")


# ==========================================
# === LỊCH SỬ CHẨN ĐOÁN ===
# ==========================================
st.markdown("---")
st.header("📋 Lịch sử chẩn đoán")

audit_path = 'audit_log.csv'
if os.path.exists(audit_path) and os.path.getsize(audit_path) > 0:
    df_hist = pd.read_csv(audit_path, encoding='utf-8')

    if df_hist.empty:
        st.info("Chưa có lịch sử chẩn đoán nào.")
    else:
        # Hiển thị bảng lịch sử (ẩn cột Report_File đường dẫn thô)
        display_cols = [c for c in df_hist.columns if c != 'Report_File']
        st.dataframe(df_hist[display_cols].iloc[::-1], use_container_width=True, hide_index=True)

        st.markdown("#### Xem báo cáo chi tiết")
        for idx, row in df_hist.iloc[::-1].iterrows():
            ep_id = row.get('Mã Ca', '')
            col_info, col_view, col_dl = st.columns([4, 1, 1])

            with col_info:
                st.markdown(f"**{ep_id}** | {row.get('Thời gian', '')} | "
                            f"Tuổi: {row.get('Tuổi', '')} | "
                            f"Dự đoán: **{row.get('Dự đoán', '')}%** | "
                            f"Uncertainty: {row.get('Uncertainty', '')}")

            with col_view:
                report_file = row.get('Report_File', '')
                if pd.notna(report_file) and os.path.exists(str(report_file)):
                    with open(str(report_file), 'rb') as f:
                        pdf_bytes = f.read()
                    # Nút tải PDF
                    with col_dl:
                        st.download_button(
                            label="Tải PDF",
                            data=pdf_bytes,
                            file_name=f"{ep_id}.pdf",
                            mime="application/pdf",
                            key=f"dl_{ep_id}_{idx}"
                        )
                else:
                    with col_dl:
                        st.caption("Chưa có PDF")
else:
    st.info("Chưa có lịch sử chẩn đoán nào.")
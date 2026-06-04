import torch
import joblib
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import cv2
import shap

from src.config import TEST_DIR, TEST_CSV, DEVICE, MODEL_NAME
from src.dataset import FusionDataset
from src.model import XRayFusionModel
from src.explainers import GradCAMAnalyzer, SHAPAnalyzer

print(f"[*] Khởi tạo XAI cho mô hình: {MODEL_NAME.upper()}...")

# 1. Nạp bộ chuẩn hóa và mã hóa đã học từ lúc TRAIN
try:
    saved_scaler = joblib.load('clinical_scaler.pkl')
    saved_le = joblib.load('label_encoder.pkl')
except FileNotFoundError:
    print("[!] LỖI: Không tìm thấy file pkl. Bạn phải chạy train.py trước.")
    exit()

# 2. Nạp dữ liệu TEST
test_dataset = FusionDataset(TEST_DIR, TEST_CSV, is_train=False, scaler=saved_scaler, le=saved_le)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)

# 3. Khởi tạo mô hình
fusion_model = XRayFusionModel().to(DEVICE)
try:
    fusion_model.load_state_dict(torch.load(f'FUSION_{MODEL_NAME}_best.pth', map_location=DEVICE, weights_only=True))
except FileNotFoundError:
    print(f"[!] LỖI: Không tìm thấy file trọng số .pth")
    exit()
fusion_model.eval()

# Lấy ngẫu nhiên một lô dữ liệu test
test_iter = iter(test_loader)
images, metas, labels, _ = next(test_iter)
images, metas = images.to(DEVICE), metas.to(DEVICE)

# ==========================================
# 1. SHAP ANALYSIS
# ==========================================
print("\n[1/2] Đang chạy SHAP Analysis...")
shap_analyzer = SHAPAnalyzer(fusion_model, DEVICE)
shap_vals, background_data = shap_analyzer.analyze(images, metas)

feature_names = [f"Img_Proj_{i}" for i in range(128)] + \
                [f"Clinical_Proj_{i}" for i in range(64)]
shap.summary_plot(shap_vals, background_data, feature_names=feature_names, show=False)
fig = plt.gcf()
fig.set_size_inches(12, 8)
fig.suptitle("SHAP: Đánh giá tầm quan trọng đặc trưng (Ảnh vs Lâm sàng)", fontsize=16, y=0.95)
plt.subplots_adjust(top=0.85, left=0.2)
plt.show()

# ==========================================
# 2. GRAD-CAM ANALYSIS — ĐÃ SỬA LỖI
# ==========================================
print("\n[2/2] Đang chạy Grad-CAM (so sánh các phương pháp chuẩn)...")

idx = 0
img_tensor = images[idx].unsqueeze(0)
meta_tensor = metas[idx].unsqueeze(0)
true_label = labels[idx].item()
target_names = ['NORMAL', 'PNEUMONIA']

# De-normalize ảnh để hiển thị
img_display = img_tensor[0].cpu().detach().numpy().transpose(1, 2, 0)
mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
img_display = std * img_display + mean
img_display = np.clip(img_display, 0, 1)

# --- SỬA LẠI DANH SÁCH METHODS TẬP TRUNG VÀO LAYER CUỐI (LAYER 4) ---
methods = [
    ("GradCAM Cơ Bản\n(Layer4 - Ngữ nghĩa cao)", "layer4", "gradcam"),
    ("GradCAM++\n(Layer4 - Định vị đa tổn thương)", "layer4", "gradcam++"),
]

# Sửa lại lưới hiển thị thành 2 hàng x 2 cột cho vừa vặn
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle(f"XAI Grad-CAM Đã Hiệu Chỉnh | Thật: {target_names[true_label]}", fontsize=16, y=0.98)

# 1. Ảnh gốc (Góc trên trái)
axes[0, 0].imshow(img_display)
axes[0, 0].set_title(f"X-Quang gốc\n(Thực tế: {target_names[true_label]})")
axes[0, 0].axis('off')

# 2 & 3. Chạy 2 phương pháp GradCAM chuẩn
for i, (title, target, method) in enumerate(methods):
    analyzer = GradCAMAnalyzer(fusion_model, DEVICE, target=target, method=method)
    cam, pred_class = analyzer.generate(img_tensor, meta_tensor)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = np.float32(heatmap) / 255
    overlay = heatmap * 0.4 + img_display * 0.6
    overlay = np.clip(overlay, 0, 1)

    # Đặt vào Góc trên phải (0,1) và Góc dưới trái (1,0)
    row = 0 if i == 0 else 1
    col = 1 if i == 0 else 0
    
    axes[row, col].imshow(overlay)
    axes[row, col].set_title(f"{title}\nDự đoán: {target_names[pred_class]}")
    axes[row, col].axis('off')

# 4. Clinical-aware GradCAM (Góc dưới phải)
print("  -> Đang chạy Clinical-aware GradCAM...")
# BẮT BUỘC PHẢI SỬA TARGET THÀNH 'layer4'
analyzer_ca = GradCAMAnalyzer(fusion_model, DEVICE, target='layer4', method='gradcam++')
cam_ca, pred_ca = analyzer_ca.generate_clinical_aware(img_tensor, meta_tensor)

heatmap_ca = cv2.applyColorMap(np.uint8(255 * cam_ca), cv2.COLORMAP_JET)
heatmap_ca = cv2.cvtColor(heatmap_ca, cv2.COLOR_BGR2RGB)
heatmap_ca = np.float32(heatmap_ca) / 255
overlay_ca = heatmap_ca * 0.4 + img_display * 0.6
overlay_ca = np.clip(overlay_ca, 0, 1)

axes[1, 1].imshow(overlay_ca)
axes[1, 1].set_title(f"Clinical-Aware (GradCAM++ Layer4)\n(Loại bỏ nhiễu từ máu)\nDự đoán: {target_names[pred_ca]}")
axes[1, 1].axis('off')

plt.tight_layout()
plt.show()

print("\n[*] HOÀN TẤT TRÍCH XUẤT XAI!")

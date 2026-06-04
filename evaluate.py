import torch
import joblib
from torchvision import models
from torch.utils.data import DataLoader
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

# Import cấu hình
from src.config import TEST_DIR, TEST_CSV, DEVICE, BATCH_SIZE, MODEL_NAME
from src.dataset import FusionDataset
from src.model import XRayFusionModel

# 1. Nạp bộ chuẩn hóa đã học từ lúc TRAIN
print("[*] Nạp bộ chuẩn hóa và mã hóa...")
try:
    saved_scaler = joblib.load('clinical_scaler.pkl')
    saved_le = joblib.load('label_encoder.pkl')
except FileNotFoundError:
    print("[!] LỖI: Không tìm thấy file pkl. Bạn phải chạy train.py trước.")
    exit()

# 2. Nạp dữ liệu TEST (Sử dụng tham số mới)
print("[*] Nạp dữ liệu TEST...")
test_dataset = FusionDataset(
    TEST_DIR, 
    TEST_CSV, 
    is_train=False, 
    scaler=saved_scaler, 
    le=saved_le
)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"[*] Khởi tạo mô hình {MODEL_NAME.upper()}...")
fusion_model = XRayFusionModel().to(DEVICE)

# Nạp trọng số tốt nhất
try:
    fusion_model.load_state_dict(torch.load(f'FUSION_{MODEL_NAME}_best.pth', map_location=DEVICE, weights_only=True))
except FileNotFoundError:
    print(f"[!] LỖI: Không tìm thấy file .pth. Hãy train mô hình trước.")
    exit()

fusion_model.eval()

# 4. Tiến hành đánh giá
all_preds = []
all_labels = []

print(f"\n[*] Đang đánh giá trên tập TEST...")
with torch.no_grad():
    for inputs, meta, labels, _ in test_loader:
        inputs, meta = inputs.to(DEVICE), meta.to(DEVICE)
        outputs = fusion_model(inputs, meta)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# 5. In kết quả
target_names = ['NORMAL', 'PNEUMONIA']
print("\n--- BÁO CÁO PHÂN LOẠI ---")
print(classification_report(all_labels, all_preds, target_names=target_names))

# Vẽ ma trận nhầm lẫn
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=target_names, yticklabels=target_names)
plt.xlabel('Dự đoán')
plt.ylabel('Thực tế')
plt.title('Ma trận nhầm lẫn - TEST SET')
plt.show()
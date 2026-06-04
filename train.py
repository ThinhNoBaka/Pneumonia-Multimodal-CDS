import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import joblib

from src.config import TRAIN_DIR, VAL_DIR, TRAIN_CSV, VAL_CSV, DEVICE, BATCH_SIZE, EPOCHS, LEARNING_RATE, MODEL_NAME
from src.dataset import FusionDataset
from src.model import XRayFusionModel

# --- 1. THUẬT TOÁN HÒA TRỘN DỮ LIỆU (MIXUP) ---
def mixup_data(x, meta, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
    index = torch.randperm(x.size(0)).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    mixed_meta = lam * meta + (1 - lam) * meta[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, mixed_meta, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# --- 2. HÀM FOCAL LOSS DÀNH CHO GIAI ĐOẠN 2 ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=3.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * ce_loss
        return focal_loss.mean()


# --- 3. NẠP DỮ LIỆU ---
print("[*] Nạp dữ liệu...")
train_dataset = FusionDataset(TRAIN_DIR, TRAIN_CSV, is_train=True)
joblib.dump(train_dataset.scaler, 'clinical_scaler.pkl')
joblib.dump(train_dataset.le, 'label_encoder.pkl')

val_dataset = FusionDataset(VAL_DIR, VAL_CSV, is_train=False, scaler=train_dataset.scaler, le=train_dataset.le)

train_size = len(train_dataset)
val_size = len(val_dataset)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 4. KHỞI TẠO MÔ HÌNH VÀ THÔNG SỐ ---
print(f"[*] Khởi tạo mô hình {MODEL_NAME.upper()} Đa Phương Thức")
fusion_model = XRayFusionModel().to(DEVICE)

criterion_ce = nn.CrossEntropyLoss()
criterion_focal = FocalLoss(alpha=0.25, gamma=3.0)

optimizer = optim.Adam(fusion_model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)

# --- 5. CẤU HÌNH CHIẾN LƯỢC 2 GIAI ĐOẠN ---
# Giai đoạn 1 chỉ chiếm 1/4 tổng số epoch (VD: 40 epoch thì GĐ1 chạy 10, GĐ2 chạy 30)
PHASE_SHIFT_EPOCH = max(5, EPOCHS // 4) 

PATIENCE = 5 # Dừng sớm sau 5 epoch không giảm val_loss
best_val_loss = float('inf')
epochs_no_improve = 0

print(f"\n================ BẮT ĐẦU HUẤN LUYỆN TRÊN {DEVICE} ================")
print(f"[*] Lộ trình: GĐ1 (Nền tảng) đến Epoch {PHASE_SHIFT_EPOCH} | GĐ2 (Ca khó) đến Epoch {EPOCHS}")

for epoch in range(EPOCHS):
    start_time = time.time()
    
    # --- LOGIC CHỐNG SỐC KHI CHUYỂN GIAI ĐOẠN ---
    if epoch == PHASE_SHIFT_EPOCH:
        print("\n[!] BƯỚC VÀO GIAI ĐOẠN 2: ÉP HỌC CA KHÓ")
        print("    -> Đang nạp lại trọng số xịn nhất của Giai đoạn 1...")
        fusion_model.load_state_dict(torch.load(f'FUSION_{MODEL_NAME}_best.pth', map_location=DEVICE))
        
        print("    -> Giảm Learning Rate xuống 10 lần để chống sốc đồ thị Loss...")
        for param_group in optimizer.param_groups:
            param_group['lr'] = param_group['lr'] * 0.1
            
        # Reset kỷ lục cho chặng đua mới
        best_val_loss = float('inf')
        epochs_no_improve = 0
        scheduler.best = float('inf') # Reset luôn bộ theo dõi của scheduler

    # Thiết lập luật chơi cho từng giai đoạn
    if epoch < PHASE_SHIFT_EPOCH:
        current_criterion = criterion_ce
        use_mixup = False
        phase_name = "[GĐ1: Dễ - CE]"
    else:
        current_criterion = criterion_focal
        use_mixup = True
        phase_name = "[GĐ2: Khó - Focal+Mixup]"

    # --- TRAIN ---
    fusion_model.train()
    running_loss = 0.0

    train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} {phase_name}")
    for inputs, meta, labels, _ in train_bar:
        inputs, meta, labels = inputs.to(DEVICE), meta.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        if use_mixup:
            inputs, meta, labels_a, labels_b, lam = mixup_data(inputs, meta, labels)
            outputs = fusion_model(inputs, meta)
            loss = mixup_criterion(current_criterion, outputs, labels_a, labels_b, lam)
        else:
            outputs = fusion_model(inputs, meta)
            loss = current_criterion(outputs, labels)

        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        train_bar.set_postfix(loss=loss.item())

    # --- VALIDATION ---
    fusion_model.eval()
    val_loss = 0.0
    
    with torch.no_grad():
        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]")
        for inputs, meta, labels, _ in val_bar:
            inputs, meta, labels = inputs.to(DEVICE), meta.to(DEVICE), labels.to(DEVICE)
            outputs = fusion_model(inputs, meta)
            # Validation LUÔN DÙNG Cross Entropy để giữ hệ quy chiếu điểm số đồng nhất
            loss = criterion_ce(outputs, labels) 
            val_loss += loss.item() * inputs.size(0)

    epoch_val_loss = val_loss / val_size
    time_elapsed = time.time() - start_time
    
    print(f"--> Tổng kết Epoch {epoch+1}: Val Loss {epoch_val_loss:.4f} | Tgian: {time_elapsed:.0f}s")
    
    scheduler.step(epoch_val_loss)

    # --- ĐÁNH GIÁ DỪNG SỚM (EARLY STOPPING) ---
    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        epochs_no_improve = 0
        torch.save(fusion_model.state_dict(), f'FUSION_{MODEL_NAME}_best.pth')
        print(f"    [+] Kỷ lục mới! Đã lưu trọng số.")
    else:
        epochs_no_improve += 1
        print(f"    [-] Val Loss không giảm ({epochs_no_improve}/{PATIENCE})")
        
        if epochs_no_improve >= PATIENCE:
            print(f"\n[!] KÍCH HOẠT DỪNG SỚM TẠI EPOCH {epoch+1}. Mô hình đã đạt đỉnh.")
            break

print(f"\n[*] HUẤN LUYỆN HOÀN TẤT. Trọng số cực phẩm nằm tại: FUSION_{MODEL_NAME}_best.pth")
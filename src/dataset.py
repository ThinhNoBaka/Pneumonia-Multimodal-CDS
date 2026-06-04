import os
import torch
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
import torchvision.transforms.functional as TF
from sklearn.preprocessing import StandardScaler, LabelEncoder
from PIL import Image
import cv2
import numpy as np
import random


# --- 1. CÁC HÀM TIỀN XỬ LÝ ---
def _preprocess_xray(image_np):
    """CLAHE + Otsu + morphological close. Trả về (thresh, gray)."""
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return thresh, gray


def _find_body_contour(thresh):
    """Tìm contour vùng cơ thể hợp lệ nhất."""
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0

    h, w = thresh.shape
    best_cnt = None
    best_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > best_area and area < h * w * 0.95:
            x, y, vw, vh = cv2.boundingRect(cnt)
            aspect = max(vw, vh) / (min(vw, vh) + 1e-6)
            if aspect < 3.0:
                best_area = area
                best_cnt = cnt

    return best_cnt, best_area


def _generate_lung_mask(gray, best_cnt, best_area, h, w):
    """Tạo lung mask từ gray image + contour."""
    mask = np.zeros((h, w), dtype=np.float32)

    if best_cnt is None or best_area < h * w * 0.2:
        return mask

    body_mask = np.zeros((h, w), dtype=np.uint8)
    hull = cv2.convexHull(best_cnt)
    cv2.drawContours(body_mask, [hull], -1, 255, -1)

    body_pixels = gray[body_mask == 255]
    if len(body_pixels) == 0:
        return mask

    lung_threshold = np.percentile(body_pixels, 40)
    lung_mask = (gray < lung_threshold) & (body_mask == 255)

    belly_line = int(h * 0.75)
    lung_mask[belly_line:, :] = False

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    lung_mask = cv2.morphologyEx(lung_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    mask[lung_mask > 0] = 1.0
    return mask


def auto_crop_and_mask(image_pil):
    """Gộp auto_crop + lung_mask: chạy preprocessing 1 lần duy nhất."""
    img = np.array(image_pil)
    h, w = img.shape[:2]

    # Chạy CLAHE + Otsu 1 LẦN DUY NHẤT
    thresh, gray = _preprocess_xray(img)
    best_cnt, best_area = _find_body_contour(thresh)

    if best_cnt is not None and best_area > h * w * 0.2:
        hull = cv2.convexHull(best_cnt)
        x, y, vw, vh = cv2.boundingRect(hull)

        pad_x = int(vw * 0.05)
        pad_y = int(vh * 0.05)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + vw + pad_x)
        y2 = min(h, y + vh + pad_y)

        # Crop CẢ 3: ảnh RGB, gray, thresh — dùng chung kết quả preprocessing
        cropped_img = img[y1:y2, x1:x2]
        cropped_gray = gray[y1:y2, x1:x2]
        cropped_thresh = thresh[y1:y2, x1:x2]

        # Tìm contour trên thresh đã crop sẵn (KHÔNG chạy lại CLAHE)
        cropped_cnt, cropped_area = _find_body_contour(cropped_thresh)
        mask = _generate_lung_mask(cropped_gray, cropped_cnt, cropped_area,
                                   cropped_img.shape[0], cropped_img.shape[1])
    else:
        mask = np.zeros((h, w), dtype=np.float32)
        cropped_img = img

    # Dilate mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.dilate(mask, kernel, iterations=1)

    return Image.fromarray(cropped_img), mask


# --- 2. CẤU HÌNH TRANSFORM ---
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


# --- 3. CLASS DATASET ---
class FusionDataset(Dataset):
    def __init__(self, root_dir, csv_file, is_train=True, scaler=None, le=None):
        self.root_dir = root_dir
        self.df = pd.read_csv(csv_file)
        self.is_train = is_train

        if self.is_train:
            self.le = LabelEncoder()
            self.df['Gender'] = self.le.fit_transform(self.df['Gender'])
            self.scaler = StandardScaler()
            self.df[['Age', 'WBC_Count', 'CRP_Level']] = self.scaler.fit_transform(self.df[['Age', 'WBC_Count', 'CRP_Level']])
        else:
            if scaler is None or le is None:
                raise ValueError("Bắt buộc truyền scaler và le khi is_train=False")
            self.le = le
            self.scaler = scaler
            self.df['Gender'] = self.le.transform(self.df['Gender'])
            self.df[['Age', 'WBC_Count', 'CRP_Level']] = self.scaler.transform(self.df[['Age', 'WBC_Count', 'CRP_Level']])

        self.image_files = []
        self.targets = []
        for label in ['NORMAL', 'PNEUMONIA']:
            label_dir = os.path.join(root_dir, label)
            if os.path.exists(label_dir):
                for f in os.listdir(label_dir):
                    if f in self.df['X_ray_image_name'].values:
                        self.image_files.append((f, label))
                        self.targets.append(1 if label == 'PNEUMONIA' else 0)

        self.eraser = transforms.RandomErasing(p=0.4, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0) if is_train else None

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name, label_name = self.image_files[idx]
        img_path = os.path.join(self.root_dir, label_name, img_name)

        # 1. Đọc ảnh → crop + mask trong 1 lần
        image = Image.open(img_path).convert('RGB')
        image, mask_np = auto_crop_and_mask(image)
        mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8))

        # 2. Augmentation (Train)
        if self.is_train:
            angle = random.uniform(-10, 10)
            tx = int(random.uniform(-0.05, 0.05) * image.width)
            ty = int(random.uniform(-0.05, 0.05) * image.height)

            image = TF.affine(image, angle=angle, translate=(tx, ty), scale=1.0, shear=0)
            mask_pil = TF.affine(mask_pil, angle=angle, translate=(tx, ty), scale=1.0, shear=0)

        # 3. Tensor + Hard Masking
        image_tensor = TF.to_tensor(TF.resize(image, (224, 224)))
        mask_tensor = TF.to_tensor(TF.resize(mask_pil, (224, 224)))
        image_masked = image_tensor * mask_tensor

        # 4. Normalize
        image_final = normalize(image_masked)

        # 5. Random Erasing (Train)
        if self.eraser is not None:
            image_final = self.eraser(image_final)

        # 6. Dữ liệu lâm sàng
        meta_row = self.df[self.df['X_ray_image_name'] == img_name].iloc[0]
        meta_data = torch.tensor([meta_row['Age'], meta_row['Gender'], meta_row['WBC_Count'], meta_row['CRP_Level']], dtype=torch.float)
        label = 1 if label_name == 'PNEUMONIA' else 0

        return image_final, meta_data, label, mask_tensor

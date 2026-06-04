import torch
import os

# Đường dẫn hệ thống
BASE_DIR = r"D:\XRAYMULTI\sources"
TRAIN_DIR = os.path.join(BASE_DIR, "TRAIN")
VAL_DIR = os.path.join(BASE_DIR, "VAL")
TEST_DIR = os.path.join(BASE_DIR, "TEST")

# Đường dẫn metadata
TRAIN_CSV = os.path.join(BASE_DIR, "train_metadata.csv")
VAL_CSV = os.path.join(BASE_DIR, "val_metadata.csv")
TEST_CSV = os.path.join(BASE_DIR, "test_metadata.csv")

# Thiết bị phần cứng
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Siêu tham số (Hyperparameters) - VRAM 4GB GTX 1650
BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 5e-5

# Cấu hình Model
MODEL_NAME = "seresnet50"
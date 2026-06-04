import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import shap
import warnings

warnings.filterwarnings("ignore")


class GradCAMAnalyzer:
    """GradCAM với nhiều cải tiến cho X-ray viêm phổi.

    Cải tiến:
    - target: 'layer4' (mặc định) hook vào layer4 (7x7) của backbone
    - target: 'layer3' hook vào layer3 (14x14) cho phân giải cao hơn
    - method: 'gradcam' (mặc định) hoặc 'gradcam++'
    - clinical_aware: tách riêng contribution của image branch
    """

    def __init__(self, model, device, target='layer4', method='gradcam'):
        self.model = model
        self.device = device
        self.target = target
        self.method = method
        self.gradients = None
        self.activations = None

    def _get_target_layer(self):
        if self.target == 'layer3':
            return self.model.feature_extractor.layer3
        elif self.target == 'layer4':
            return self.model.feature_extractor
        else:
            raise ValueError(f"target không hợp lệ: {self.target}")

    def _compute_cam(self, gradients, feature_maps):
        if self.method == 'gradcam':
            weights = np.mean(gradients, axis=(1, 2))
            cam = np.zeros(feature_maps.shape[1:], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * feature_maps[i]
        elif self.method == 'gradcam++':
            # GradCAM++: trọng số = gradient^2 / (2*gradient^2 + sum(a*gradient^3))
            # numerator
            grad_2 = gradients ** 2
            grad_3 = gradients ** 3
            sum_grad3 = np.sum(feature_maps * grad_3, axis=(1, 2), keepdims=True)
            denom = 2.0 * grad_2 + sum_grad3
            denom = np.where(denom != 0.0, denom, 1e-8)
            weights = np.sum(grad_2 / denom * gradients, axis=(1, 2))
            cam = np.zeros(feature_maps.shape[1:], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * feature_maps[i]
        else:
            raise ValueError(f"method không hợp lệ: {self.method}")

        cam = np.maximum(cam, 0)
        return cam

    def _normalize_cam(self, cam, target_size=(224, 224)):
        cam = cv2.resize(cam, target_size)
        cam = cam - np.min(cam)
        cam = cam / (np.max(cam) + 1e-8)
        return cam

    def generate(self, img_tensor, meta_tensor, target_class=None):
        """GradCAM cơ bản — tương thích ngược với code cũ."""
        self.model.eval()
        self.gradients = None
        self.activations = None

        def forward_hook(module, input, output):
            self.activations = output
            output.register_hook(backward_hook)

        def backward_hook(grad):
            self.gradients = grad

        target_layer = self._get_target_layer()
        hook_handle = target_layer.register_forward_hook(forward_hook)

        img_tensor.requires_grad_(True)
        output = self.model(img_tensor, meta_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        class_loss = output[0, target_class]
        class_loss.backward()

        hook_handle.remove()

        gradients = self.gradients.cpu().data.numpy()[0]
        feature_maps = self.activations.cpu().data.numpy()[0]

        cam = self._compute_cam(gradients, feature_maps)
        cam = self._normalize_cam(cam)

        return cam, target_class

    def generate_clinical_aware(self, img_tensor, meta_tensor, target_class=None):
        """GradCAM chỉ trên image branch — loại bỏ influence của clinical features.

        Hữu ích khi alpha thấp (model dựa nhiều vào clinical) để thấy
        chính xác model dùng vùng nào trên ảnh.
        """
        self.model.eval()
        self.gradients = None
        self.activations = None

        def forward_hook(module, input, output):
            self.activations = output
            output.register_hook(backward_hook)

        def backward_hook(grad):
            self.gradients = grad

        target_layer = self._get_target_layer()
        hook_handle = target_layer.register_forward_hook(forward_hook)

        img_tensor.requires_grad_(True)

        # Forward pass 1 lần duy nhất qua model
        output = self.model(img_tensor, meta_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Lấy alpha từ gated classifier
        fusion_vec = self.model.fusion_vector
        img_dim = self.model.classifier.img_dim
        h_img = fusion_vec[:, :img_dim]
        h_meta = fusion_vec[:, img_dim:]
        alpha = self.model.classifier.attention_gate(fusion_vec)

        # Tạo output chỉ từ image contribution (zero clinical)
        fused_img_only = alpha * h_img  # chỉ dùng image, bỏ clinical
        output_img = self.model.classifier.fc(fused_img_only)

        self.model.zero_grad()
        class_loss = output_img[0, target_class]
        class_loss.backward()

        hook_handle.remove()

        gradients = self.gradients.cpu().data.numpy()[0]
        feature_maps = self.activations.cpu().data.numpy()[0]

        cam = self._compute_cam(gradients, feature_maps)
        cam = self._normalize_cam(cam)

        return cam, target_class

    def generate_with_lung_mask(self, img_tensor, meta_tensor, lung_mask_np, target_class=None):
        """GradCAM masked bởi vùng phổi — chỉ hiển thị attention trong vùng phổi.

        Args:
            lung_mask_np: numpy array binary (H, W), 1 = vùng phổi, 0 = nền
        """
        cam, target_class = self.generate(img_tensor, meta_tensor, target_class)

        # Resize lung mask về cùng kích thước CAM
        lung_mask_resized = cv2.resize(lung_mask_np.astype(np.float32), (224, 224))
        lung_mask_resized = (lung_mask_resized > 0.5).astype(np.float32)

        # Mask CAM: chỉ giữ attention trong vùng phổi
        cam_masked = cam * lung_mask_resized

        # Re-normalize
        cam_masked = cam_masked - np.min(cam_masked)
        cam_masked = cam_masked / (np.max(cam_masked) + 1e-8)

        return cam_masked, target_class


class SHAPAnalyzer:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    def analyze(self, images, metas):
        with torch.no_grad():
            _ = self.model(images, metas)
            background_fusion_data = self.model.fusion_vector.cpu().numpy()

        def wrapper_classifier(fusion_input_tensor):
            tensor_input = torch.tensor(fusion_input_tensor, dtype=torch.float32).to(self.device)
            with torch.no_grad():
                output = self.model.classifier(tensor_input)
            return output.cpu().numpy()

        explainer = shap.KernelExplainer(wrapper_classifier, background_fusion_data)
        shap_values = explainer.shap_values(background_fusion_data)

        shap_vals_target = shap_values[1] if isinstance(shap_values, list) else shap_values
        return shap_vals_target, background_fusion_data

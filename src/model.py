import torch
import torch.nn as nn
import timm


class GatedClassifier(nn.Module):
    def __init__(self, img_dim, meta_dim, num_classes):
        super(GatedClassifier, self).__init__()
        self.img_dim = img_dim
        self.meta_dim = meta_dim
        concat_dim = img_dim + meta_dim
        self.attention_gate = nn.Sequential(
            nn.Linear(concat_dim, 1),
            nn.Sigmoid()
        )
        self.meta_proj = nn.Linear(meta_dim, img_dim)
        self.fc = nn.Linear(img_dim, num_classes)

    def forward(self, concat_vector):
        h_img = concat_vector[:, :self.img_dim]
        h_meta = concat_vector[:, self.img_dim:]
        alpha = self.attention_gate(concat_vector)  # (B, 1)
        h_meta_proj = self.meta_proj(h_meta)  # (B, img_dim)
        fused_features = alpha * h_img + (1 - alpha) * h_meta_proj
        return self.fc(fused_features)


class XRayFusionModel(nn.Module):
    def __init__(self, img_dim=128, meta_dim=64):
        super(XRayFusionModel, self).__init__()

        self.feature_extractor = timm.create_model('seresnet50', pretrained=True, num_classes=0, global_pool='')
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.img_proj = nn.Sequential(
            nn.Linear(2048, img_dim),
            nn.BatchNorm1d(img_dim),
            nn.ReLU()
        )

        self.meta_branch = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, meta_dim),
            nn.ReLU()
        )

        self.classifier = GatedClassifier(img_dim=img_dim, meta_dim=meta_dim, num_classes=2)
        self.fusion_vector = None

    def forward(self, img, meta):
        spatial_features = self.feature_extractor(img)
        pooled = self.pool(spatial_features)

        x1 = torch.flatten(pooled, 1)
        h_img = self.img_proj(x1)
        h_meta = self.meta_branch(meta)

        self.fusion_vector = torch.cat((h_img, h_meta), dim=1)
        return self.classifier(self.fusion_vector)

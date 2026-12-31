"""CLIP image network, augmentation and triplet loss for re-ID training (CamNorm-ReID)."""
import math, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMG_H, IMG_W = 256, 128          # size fed to the network (clips are stored at 128 x 64 and enlarged on the GPU)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def clip_vit(name='openai/clip-vit-base-patch16'):
    from transformers import CLIPVisionModel, CLIPVisionConfig
    if name == 'tiny':  # random small model, for code tests only
        return CLIPVisionModel(CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                                num_attention_heads=2, image_size=224, patch_size=16, projection_dim=16))
    return CLIPVisionModel.from_pretrained(name)


class ReIDNet(nn.Module):
    def __init__(self, n_ids, name='openai/clip-vit-base-patch16'):
        super().__init__()
        self.vit = clip_vit(name)
        dim = self.vit.config.hidden_size
        self.neck = nn.BatchNorm1d(dim); self.neck.bias.requires_grad_(False)
        self.cls = nn.Linear(dim, n_ids, bias=False)
        nn.init.normal_(self.cls.weight, std=0.001)
        self.register_buffer('mean', torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(CLIP_STD).view(1, 3, 1, 1))

    def frames(self, x):
        """x: (B,T,3,h,w) float in 0..1 -> (B,dim) average over the frames."""
        B, T = x.shape[:2]
        x = x.flatten(0, 1)
        x = F.interpolate(x, size=(IMG_H, IMG_W), mode='bilinear', align_corners=False)
        x = (x - self.mean) / self.std
        o = self.vit(pixel_values=x, interpolate_pos_encoding=True).pooler_output
        return o.view(B, T, -1).mean(1)

    def forward(self, x):
        f = self.frames(x)
        b = self.neck(f)
        return f, b, self.cls(b)


# ---------------------------------------------------------------- clips
def to_tensor(frames_u8):
    return torch.from_numpy(frames_u8).permute(0, 3, 1, 2).float().div(255)


def augment(x, rng, flip=True):
    """x: (B,T,3,h,w) on the GPU. Same flip / crop / erase for all frames of one clip."""
    B, T, C, H, W = x.shape
    out = x.clone()
    for i in range(B):
        if flip and rng.rand() < 0.5: out[i] = out[i].flip(-1)
        # random shift (pad 8% then crop back)
        ph, pw = int(H * 0.08), int(W * 0.08)
        p = F.pad(out[i], (pw, pw, ph, ph), mode='replicate')
        dy, dx = rng.randint(0, 2 * ph + 1), rng.randint(0, 2 * pw + 1)
        out[i] = p[:, :, dy:dy + H, dx:dx + W]
        # brightness / contrast
        out[i] = ((out[i] - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1)).clamp(0, 1)
        if rng.rand() < 0.5:  # random erasing
            eh, ew = int(H * rng.uniform(0.1, 0.4)), int(W * rng.uniform(0.2, 0.6))
            y, xx = rng.randint(0, H - eh + 1), rng.randint(0, W - ew + 1)
            out[i][:, :, y:y + eh, xx:xx + ew] = torch.rand(T, C, 1, 1, device=x.device)
    return out


def triplet_hard(f, y, margin=0.3):
    f = F.normalize(f, dim=1)
    dist = (2 - 2 * f @ f.T).clamp_min(1e-12).sqrt()
    same = y[:, None] == y[None, :]
    dp = (dist * same).max(1).values
    dn = (dist + 1e5 * same).min(1).values
    return F.relu(dp - dn + margin).mean()
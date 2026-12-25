"""CamNorm-ReID on MARS: the two models (CLIP only and the full model). Same networks as for iLIDS-VID, with camera normalisation for 6 cameras."""
import math, random, types
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
N_CAMS = 6
IMG_H, IMG_W = 256, 128          # size fed to the network (the MARS images already have this size)
VJ_S = 256                       # frame height fed to V-JEPA
VJ_NAME = 'facebook/vjepa2-vitl-fpc64-256'
CLIP_NAME = 'openai/clip-vit-base-patch16'
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IM_MEAN = (0.485, 0.456, 0.406); IM_STD = (0.229, 0.224, 0.225)
FLIP_PERM = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]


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


def load_vjepa(name=VJ_NAME, half=False):
    from transformers import AutoModel, VJEPA2Config, VJEPA2Model
    if name == 'tiny':
        return VJEPA2Model(VJEPA2Config(crop_size=VJ_S, frames_per_clip=4, hidden_size=64, num_attention_heads=4, num_hidden_layers=4,
                                        mlp_ratio=2.0, pred_hidden_size=32, pred_num_hidden_layers=1, pred_num_attention_heads=2))
    try: m = AutoModel.from_pretrained(name, dtype=torch.float16 if half else torch.float32)
    except TypeError: m = AutoModel.from_pretrained(name, torch_dtype=torch.float16 if half else torch.float32)
    return m


def set_grid(vj, gh, gw):
    """Give V-JEPA 2 the true patch layout (gh rows x gw columns per time step).
    The library numbers the patch positions as if every frame were square, which is wrong for our tall 256 x 128 frames."""
    def position_ids(self, x, masks=None):
        assert masks is None
        i = torch.arange(x.size(1), device=x.device); per = gh * gw
        return i // per, (i % per) // gw, i % gw          # time step, row, column of every patch
    for layer in vj.encoder.layer:
        assert hasattr(layer.attention, 'get_position_ids'), 'unexpected V-JEPA 2 code'
        layer.attention.get_position_ids = types.MethodType(position_ids, layer.attention)


def prep_float(x, mode):
    B, T = x.shape[:2]
    y = F.interpolate(x.flatten(0, 1), size=(VJ_S, VJ_S // 2), mode='bilinear', align_corners=False)
    mean = torch.tensor(IM_MEAN, device=y.device).view(1, 3, 1, 1); std = torch.tensor(IM_STD, device=y.device).view(1, 3, 1, 1)
    y = (y - mean) / std
    if mode == 'box':
        pad = VJ_S // 4
        y = F.pad(y, (pad, pad, 0, 0))
    return y.view(B, T, 3, *y.shape[-2:])


def grid_of(mode):
    return (VJ_S // 16, VJ_S // 16 if mode == 'box' else VJ_S // 32)


class CamNorm(nn.Module):
    """Camera normalization inside the model: every feature channel is standardized with the running mean and spread of ITS camera."""
    def __init__(self, dim, momentum=0.05, n_cams=N_CAMS):
        super().__init__()
        self.m = momentum
        self.register_buffer('mean', torch.zeros(n_cams, dim)); self.register_buffer('var', torch.ones(n_cams, dim)); self.register_buffer('init', torch.zeros(n_cams))

    def forward(self, x, cam, update=True):   # x (B,N,D), cam (B,)
        if self.training and update:
            with torch.no_grad():
                for c in range(self.mean.shape[0]):
                    sel = cam == c
                    if sel.sum() == 0: continue
                    xs = x[sel].float().flatten(0, 1)
                    mu, var = xs.mean(0), xs.var(0, unbiased=False)
                    if self.init[c] == 0: self.mean[c], self.var[c], self.init[c] = mu, var, 1
                    else: self.mean[c].lerp_(mu, self.m); self.var[c].lerp_(var, self.m)
        mu = self.mean[cam].unsqueeze(1).to(x.dtype); sd = (self.var[cam].unsqueeze(1) + 1e-5).sqrt().to(x.dtype)
        return (x - mu) / sd


class FullModel(nn.Module):
    def __init__(self, n_ids, cfg, vj_name=VJ_NAME):
        super().__init__()
        self.cfg = cfg
        self.use_vj = cfg.get('vjepa', True)
        dm = cfg.get('dm', 384)
        self.T = cfg.get('n_frames', 4)          # frames per clip read by every branch (4 or 8)
        self.gh, self.gw = grid_of(cfg['mode'])
        self.ph, self.pw = (4, 4) if cfg['mode'] == 'box' else (4, 2)
        self.camnorm = None
        if self.use_vj:
            self.vj = load_vjepa(vj_name)
            set_grid(self.vj, self.gh, self.gw)
            self.enc = self.vj.encoder
            dim = self.vj.config.hidden_size
            L = len(self.enc.layer); self.n_train = min(cfg.get('n_train_blocks', 6), L)
            for p in self.vj.parameters(): p.requires_grad = False
            for l in self.enc.layer[L - self.n_train:]:
                for p in l.parameters(): p.requires_grad = True
            for p in self.enc.layernorm.parameters(): p.requires_grad = True
            self.camnorm = CamNorm(dim) if cfg.get('camnorm', True) else None
            self.proj = nn.Linear(dim, dm)
            self.pos = nn.Parameter(torch.zeros(1, self.T // 2 * self.ph * self.pw, dm)); nn.init.normal_(self.pos, std=0.02)
        self.use_pose = cfg.get('pose', True)
        if self.use_pose:
            self.pose_mlp = nn.Sequential(nn.Linear(36, dm), nn.GELU(), nn.Linear(dm, dm))
            self.pose_missing = nn.Parameter(torch.zeros(dm)); self.pose_time = nn.Parameter(torch.zeros(1, self.T, dm))
            nn.init.normal_(self.pose_time, std=0.02)
        self.use_clip = cfg.get('clip', False)
        if self.use_clip:            # appearance branch: the CLIP image model (all its blocks are tuned)
            assert cfg['mode'] == 'rect', 'the CLIP branch needs the rect input'
            self.clip = clip_vit('tiny' if vj_name == 'tiny' else cfg.get('clip_name', 'openai/clip-vit-base-patch16'))
            for fn in ('activation_checkpointing_enable', 'gradient_checkpointing_enable'):
                if hasattr(self.clip, fn):
                    try: getattr(self.clip, fn)(); break
                    except Exception: pass
            cd = self.clip.config.hidden_size
            self.camnorm_clip = CamNorm(cd) if cfg.get('camnorm', True) else None
            self.use_aux = cfg.get('aux', False)      # direct identity head on the CLIP frame features (the fused path alone has to learn from scratch)
            if self.use_aux:
                self.neck_a = nn.BatchNorm1d(cd); self.neck_a.bias.requires_grad_(False)
                self.cls_a = nn.Linear(cd, n_ids, bias=False); nn.init.normal_(self.cls_a.weight, std=0.001)
            self.proj_clip = nn.Linear(cd, dm); self.clip_pos = nn.Parameter(torch.zeros(1, self.T, dm)); nn.init.normal_(self.clip_pos, std=0.02)
            self.register_buffer('im_mean', torch.tensor(IM_MEAN).view(1, 3, 1, 1)); self.register_buffer('im_std', torch.tensor(IM_STD).view(1, 3, 1, 1))
            self.register_buffer('cl_mean', torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)); self.register_buffer('cl_std', torch.tensor(CLIP_STD).view(1, 3, 1, 1))
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, dm))
        layer = nn.TransformerEncoderLayer(dm, 6 if dm % 6 == 0 else 4, dm * 2, dropout=0.1, batch_first=True, norm_first=True, activation='gelu')
        self.fuse = nn.TransformerEncoder(layer, cfg.get('fuse_layers', 2))
        self.out_ln = nn.LayerNorm(dm)
        self.neck = nn.BatchNorm1d(dm); self.neck.bias.requires_grad_(False)
        self.cls = nn.Linear(dm, n_ids, bias=False); nn.init.normal_(self.cls.weight, std=0.001)
        self.use_wm = cfg.get('wm', True) and self.use_vj      # the world model predicts V-JEPA states, so it needs the V-JEPA branch
        if self.use_wm:
            self.wm = nn.Sequential(nn.Linear(dm + (dm if self.use_pose else 0), dm * 2), nn.GELU(), nn.Linear(dm * 2, dm))

    def visual_tokens(self, x):
        enc = self.enc
        with torch.no_grad():
            h = enc.embeddings(x)
            for l in enc.layer[:len(enc.layer) - self.n_train]: h = l(h, None)[0]
        for l in enc.layer[len(enc.layer) - self.n_train:]:
            h = checkpoint(lambda t, l=l: l(t, None)[0], h, use_reentrant=False) if self.training else l(h, None)[0]
        return enc.layernorm(h)

    def visual_part(self, x, cam, update=True):
        """V-JEPA 2 tokens of the frames x (2 frames per time step): pooled, camera-normalised, projected, plus position."""
        B = x.shape[0]; steps = x.shape[1] // 2; n = self.ph * self.pw
        tok = self.visual_tokens(x)
        tok = tok.view(B, steps, self.gh, self.gw, -1).permute(0, 1, 4, 2, 3).flatten(0, 1)        # (B*steps,D,gh,gw)
        tok = F.adaptive_avg_pool2d(tok.float(), (self.ph, self.pw)).flatten(2).transpose(1, 2)      # (B*steps,ph*pw,D)
        tok = tok.reshape(B, steps * n, -1)
        if self.camnorm is not None: tok = self.camnorm(tok, cam, update=update)
        return self.proj(tok) + self.pos[:, :steps * n]

    def forward(self, x, pose, pmask, cam):
        """x (B,T,3,H,W) prepared frames in time order; pose (B,T,36); pmask (B,T) 1 = pose available; cam (B,) 0 to 5."""
        B = x.shape[0]
        seq = [self.cls_tok.expand(B, -1, -1)]
        v = None
        if self.use_vj:
            v = self.visual_part(x, cam)
            seq = [self.cls_tok.expand(B, -1, -1).to(v.dtype), v]
        if self.use_clip:
            T = x.shape[1]
            img = x.flatten(0, 1).float() * self.im_std + self.im_mean                   # back to 0..1 pixels (rect input)
            img = (img - self.cl_mean) / self.cl_std
            ct = self.clip(pixel_values=img, interpolate_pos_encoding=True).pooler_output.float().view(B, T, -1)
            if self.camnorm_clip is not None: ct = self.camnorm_clip(ct, cam)
            seq.append((self.proj_clip(ct) + self.clip_pos).to(seq[0].dtype))
        pt = None
        if self.use_pose:
            pt = self.pose_mlp(pose)
            pt = torch.where(pmask.unsqueeze(-1) > 0, pt, self.pose_missing.expand_as(pt)) + self.pose_time
            seq.append(pt)
        h = self.fuse(torch.cat(seq, 1))
        f = self.out_ln(h[:, 0])
        b = self.neck(f)
        out = {'feat': f, 'bn': b, 'logits': self.cls(b)}
        if self.use_clip and self.use_aux:
            ca = ct.mean(1); ba = self.neck_a(ca)
            out.update({'feat_a': ca, 'logits_a': self.cls_a(ba), 'bn': torch.cat([F.normalize(b.float(), dim=1), F.normalize(ba.float(), dim=1)], 1)})
        if self.use_wm and self.training:     # world model: predict the state of the 2nd half of the frames from the 1st half (+ its poses)
            half = self.T // 2                             # frames in each half: 2 (setting A) or 4 (setting B)
            n = half // 2 * self.ph * self.pw              # V-JEPA tokens of one half
            # the 1st half is encoded ON ITS OWN, so it cannot see the 2nd half it has to predict
            z1 = self.visual_part(x[:, :half], cam, update=False).mean(1)
            z2 = v[:, n:].mean(1)                          # target: the 2nd half as seen in the whole clip (no gradient)
            inp = z1 if pt is None else torch.cat([z1, pt[:, :half].mean(1)], 1)
            out['wm_loss'] = 1 - F.cosine_similarity(self.wm(inp), z2.detach(), dim=1).mean()
        return out


def flip_pose(pv):
    """pv (B,4,36) -> mirrored left/right (x -> -x, left and right joints swapped)."""
    P = pv[..., :24].reshape(*pv.shape[:-1], 12, 2).clone(); V = pv[..., 24:].clone()
    P[..., 0] = -P[..., 0]
    return torch.cat([P[..., FLIP_PERM, :].flatten(-2), V[..., FLIP_PERM]], -1)
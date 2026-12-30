"""Feature vectors from pretrained CLIP and V-JEPA 2, without any re-ID training (CamNorm-ReID)."""
import types
import numpy as np
import torch, torch.nn.functional as F

H, W = 256, 128
CLIP_NAME = 'openai/clip-vit-base-patch16'
VJ_NAME = 'facebook/vjepa2-vitl-fpc64-256'
STATS = {'clip': ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
         'vjepa': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))}
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float16 if DEV == 'cuda' else torch.float32


class Clips(torch.utils.data.Dataset):
    """One item: the 8 frames of setting B in time order, and which of them are the pose-diverse and the evenly spaced ones."""
    def __init__(self, diverse, even, read):
        self.diverse, self.even, self.read = diverse, even, read

    def __len__(self):
        return len(self.diverse)

    def __getitem__(self, i):
        both = np.concatenate([self.diverse[i], self.even[i]])
        order = np.argsort(both, kind='stable')
        frames = np.stack([self.read(int(g)) for g in both[order]])
        return torch.from_numpy(frames), torch.from_numpy(np.where(order < 4)[0]), torch.from_numpy(np.where(order >= 4)[0])


class CacheReader:
    """Reads a MARS frame from the packed file."""
    def __init__(self, cache):
        self.cache = cache

    def __call__(self, g):
        return np.asarray(self.cache.get(g))


class ArrayReader:
    """Reads an iLIDS-VID frame from the array of all frames."""
    def __init__(self, frames):
        self.frames = frames

    def __call__(self, g):
        return self.frames[g]


def load_clip(name=CLIP_NAME):
    from transformers import CLIPVisionModel
    return CLIPVisionModel.from_pretrained(name).to(DEV, DTYPE).eval()


def load_vjepa(name=VJ_NAME):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(name, dtype=DTYPE).to(DEV).eval()
    set_grid(m, H // 16, W // 16)
    return m


def set_grid(vj, gh, gw):
    """Give V-JEPA 2 the true patch layout (gh rows x gw columns per time step).
    The library numbers the patch positions as if every frame were square, which is wrong for tall frames."""
    def position_ids(self, x, masks=None):
        assert masks is None
        i = torch.arange(x.size(1), device=x.device); per = gh * gw
        return i // per, (i % per) // gw, i % gw
    for layer in vj.encoder.layer:
        assert hasattr(layer.attention, 'get_position_ids'), 'unexpected V-JEPA 2 code'
        layer.attention.get_position_ids = types.MethodType(position_ids, layer.attention)


def prepare(frames_u8, kind):
    """(B,T,h,w,3) uint8 -> (B,T,3,H,W) normalised for the model."""
    B, T = frames_u8.shape[:2]
    x = frames_u8.to(DEV).flatten(0, 1).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
    mean, std = (torch.tensor(v, device=DEV).view(1, 3, 1, 1) for v in STATS[kind])
    return ((x - mean) / std).view(B, T, 3, H, W).to(DTYPE)


def two_views(f, g):
    """Average of the normal and the mirrored view, each scaled to length 1 first."""
    return F.normalize(F.normalize(f.float(), dim=1) + F.normalize(g.float(), dim=1), dim=1).cpu().numpy()


@torch.no_grad()
def clip_vectors(net, loader, log=print):
    out = {'A': [], 'E': [], 'B': []}
    for k, (frames, pos_a, pos_e) in enumerate(loader):
        x = prepare(frames, 'clip'); B, T = x.shape[:2]
        per = []                                        # CLIP reads one frame at a time, so each frame is encoded once
        for view in (x, x.flip(-1)):
            o = net(pixel_values=view.flatten(0, 1), interpolate_pos_encoding=True).pooler_output
            per.append(o.float().view(B, T, -1))
        rows = torch.arange(B, device=DEV)[:, None]
        for key, pos in (('A', pos_a), ('E', pos_e), ('B', None)):
            f, g = [(p if pos is None else p[rows, pos.to(DEV)]).mean(1) for p in per]
            out[key].append(two_views(f, g))
        if (k + 1) % 100 == 0: log('%d/%d batches' % (k + 1, len(loader)))
    return {key: np.concatenate(v) for key, v in out.items()}


@torch.no_grad()
def vjepa_vectors(net, loader, log=print):
    """V-JEPA 2 reads a clip as a whole, so it runs once for each frame list. The vector is the mean of its patch features."""
    out = {'A': [], 'E': [], 'B': []}
    for k, (frames, pos_a, pos_e) in enumerate(loader):
        x = prepare(frames, 'vjepa'); rows = torch.arange(len(x), device=DEV)[:, None]
        for key, pos in (('A', pos_a), ('E', pos_e), ('B', None)):
            clip = x if pos is None else x[rows, pos.to(DEV)]
            f, g = [net.get_vision_features(v).float().mean(1) for v in (clip, clip.flip(-1))]
            out[key].append(two_views(f, g))
        if (k + 1) % 100 == 0: log('%d/%d batches' % (k + 1, len(loader)))
    return {key: np.concatenate(v) for key, v in out.items()}
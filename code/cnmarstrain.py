"""CamNorm-ReID on MARS: clips from the frame cache, training with resume and a time limit, test vectors, camera normalisation and scores."""
import json, math, time
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cnpose as WP, cnmars as M, cnmarsframes as MF, cnmarsmodel as N

DEV = N.DEV


class Part:
    """One part of MARS (train or test): tracklet table, poses, chosen frames and the frame cache."""
    def __init__(self, split, tracks, feat_dir):
        feat_dir = Path(feat_dir)
        self.tracks = tracks
        self.pid, self.cam = tracks[:, 2].copy(), tracks[:, 3] - 1
        self.pose = MF.load_pose(feat_dir / ('pose_%s.npz' % split))
        self.sel = {4: np.load(feat_dir / ('sel_%s_A.npy' % split)), 8: np.load(feat_dir / ('sel_%s_B.npy' % split))}
        self.cache = MF.FrameCache(feat_dir / 'cache' / ('%s_frames' % split))


def train_frames(part, t, n_frames, rng):
    """Frames of a training tracklet, chosen anew every time: 4 frames with different poses (from a random half of the good frames);
    with 8 frames also one random candidate frame from each quarter of the tracklet. Time order."""
    cp = MF.tracklet_pose(part.pose, t)
    sel, _ = MF.select_diverse(cp, int(part.tracks[t, 0]) - 1, int(part.tracks[t, 1]) - 1, rng=rng)
    if n_frames == 8:
        g = cp[0]; e = np.linspace(0, len(g), 5)
        ex = np.array([g[min(len(g) - 1, int(rng.uniform(e[k], e[k + 1])))] for k in range(4)])
        sel = np.sort(np.concatenate([sel, ex]))
    return sel


def clip_of(part, t, n_frames, rng=None):
    """Frames (T,256,128,3) uint8, pose vectors (T,36) and pose mask (T,) of tracklet t. rng given = training choice."""
    sel = part.sel[n_frames][t] if rng is None else train_frames(part, t, n_frames, rng)
    gidx, P, V, ok = MF.tracklet_pose(part.pose, t)
    frames = np.stack([np.asarray(part.cache.get(int(g))) for g in sel])
    pv = np.zeros((len(sel), 36), np.float32); pm = np.zeros(len(sel), np.float32)
    for i, g in enumerate(sel):
        j = int(np.argmin(np.abs(gidx - g)))
        if gidx[j] == g and ok[j]:
            pv[i] = np.concatenate([P[j].reshape(-1), V[j]]); pm[i] = 1
    return frames, pv, pm


class Clips(Dataset):
    """Item key (tracklet, seed): seed None = the fixed test frames."""
    def __init__(self, part, n_frames): self.part, self.n_frames = part, n_frames
    def __getitem__(self, key):
        t, seed = key
        fr, pv, pm = clip_of(self.part, t, self.n_frames, None if seed is None else np.random.default_rng(seed))
        return torch.from_numpy(fr), torch.from_numpy(pv), torch.from_numpy(pm), int(self.part.cam[t]), int(self.part.pid[t])


def loader(part, n_frames, batches, workers):
    return DataLoader(Clips(part, n_frames), batch_sampler=batches, num_workers=workers, pin_memory=DEV == 'cuda', persistent_workers=False)


def epoch_batches(clips_of, people, P, K, rng):
    """Every training person once per epoch: P people x K tracklets in each step."""
    order = rng.permutation(people); out = []
    for it in range(len(people) // P):
        keys = []
        for p in order[it * P:(it + 1) * P]:
            own = clips_of[p]
            for t in rng.choice(own, K, replace=len(own) < K): keys.append((int(t), int(rng.randint(2 ** 31 - 1))))
        out.append(keys)
    return out


def build(kind, n_ids, setting):
    if kind == 'full': return N.FullModel(n_ids, setting, N.VJ_NAME)
    net = N.ReIDNet(n_ids, N.CLIP_NAME)
    for fn in ('activation_checkpointing_enable', 'gradient_checkpointing_enable'):
        if hasattr(net.vit, fn):
            try: getattr(net.vit, fn)(); break
            except Exception: pass
    return net


def to_device(batch):
    fr, pv, pm, cam, pid = batch
    x = fr.to(DEV, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255
    return x, pv.to(DEV), pm.to(DEV), cam.to(DEV).long(), pid


def forward(kind, net, setting, x, pv, pm, cam):
    if kind == 'full': return net(N.prep_float(x, setting['mode']), pv, pm, cam)
    f, b, lg = net(x)
    return {'feat': f, 'bn': b, 'logits': lg}


def train(kind, setting, n_frames, part, out_dir, tag, epochs, seed=0, P=8, K=4, workers=4, deadline=None, max_steps=None, ckpt_every=3, log=print):
    """Trains one model. Saves a checkpoint every few epochs and when the deadline (time.time()) is passed; a saved checkpoint is continued.
    Returns (net, history), or (None, history) when it stopped at the deadline. max_steps: only a short speed test (no checkpoint)."""
    N.seed_all(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    people = np.unique(part.pid[part.pid > 0]); label = {int(p): i for i, p in enumerate(people)}
    clips_of = {p: np.where(part.pid == p)[0] for p in people}
    net = build(kind, len(people), setting).to(DEV)
    named = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    if kind == 'full':
        groups = [{'params': [p for n, p in named if not n.startswith(('vj.', 'clip.'))], 'lr': 5e-4},
                  {'params': [p for n, p in named if n.startswith('vj.')], 'lr': 2e-5},
                  {'params': [p for n, p in named if n.startswith('clip.')], 'lr': setting.get('lr_clip', 1e-5)}]
    else:
        groups = [{'params': [p for n, p in named if n.startswith('vit.')], 'lr': 1e-5},
                  {'params': [p for n, p in named if not n.startswith('vit.')], 'lr': 1e-3}]
    opt = torch.optim.AdamW([g for g in groups if g['params']], weight_decay=1e-4)
    iters = len(people) // P; total = epochs * iters; warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=DEV == 'cuda')
    ck = out_dir / (tag + '_ckpt.pt'); ep0 = 0; hist = []
    if ck.exists() and max_steps is None:
        s = torch.load(ck, map_location=DEV)
        net.load_state_dict(s['net']); opt.load_state_dict(s['opt']); sched.load_state_dict(s['sched']); scaler.load_state_dict(s['scaler']); ep0 = s['ep']; hist = s['hist']
        log('continuing from epoch %d' % ep0)

    def save(ep):
        tmp = out_dir / (tag + '_ckpt.tmp')
        torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'ep': ep, 'hist': hist}, tmp)
        tmp.replace(ck)

    for ep in range(ep0, epochs):
        net.train(); t0 = time.time(); tl, wl, marks = [], [], []
        batches = epoch_batches(clips_of, people, P, K, np.random.RandomState(1000 * seed + ep))
        if max_steps is not None: batches = batches[:max_steps]
        for batch in loader(part, n_frames, batches, workers):
            x, pv, pm, cam, pid = to_device(batch)
            aug = np.random.RandomState((seed * 1000003 + ep * 1009 + len(tl)) % (2 ** 31))
            flips = torch.from_numpy(aug.rand(len(x)) < 0.5).to(DEV)
            x = torch.where(flips.view(-1, 1, 1, 1, 1), x.flip(-1), x); pv = torch.where(flips.view(-1, 1, 1), N.flip_pose(pv), pv)
            x = N.augment(x, aug, flip=False)
            y = torch.tensor([label[int(p)] for p in pid], device=DEV)
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
                o = forward(kind, net, setting, x, pv, pm, cam)
            loss = F.cross_entropy(o['logits'].float(), y, label_smoothing=0.1) + N.triplet_hard(o['feat'].float(), y)
            if 'logits_a' in o:
                loss = loss + F.cross_entropy(o['logits_a'].float(), y, label_smoothing=0.1) + N.triplet_hard(o['feat_a'].float(), y)
            if 'wm_loss' in o:
                loss = loss + setting.get('wm_weight', 0.2) * o['wm_loss'].float(); wl.append(o['wm_loss'].item())
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 5.0)
            scaler.step(opt); scaler.update(); sched.step(); tl.append(loss.item()); marks.append(time.time())
        if max_steps is not None:
            step = (marks[-1] - marks[1]) / (len(marks) - 2) if len(marks) > 2 else (marks[-1] - t0) / len(marks)
            return net, [{'sec_per_step': step, 'steps_per_epoch': iters, 'loss': float(np.mean(tl))}]
        rec = {'epoch': ep + 1, 'loss': float(np.mean(tl)), 'sec': time.time() - t0}
        if wl: rec['wm_loss'] = float(np.mean(wl))
        assert np.isfinite(rec['loss']), 'the loss is not a number'
        hist.append(rec); log(rec)
        late = deadline is not None and time.time() > deadline
        if (ep + 1) % ckpt_every == 0 or ep + 1 == epochs or late: save(ep + 1)
        if late and ep + 1 < epochs: return None, hist
    return net, hist


@torch.no_grad()
def embed(kind, net, setting, n_frames, part, ids, workers=4, bs=32):
    """One vector per tracklet of `ids` (average of the normal and the mirrored view). Returns (len(part.tracks), d), zeros elsewhere."""
    net.eval(); out = None
    batches = [[(int(t), None) for t in ids[s:s + bs]] for s in range(0, len(ids), bs)]
    done = 0
    for batch in loader(part, n_frames, batches, workers):
        x, pv, pm, cam, _ = to_device(batch)
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == 'cuda'):
            b = F.normalize(forward(kind, net, setting, x, pv, pm, cam)['bn'].float(), dim=1)
            b2 = F.normalize(forward(kind, net, setting, x.flip(-1), N.flip_pose(pv), pm, cam)['bn'].float(), dim=1)
        b = F.normalize(b + b2, dim=1).cpu().numpy()
        if out is None: out = np.zeros((len(part.tracks), b.shape[1]), np.float32)
        out[ids[done:done + len(b)]] = b; done += len(b)
    return out


def cam_norm(fit_f, fit_cam, f, cam, mode):
    """Camera normalisation: the mean (and spread) of every camera are measured on the TRAINING tracklets and removed from the test vectors."""
    if mode == 'none': return f
    out = f.copy()
    for c in np.unique(cam):
        own = fit_f[fit_cam == c]
        assert len(own) > 1, 'no training tracklets for camera %d' % c
        out[cam == c] = f[cam == c] - own.mean(0)
        if mode == 'zscore': out[cam == c] /= own.std(0) + 1e-6
    return out


def scores(train_f, train_part, test_f, test_part, query_idx, mode):
    """Official MARS scores of the test vectors. Gallery = all test tracklets that are not queries (junk is ignored)."""
    real = np.where(train_part.pid > 0)[0]
    used = np.where(test_part.pid != -1)[0]
    g_f = test_f.copy()
    g_f[used] = cam_norm(train_f[real], train_part.cam[real], test_f[used], test_part.cam[used], mode)
    gal = np.setdiff1d(used, query_idx)
    return M.evaluate_mars(g_f[query_idx], g_f[gal], test_part.pid[query_idx], test_part.cam[query_idx], test_part.pid[gal], test_part.cam[gal])
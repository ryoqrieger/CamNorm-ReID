"""CamNorm-ReID on MARS: candidate frames, body pose for many tracklets in parallel, pose-diverse frame choice, and a packed frame cache."""
import io, os, sys, time, pickle
from pathlib import Path
import numpy as np
from PIL import Image

CAND_CHOICES = (16, 14, 12, 10, 8)     # candidate frames per tracklet, the largest that fits the time budget is used


def candidate_frames(first, last, cand_max):
    """Image numbers (0-based, inside the split's list) of the candidate frames of a tracklet: all frames if it is short, else evenly spaced."""
    n = last - first + 1
    if n <= cand_max: return np.arange(first, last + 1)
    return np.unique(np.linspace(first, last, cand_max).round().astype(np.int64))


def choose_cand_max(sec_per_frame, n_procs, lengths, budget_h):
    """The largest number of candidates per tracklet whose estimated pose time fits the budget (hours)."""
    for cm in CAND_CHOICES:
        est_h = float(np.minimum(lengths, cm).sum()) * sec_per_frame / (n_procs * 0.85) / 3600
        if est_h <= budget_h: return cm, est_h
    return CAND_CHOICES[-1], est_h


# ---------------------------------------------------------------- pose in parallel
_W = {}

def _init(code_dir, model_path, train_src, test_src):
    sys.path.insert(0, code_dir)
    import cnpose, cnmars
    _W['P'] = cnpose
    _W['detect'] = cnpose.make_detector(model_path)
    _W['store'] = cnmars.ImageStore(train_src, test_src)


def _work(job):
    split, tid, pairs = job
    P_ = _W['P']; detect = _W['detect']; store = _W['store']
    n = len(pairs)
    gidx = np.array([g for g, _ in pairs], np.int64)
    P = np.zeros((n, 12, 2), np.float32); V = np.zeros((n, 12), np.float32); ok = np.zeros(n, bool); X = np.zeros((n, 12, 3), np.float32)
    for j, (g, name) in enumerate(pairs):
        r = P_.pose_one(detect, np.asarray(store.read(split, name)))
        if r is None: continue
        p, v, torso = P_.normalise_pose(r[0], r[1])
        P[j], V[j], X[j] = p, v, r[2][P_.JOINTS12]
        ok[j] = (v >= P_.VIS_THR).sum() >= P_.MIN_JOINTS and torso >= P_.MIN_TORSO_PX
    return split, tid, gidx, P, V, ok, X


def make_jobs(split, tracks, names, cand_max):
    jobs = []
    for tid, (s, e, pid, cam) in enumerate(tracks):
        if pid == -1: continue                       # junk tracklets are never scored
        g = candidate_frames(int(s) - 1, int(e) - 1, cand_max)
        jobs.append((split, tid, [(int(x), names[int(x)]) for x in g]))
    return jobs


def run_pose(jobs, part_dir, tag, n_procs, code_dir, model_path, train_src, test_src, limit_s, chunk=200, log=print):
    """Runs pose on all jobs, in chunks that are saved as they finish. Chunks that are already saved are skipped."""
    import multiprocessing as mp
    part_dir = Path(part_dir); part_dir.mkdir(parents=True, exist_ok=True)
    chunks = [jobs[i:i + chunk] for i in range(0, len(jobs), chunk)]
    todo = [i for i in range(len(chunks)) if not (part_dir / ('%s_%05d.pkl' % (tag, i))).exists()]
    log('%s: %d chunks, %d already saved, %d to do' % (tag, len(chunks), len(chunks) - len(todo), len(todo)))
    t0 = time.time(); complete = True
    if todo:
        ctx = mp.get_context('spawn')
        with ctx.Pool(n_procs, initializer=_init, initargs=(code_dir, str(model_path), str(train_src), str(test_src))) as pool:
            for k, i in enumerate(todo):
                if time.time() - t0 > limit_s:
                    complete = False; log('%s: time limit reached, stopping (the finished chunks are saved)' % tag); break
                res = pool.map(_work, chunks[i], chunksize=4)
                with open(part_dir / ('%s_%05d.pkl' % (tag, i)), 'wb') as f: pickle.dump(res, f)
                if (k + 1) % 5 == 0 or k == len(todo) - 1:
                    el = time.time() - t0; left = el / (k + 1) * (len(todo) - k - 1)
                    log('%s: %d/%d chunks | %.1f min elapsed | about %.1f min left' % (tag, k + 1, len(todo), el / 60, left / 60))
    return complete


def assemble_pose(part_dir, tag, n_tracks, out_file):
    """Joins the saved chunks into one file: for every tracklet its candidate frames and their normalised poses."""
    got = {}
    for f in sorted(Path(part_dir).glob('%s_*.pkl' % tag)):
        for split, tid, gidx, P, V, ok, X in pickle.load(open(f, 'rb')): got[tid] = (gidx, P, V, ok, X)
    empty = (np.zeros(0, np.int64), np.zeros((0, 12, 2), np.float32), np.zeros((0, 12), np.float32), np.zeros(0, bool), np.zeros((0, 12, 3), np.float32))
    parts = [got.get(t, empty) for t in range(n_tracks)]
    off = np.cumsum([0] + [len(p[0]) for p in parts])
    np.savez(out_file, off=off, gidx=np.concatenate([p[0] for p in parts]), P=np.concatenate([p[1] for p in parts]),
             V=np.concatenate([p[2] for p in parts]), ok=np.concatenate([p[3] for p in parts]),
             X=np.concatenate([p[4] for p in parts]))
    return len(got)


def load_pose(f):
    z = np.load(f); return {k: z[k] for k in z.files}


def tracklet_pose(pose, t):
    s, e = pose['off'][t], pose['off'][t + 1]
    return pose['gidx'][s:e], pose['P'][s:e], pose['V'][s:e], pose['ok'][s:e]


# ---------------------------------------------------------------- frame choice
def select_diverse(cp, first, last, k=4, rng=None, keep=0.5):
    """k frames of a tracklet with different body poses (greedy farthest-point choice, in time order).
    cp = (gidx, P, V, ok) of the tracklet's candidates. rng given: choose among a random half of the good frames (training).
    Fewer than k good frames: the rest are filled with evenly spaced frames; a tracklet with fewer than k frames repeats frames.
    Returns (image numbers, how many were chosen by pose)."""
    import cnpose as WP
    gidx, P, V, ok = cp
    cand = np.where(ok)[0]
    if rng is not None and len(cand) > k:
        cand = np.sort(rng.choice(cand, max(k, int(round(keep * len(cand)))), replace=False))
    sel = []
    if len(cand) >= 1:
        D = WP.pose_dist(P[cand], V[cand])
        mid = int(np.argmin(D.sum(1))) if rng is None else int(rng.integers(len(cand)))
        sel = [mid]
        while len(sel) < min(k, len(cand)):
            mind = D[:, sel].min(1).copy()
            for s_ in sel: mind[s_] = -1
            for j in range(len(cand)):
                if any(abs(int(gidx[cand[j]]) - int(gidx[cand[s_]])) < WP.MIN_SEP for s_ in sel): mind[j] = -1
            if mind.max() <= 0: break
            sel.append(int(np.argmax(mind)))
        while len(sel) < min(k, len(cand)):     # short tracklet: the spacing rule blocks the rest, so take the most different good frames left
            mind = D[:, sel].min(1).copy()
            for s_ in sel: mind[s_] = -1
            sel.append(int(np.argmax(mind)))
    chosen = [int(gidx[cand[s_]]) for s_ in sel]
    n_pose = len(chosen)
    if len(chosen) < k:
        for g in even_frames(gidx, k):
            if len(chosen) >= k: break
            if int(g) not in chosen: chosen.append(int(g))
        i = 0
        while len(chosen) < k:                      # a tracklet with fewer than k different frames
            chosen.append(int(gidx[i % len(gidx)])); i += 1
    return np.sort(np.array(chosen)), n_pose


def even_frames(gidx, k=4):
    """k evenly spaced frames out of the candidate frames (the middle of each of k equal parts of the tracklet)."""
    pos = ((np.arange(k) + 0.5) / k * len(gidx)).astype(int)
    return gidx[np.minimum(pos, len(gidx) - 1)]


def pose_spread(cp, frames):
    """How different are the poses of these frames? (mean pairwise normalised pose distance; NaN if a pose is missing.)"""
    import cnpose as WP
    gidx, P, V, ok = cp
    pos = [int(np.argmin(np.abs(gidx - g))) for g in frames]
    if not all(ok[p] for p in pos) or len(set(pos)) < 2: return np.nan
    D = WP.pose_dist(P[pos], V[pos]); n = len(pos)
    return float(D[np.triu_indices(n, 1)].mean())


# ---------------------------------------------------------------- packed frame cache
def pack_frames(store, split, names, ids, out_prefix, log=print):
    """Copies the original jpg bytes of the chosen images into one file (no re-compression). Returns the total size in bytes.
    Images that are already in a cache file of the same name are taken from it, so only the missing ones are read from the dataset."""
    ids = np.unique(np.asarray(ids, np.int64))
    off = np.zeros(len(ids) + 1, np.int64)
    old = FrameCache(out_prefix) if Path(str(out_prefix) + '.bin').exists() and Path(str(out_prefix) + '_index.npz').exists() else None
    tmp = str(out_prefix) + '.tmp'
    with open(tmp, 'wb') as f:
        for k, i in enumerate(ids):
            b = old.raw(i) if old is not None and old.has(i) else store.raw(split, names[int(i)])
            f.write(b); off[k + 1] = off[k] + len(b)
            if (k + 1) % 50000 == 0: log('%s: %d/%d images packed' % (split, k + 1, len(ids)))
    old = None
    os.replace(tmp, str(out_prefix) + '.bin')
    np.savez(str(out_prefix) + '_index.npz', ids=ids, off=off)
    return int(off[-1])


class FrameCache:
    """Reads a packed image by its image number."""
    def __init__(self, out_prefix):
        z = np.load(str(out_prefix) + '_index.npz'); self.ids, self.off = z['ids'], z['off']
        self.path = str(out_prefix) + '.bin'; self._mm = None

    def __getstate__(self):
        d = dict(self.__dict__); d['_mm'] = None; return d

    def has(self, i):
        k = np.searchsorted(self.ids, i); return k < len(self.ids) and self.ids[k] == i

    def raw(self, i):
        """The bytes of the jpg file of an image."""
        if self._mm is None: self._mm = np.memmap(self.path, dtype=np.uint8, mode='r')
        k = np.searchsorted(self.ids, i)
        assert k < len(self.ids) and self.ids[k] == i, 'image %d is not in the cache' % i
        return self._mm[self.off[k]:self.off[k + 1]].tobytes()

    def get(self, i):
        return Image.open(io.BytesIO(self.raw(i))).convert('RGB')
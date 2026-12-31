"""MARS test tracklets for testing a model trained on another dataset (CamNorm-ReID)."""
from pathlib import Path
import numpy as np
import cnmarsframes as MF


def load(mars_dir):
    """Returns (data, info). data can be passed to the embedding functions of both models.
    info: person and camera of every scored tracklet, and the query and gallery rows."""
    f = Path(mars_dir) / 'features'
    ix = np.load(f / 'index.npz'); TE, QI = ix['test_tracks'], ix['query_idx']
    pose = MF.load_pose(f / 'pose_test.npz')
    sel = {4: np.load(f / 'sel_test_A.npy'), 8: np.load(f / 'sel_test_B.npy')}
    keep = np.where(TE[:, 2] != -1)[0]                          # junk tracklets are never scored
    cache = MF.FrameCache(f / 'cache' / 'test_frames')
    pid, cam = TE[keep, 2], TE[keep, 3] - 1

    def frames(i, n):
        return np.stack([np.asarray(cache.get(int(g))) for g in sel[n][keep[i]]])

    def get_frames(i, mode, rng=None):
        assert rng is None
        return frames(i, 4 if mode == 'diverse4' else 8)

    def get_clip(i, cfg, rng=None):
        assert rng is None
        n = cfg.get('n_frames', 4)
        gidx, P, V, ok = MF.tracklet_pose(pose, keep[i])
        pv, mask = np.zeros((n, 36), np.float32), np.zeros(n, np.float32)
        for k, g in enumerate(sel[n][keep[i]]):
            j = int(np.argmin(np.abs(gidx - g)))
            if abs(int(gidx[j]) - int(g)) <= 1 and ok[j]:
                pv[k], mask[k] = np.concatenate([P[j].reshape(-1), V[j]]), 1.0
        return frames(i, n), pv, mask

    q = np.array([np.searchsorted(keep, t) for t in QI])
    assert np.array_equal(keep[q], QI)
    g = np.where(~np.isin(keep, QI))[0]
    data = dict(pid=pid, cam=cam, get_frames=get_frames, get_clip=get_clip)
    return data, dict(pid=pid, cam=cam, query=q, gallery=g)
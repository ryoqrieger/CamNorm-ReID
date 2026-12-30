"""Camera normalisation of test vectors and re-ID scoring (CamNorm-ReID)."""
import numpy as np


def camera_normalise(feats, cams):
    """Each camera's mean and spread are measured on the given (test) vectors and removed. Only camera labels are used, never identities."""
    out = np.asarray(feats, np.float32).copy()
    for c in np.unique(cams):
        sel = cams == c
        out[sel] = (out[sel] - out[sel].mean(0)) / (out[sel].std(0) + 1e-6)
    return out


def evaluate(qf, gf, qid, gid, ranks=(1, 5, 10, 20)):
    """Cosine similarity. Rank-k (CMC) and mAP. qf,gf: numpy (n,d)."""
    qf = qf / (np.linalg.norm(qf, axis=1, keepdims=True) + 1e-12)
    gf = gf / (np.linalg.norm(gf, axis=1, keepdims=True) + 1e-12)
    sim = qf @ gf.T
    order = np.argsort(-sim, axis=1)
    match = (gid[order] == qid[:, None])
    cmc = np.zeros(len(gid)); aps = []
    for i in range(len(qid)):
        hits = np.where(match[i])[0]
        if len(hits) == 0: continue
        cmc[hits[0]:] += 1
        aps.append(np.mean([(k + 1) / (h + 1) for k, h in enumerate(hits)]))
    cmc /= len(aps)
    r = {'rank%d' % k: 100 * float(cmc[min(k, len(cmc)) - 1]) for k in ranks}
    r['mAP'] = 100 * float(np.mean(aps))
    return r
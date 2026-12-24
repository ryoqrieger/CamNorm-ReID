"""CamNorm-ReID on MARS: finding the files, reading the official lists, reading images, and the official scoring."""
import os, io, zipfile
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from PIL import Image

INFO_FILES = {
    'train_name': ['train_name.txt', 'train_name'],
    'test_name': ['test_name.txt', 'test_name'],
    'train_tracks': ['tracks_train_info.mat'],
    'test_tracks': ['tracks_test_info.mat'],
    'query': ['query_IDX.mat'],
}
IMAGE_SOURCES = {'bbox_train': ['bbox_train.zip', 'bbox_train'], 'bbox_test': ['bbox_test.zip', 'bbox_test']}


def find_files(root, max_depth=4):
    """Looks for the five list files and the two image sources below root. Person folders are never entered."""
    root = Path(root)
    found = {}
    wanted = dict(INFO_FILES); wanted.update(IMAGE_SOURCES)
    for dp, dn, fn in os.walk(root, followlinks=True):
        depth = len(Path(dp).relative_to(root).parts)
        for n in list(dn) + list(fn):
            for key, cands in wanted.items():
                if n in cands:
                    p = Path(dp) / n
                    # an unpacked folder is faster to read than a zip, so it wins when both are there
                    if key not in found or (p.is_dir() and not found[key].is_dir()):
                        found[key] = p
        dn[:] = [d for d in dn if not (d.isdigit() or d == '00-1') and depth + 1 < max_depth]
    return found


def read_names(path):
    with open(path, encoding='utf8', errors='ignore') as f:
        return [l.strip() for l in f if l.strip()]


def parse_names(names):
    """0001C1T0001F001.jpg -> person (0001 -> 1, 0000 distractor -> 0, 00-1 junk -> -1), camera 1 to 6, track, frame."""
    pid = np.array([-1 if n[:4] == '00-1' else int(n[:4]) for n in names])
    cam = np.array([int(n[5]) for n in names])
    track = np.array([int(n[7:11]) for n in names])
    frame = np.array([int(n[12:15]) for n in names])
    return pid, cam, track, frame


def read_mat(path, key):
    d = loadmat(str(path))
    keys = [k for k in d if not k.startswith('__')]
    return np.asarray(d[key] if key in d else d[keys[0]])


def load_index(files):
    """Reads the official lists. Tracklet rows are (first image, last image, person, camera); image numbers count from 1."""
    ix = {}
    ix['train_names'] = read_names(files['train_name'])
    ix['test_names'] = read_names(files['test_name'])
    ix['train_tracks'] = read_mat(files['train_tracks'], 'track_train_info').astype(np.int64)
    ix['test_tracks'] = read_mat(files['test_tracks'], 'track_test_info').astype(np.int64)
    ix['query_idx'] = read_mat(files['query'], 'query_IDX').reshape(-1).astype(np.int64) - 1
    return ix


def tracklet_names(names, row):
    return names[int(row[0]) - 1:int(row[1])]


class ImageStore:
    """Reads one image by its file name, from a zip file or from an unpacked folder."""
    def __init__(self, train_src, test_src):
        self.src = {'train': Path(train_src), 'test': Path(test_src)}
        self._zip, self._map, self._root = {}, {}, {}

    def __getstate__(self):
        d = dict(self.__dict__); d['_zip'] = {}; return d

    def _prepare(self, split):
        s = self.src[split]
        if s.is_dir():
            if split not in self._root:
                r = s
                if not (r / '0001').is_dir() and (r / s.name).is_dir(): r = r / s.name
                self._root[split] = r
        else:
            if split not in self._map:
                z = zipfile.ZipFile(s)
                self._map[split] = {m.rsplit('/', 1)[-1]: m for m in z.namelist() if m.lower().endswith('.jpg')}
                self._zip[split] = z
            elif split not in self._zip:
                self._zip[split] = zipfile.ZipFile(s)

    def has(self, split, name):
        self._prepare(split)
        if split in self._root: return (self._root[split] / name[:4] / name).exists()
        return name in self._map[split]

    def n_files(self, split):
        self._prepare(split)
        return len(self._map[split]) if split in self._map else None

    def raw(self, split, name):
        """The bytes of the original jpg file."""
        self._prepare(split)
        if split in self._root:
            return (self._root[split] / name[:4] / name).read_bytes()
        return self._zip[split].read(self._map[split][name])

    def read(self, split, name):
        return Image.open(io.BytesIO(self.raw(split, name))).convert('RGB')


def evaluate_mars(qf, gf, q_pid, q_cam, g_pid, g_cam, ks=(1, 5, 10, 20)):
    """Official MARS scoring. Vectors are compared by cosine similarity.
    For each query the gallery tracklets of junk (person -1) and of the same person in the same camera are ignored.
    Distractors (person 0) stay in the gallery as wrong answers.
    A query with no right answer left in the gallery cannot be answered by any model. Two averages are returned:
      rank1, rank5, ..., mAP          over the queries that have a right answer (the usual way to report MARS);
      all_rank1, ..., all_mAP         over all queries, where an unanswerable query counts as 0 (strict)."""
    qf = qf / np.linalg.norm(qf, axis=1, keepdims=True); gf = gf / np.linalg.norm(gf, axis=1, keepdims=True)
    sim = qf @ gf.T
    n, kmax = len(qf), max(ks)
    cmc, ap, valid = np.zeros((n, kmax)), np.zeros(n), np.zeros(n, bool)
    for i in range(n):
        keep = (g_pid != -1) & ~((g_pid == q_pid[i]) & (g_cam == q_cam[i]))
        match = (g_pid[keep] == q_pid[i])
        if not match.any(): continue
        valid[i] = True
        m = match[np.argsort(-sim[i][keep], kind='stable')]
        hits = np.where(m)[0]
        if hits[0] < kmax: cmc[i, hits[0]:] = 1
        ap[i] = np.mean((np.arange(len(hits)) + 1) / (hits + 1))
    out = {}
    for k in ks:
        out['rank%d' % k] = 100 * cmc[valid, k - 1].mean(); out['all_rank%d' % k] = 100 * cmc[:, k - 1].mean()
    out['mAP'] = 100 * ap[valid].mean(); out['all_mAP'] = 100 * ap.mean()
    out['queries'] = n; out['queries_with_a_right_answer'] = int(valid.sum())
    out['best_possible_rank1'] = 100 * valid.mean()
    return out

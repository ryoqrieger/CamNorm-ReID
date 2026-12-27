"""iLIDS-VID: reading the clips and making the 10 standard splits (CamNorm-ReID)."""
import re, tarfile, zipfile
from pathlib import Path
import numpy as np


# ---------------------------------------------------------------- data
def _natural(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', Path(p).name)]


def unpack(archive, out_dir):
    out_dir = Path(out_dir)
    if any(out_dir.rglob('sequences')):
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    a = str(archive)
    if a.endswith(('.tar', '.tgz', '.tar.gz')):
        with tarfile.open(a) as t: t.extractall(out_dir)
    elif a.endswith('.zip'):
        with zipfile.ZipFile(a) as z: z.extractall(out_dir)
    else:
        raise ValueError('Unknown archive type: ' + a)


def load_clips(data_dir, cache=None):
    """Returns dict: frames (N,128,64,3 uint8), start (n_clips+1,), cam (n_clips,), pid (n_clips,), names."""
    from PIL import Image
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    root = sorted(p for p in Path(data_dir).rglob('sequences') if p.is_dir())[0]
    cams = sorted(p for p in root.iterdir() if p.is_dir())
    assert len(cams) == 2, 'expected 2 cameras, found %d' % len(cams)
    persons = sorted(set.intersection(*[{q.name for q in c.iterdir() if q.is_dir()} for c in cams]))
    frames, start, cam, pid = [], [0], [], []
    for pi, pname in enumerate(persons):
        for ci, c in enumerate(cams):
            files = sorted((f for f in (c / pname).iterdir() if f.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp'}), key=_natural)
            for f in files:
                im = Image.open(f).convert('RGB')
                if im.size != (64, 128): im = im.resize((64, 128))
                frames.append(np.asarray(im))
            start.append(len(frames)); cam.append(ci); pid.append(pi)
    d = dict(frames=np.stack(frames), start=np.array(start), cam=np.array(cam), pid=np.array(pid), names=np.array(persons))
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True); np.savez(cache, **d)
    return d


def make_splits(n_people, n_splits=10, seed=0):
    """10 random half/half splits of the people (the usual iLIDS-VID protocol)."""
    rng = np.random.RandomState(seed)
    out = []
    for _ in range(n_splits):
        perm = rng.permutation(n_people)
        h = n_people // 2
        out.append((np.sort(perm[:h]), np.sort(perm[h:])))
    return out
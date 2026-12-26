"""Datasets. MNIST is read (never written) from MNIST_DIR and checked by SHA-256.

Split discipline
  train : first 50,000 training images   - streams and buffers
  diag  : next   5,000                   - counterfactual ground truth, analysis
  tune  : last   5,000                   - hyper-parameter selection
  test  : 10,000 official test images    - final reporting ONLY
"""
import gzip, hashlib, os
import numpy as np, torch

SHA = {      # of the decompressed idx files
 'train-images-idx3-ubyte': 'ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db',
 'train-labels-idx1-ubyte': '65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5',
 't10k-images-idx3-ubyte': '0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7',
 't10k-labels-idx1-ubyte': 'ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2',
}

def _read(name):
    """Finds name[.gz] anywhere under MNIST_DIR (Kaggle nests the files and renames '-idx' to '.idx')."""
    root = os.environ['MNIST_DIR']; want = {name, name + '.gz', name.replace('-idx', '.idx')}
    hits = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f in want]
    for p in hits:
        with open(p, 'rb') as f: b = f.read()
        if p.endswith('.gz'): b = gzip.decompress(b)
        if hashlib.sha256(b).hexdigest() == SHA[name]:
            if 'images' in name: return np.frombuffer(b, np.uint8, offset=16).reshape(-1, 28, 28)
            return np.frombuffer(b, np.uint8, offset=8).astype(np.int64)
    raise FileNotFoundError(f'no verified copy of {name} under {root}')

_cache = {}
def mnist(split, pool=2):
    """(X, y): X float32 (n, side, side) in [0,1]; pool=2 averages 2x2 blocks -> 14x14."""
    key = (split, pool)
    if key not in _cache:
        if split == 'test':
            X, y = _read('t10k-images-idx3-ubyte'), _read('t10k-labels-idx1-ubyte')
        else:
            X, y = _read('train-images-idx3-ubyte'), _read('train-labels-idx1-ubyte')
            s = {'train': slice(0, 50000), 'diag': slice(50000, 55000), 'tune': slice(55000, 60000)}[split]
            X, y = X[s], y[s]
        X = torch.from_numpy(X.astype(np.float32) / 255.)
        if pool > 1:
            X = torch.nn.functional.avg_pool2d(X[:, None], pool)[:, 0]
        _cache[key] = (X, torch.from_numpy(y.copy()))
    return _cache[key]

def rotate(X, deg):
    if deg % 360 == 0: return X
    a = np.deg2rad(deg)
    th = torch.tensor([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0]], dtype=torch.float32)
    g = torch.nn.functional.affine_grid(th[None].expand(len(X), -1, -1), (len(X), 1, *X.shape[1:]), align_corners=False)
    return torch.nn.functional.grid_sample(X[:, None], g, align_corners=False)[:, 0]

class Domain:
    """One task: an input transform plus a label map; optional class subset."""
    def __init__(self, name, x=lambda X: X, y=lambda t: t, classes=None):
        self.name, self.x, self.y, self.classes = name, x, y, classes
    def load(self, split, pool=2, take=None):
        """take: number of examples, or a Generator-driven callable n -> indices; the transform runs only on those."""
        X, y = mnist(split, pool)
        if self.classes is not None:
            m = torch.isin(y, torch.tensor(self.classes)); X, y = X[m], y[m]
        if take is not None:
            i = take(len(X)) if callable(take) else slice(0, take); X, y = X[i], y[i]
        return self.x(X).reshape(len(X), -1), self.y(y)

def permuted(n, seed, side=14):
    out = []
    for t in range(n):
        g = torch.Generator().manual_seed(10_000 * seed + t)
        p = torch.randperm(side * side, generator=g)
        out.append(Domain(f'perm{t}', lambda X, p=p: X.reshape(len(X), -1)[:, p]))
    return out

def rotated(angles):
    return [Domain(f'rot{a:g}', lambda X, a=a: rotate(X, a)) for a in angles]

def noisy(sigma, seed):
    def f(X):
        g = torch.Generator().manual_seed(seed + len(X))
        return (X + sigma * torch.randn(X.shape, generator=g)).clamp(0, 1)
    return Domain(f'noise{sigma:g}', f)

def split_classes(pairs=((0,1),(2,3),(4,5),(6,7),(8,9))):
    return [Domain(f'cls{"".join(map(str,c))}', classes=list(c)) for c in pairs]

def relabeled(seed):
    p = torch.randperm(10, generator=torch.Generator().manual_seed(seed))
    return Domain(f'relabel{seed}', y=lambda t: p[t])

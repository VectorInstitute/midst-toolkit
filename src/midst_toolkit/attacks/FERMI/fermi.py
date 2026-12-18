import json, os
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CELLS = json.loads((HERE / "configs.json").read_text())
PATH_FILE = Path(os.environ.get("FERMI_PATHS", HERE / "paths.json")).expanduser().resolve()
PATHS = json.loads(PATH_FILE.read_text())
N_MEM, N_CHAL = 1000, 100
MODES = {"single": 0, "fermi_pcsi": 1, "merged_pcsi": 2, "fermi_frsi": 3, "merged_frsi": 4}


def data_path(key, name=None):
    value = PATHS[key] if name is None else PATHS[key][name]
    return PATH_FILE.parent / Path(value).expanduser()


def required(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing input")
    return path


class Att(nn.Module):
    def __init__(s, d, c):
        super().__init__()
        L, k = [], d
        for _ in range(c["a_layers"] - 1):
            L += [nn.Linear(k, c["a_h"]), nn.BatchNorm1d(c["a_h"]), nn.ReLU(), nn.Dropout(c["a_drop"])]
            k = c["a_h"]
        s.net = nn.Sequential(*L, nn.Linear(k, 1))

    def forward(s, x):
        return s.net(x).squeeze(-1)


class Block(nn.Module):
    def __init__(s, h, p):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h), nn.LayerNorm(h), nn.Dropout(p))

    def forward(s, x):
        return x + s.f(x)


def Mapper(d, o, c):
    h = c["m_h"]
    return nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), *[Block(h, c["m_drop"]) for _ in range(c["m_blocks"])], nn.Linear(h, o))


def coral(a, b, dual=False):
    d = a.shape[1]
    a, b = a - a.mean(0, keepdim=True), b - b.mean(0, keepdim=True)
    n, m = len(a) - 1, len(b) - 1
    if dual:
        return ((a @ a.T).square().sum() / n**2 + (b @ b.T).square().sum() / m**2 - 2 * (a @ b.T).square().sum() / (n * m)) / (4 * d * d)
    return torch.norm(a.T @ a / n - b.T @ b / m, p="fro") ** 2 / (4 * d * d)


def prep(kind, X):
    if kind == "raw":
        return lambda x: x
    if kind == "log":
        return lambda x: torch.log1p(x.clamp_min(0))
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6
    return lambda x: (x - mu) / sd


def rng(seed):
    torch.manual_seed(seed)
    g = torch.Generator(device=dev)
    g.manual_seed(seed)
    return g


def batches(n, bs, g):
    p = torch.randperm(n, device=dev, generator=g)
    return [p[i:i + bs] for i in range(0, n, bs)]


def fit_attacker(X, y, c, g):
    a = Att(X.shape[1], c).to(dev)
    opt = torch.optim.AdamW(a.parameters(), lr=c["a_lr"], weight_decay=c["a_wd"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["a_epochs"] * ((len(X) + c["a_bs"] - 1) // c["a_bs"]))
    for _ in range(c["a_epochs"]):
        a.train()
        for i in batches(len(X), c["a_bs"], g):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(a(X[i]), y[i]).backward()
            opt.step(); sch.step()
    return a.eval()


def fit_mapper(Xs, Xm, c, g, dual=False):
    m = Mapper(Xs.shape[1], Xm.shape[1], c).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=c["m_lr"], weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["m_epochs"])
    for _ in range(c["m_epochs"]):
        m.train()
        for i in batches(len(Xs), 256, g):
            opt.zero_grad()
            o = m(Xs[i])
            loss = F.mse_loss(o, Xm[i])
            if c["coral"] > 0:
                loss = loss + c["coral"] * coral(o, Xm[i], dual)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sch.step()
    return m.eval()


def fit_e2e(m, a, Xs, Xm, y, c, g, freeze=False):
    opt = torch.optim.AdamW(list(a.parameters()) + ([] if freeze else list(m.parameters())), lr=c["e_lr"], weight_decay=c["a_wd"])
    for _ in range(c["e_epochs"]):
        m.train(not freeze); a.train()
        for i in batches(len(Xs), c["a_bs"], g):
            opt.zero_grad()
            with torch.set_grad_enabled(not freeze):
                z = m(Xs[i])
            loss = F.binary_cross_entropy_with_logits(a(z), y[i])
            if c["e_recon"] > 0 and not freeze:
                loss = loss + c["e_recon"] * F.mse_loss(z, Xm[i])
            loss.backward(); opt.step()
    return m.eval(), a.eval()


@torch.no_grad()
def score(f, X):
    return torch.cat([f(X[i:i + 4096]) for i in range(0, len(X), 4096)]).cpu().numpy()


def fermi_fit(c, Xs, Xm, y, seed, freeze=False, hook=None):
    g = rng(seed)
    ps, pm = prep(c["prep"], Xs), prep(c["prep"], Xm)
    Xs_p, Xm_p = ps(Xs), pm(Xm)
    m = fit_mapper(Xs_p, Xm_p, c, g, c.get("dual", False))
    if hook:
        hook(m, ps, pm)
    with torch.no_grad():
        Z = m(Xs_p)
    a = fit_attacker(Z, y, c, g)
    if c["e_epochs"] > 0:
        m, a = fit_e2e(m, a, Xs_p, Xm_p, y, c, g, freeze)
    return m, a, ps, pm


def train_eval(mode, c, Xs, Xm, y, evals, seed, **kw):
    """evals: list of (single, multi) tensors; returns one score vector per pair."""
    if mode == "fermi":
        m, a, ps, _ = fermi_fit(c, Xs, Xm, y, seed, **kw)
        return [score(lambda x: a(m(x)), ps(e[0])) for e in evals]
    g = rng(seed)
    ps, pm = prep(c["prep"], Xs), prep(c["prep"], Xm)
    a = fit_attacker(ps(Xs) if mode == "single" else pm(Xm), y, c, g)
    return [score(a, ps(e[0]) if mode == "single" else pm(e[1])) for e in evals]


def run_modes(c, Xtr, y, Ev, seed=0, modes=None, **kw):
    """Xtr[stream]: tensor, Ev[stream]: list of tensors per target; returns {mode: [scores per target]}."""
    modes = modes or [m for m in MODES if m == "single" or m.split("_")[1] in Xtr]
    out = {}
    for m in modes:
        k, st = ("single", "single") if m == "single" else m.split("_")
        out[m] = train_eval(k, c, Xtr["single"], Xtr[st], y, list(zip(Ev["single"], Ev[st])), seed, **kw)
    return out


def metrics(y, s, emp=False):
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=not emp)
    t = (lambda f: tpr[fpr <= f].max()) if emp else (lambda f: np.interp(f, fpr, tpr))
    return np.array([roc_auc_score(y, s), t(0.1), t(0.01)])


def summarize(labels, S, emp=False):
    """-> {mode: (mean[auc,tpr10,tpr1], sd ddof=1 over targets)}"""
    R = {m: np.array([metrics(l, s, emp) for l, s in zip(labels, v)]) for m, v in S.items()}
    return {m: (r.mean(0), r.std(0, ddof=1)) for m, r in R.items()}


def show(R):
    print(f"{'setting':13s}{'AUC':>16s}{'TPR@10':>16s}{'TPR@1':>16s}")
    for m, (mu, sd) in R.items():
        print(f"{m:13s}" + "".join(f"{a:9.4f}±{b:.4f}" for a, b in zip(mu, sd)))


class Data:
    """15 folders; features [15, rows, d] (white-box) or <root>/{train,surrogate}/folder_NN (black-box)."""

    def __init__(s, root, split, streams, bb=False, targets=None, shadows=None):
        root = Path(root)
        s.root, s.bb, s.streams, s.cache = root, bb, streams, {}
        with np.load(required(root / "meta.npz")) as meta:
            s.src = meta["src"]
        p = np.random.default_rng(split).permutation(15) + 1
        s.targets = targets or sorted(map(int, p[:5]))
        s.shadows = shadows or sorted(set(range(1, 16)) - set(s.targets))

    def get(s, pop, st, f):
        k = (pop, st, f) if s.bb else st
        if k not in s.cache:
            folder = s.root / ("train" if pop == "train" else "surrogate") / f"folder_{f + 1:02d}" if s.bb else s.root
            s.cache[k] = np.load(required(folder / f"{st}.npy"), mmap_mode="r")
        return s.cache[k] if s.bb else s.cache[k][f]

    def X(s, pop, st, mi, ri):
        out = None
        for f in np.unique(mi):
            w = mi == f
            a = s.get(pop, st, int(f))[ri[w]]
            out = np.empty((len(mi), a.shape[1]), np.float32) if out is None else out
            out[w] = a
        return torch.as_tensor(out, device=dev)

    def train_set(s, n):
        mi, ri, y = [], [], []
        for k in s.shadows:
            non = np.random.default_rng(10000 + k).choice(np.flatnonzero(np.isin(s.src[k - 1], [f for f in s.shadows if f != k])), n, replace=False)
            for rows, l in ((non, 0), (np.arange(n), 1)):
                mi.append(np.full(n, k - 1)); ri.append(rows); y.append(np.full(n, l))
        return [np.concatenate(v) for v in (mi, ri, y)]

    def groups(s):
        G = []
        for k in s.targets:
            non = np.random.default_rng(30000 + k).choice(np.flatnonzero(np.isin(s.src[k - 1], [f for f in s.targets if f != k])), N_CHAL, replace=False)
            G.append((np.full(2 * N_CHAL, k - 1), np.r_[non, N_MEM + np.arange(N_CHAL)], np.r_[np.zeros(N_CHAL), np.ones(N_CHAL)]))
        return G

    def tensors(s, c, groups=None):
        mi, ri, y = s.train_set(c["n_per"])
        G = groups or s.groups()
        tr = {st: s.X("train", st, mi, ri) for st in s.streams}
        ev = {st: [s.X("eval", st, g[0], g[1]) for g in G] for st in s.streams}
        return tr, torch.tensor(y, dtype=torch.float32, device=dev), ev, G, (mi, ri)


def cell_data(cell):
    C = CELLS[cell]
    root = data_path("bb") / C["model"] / C["dataset"] if C["kind"] == "bb" else data_path("wb", C["feats"])
    return C, Data(root, C["split"], C["streams"], bb=C["kind"] == "bb")


def ts_data(ds):
    """TabSyn white-box: <ts>/plans/<ds>.json and <ts>/features/<ds>/folder_NN/<stream>.npy"""
    W = data_path("ts")
    plan = json.loads(required(W / "plans" / f"{ds}.json").read_text())
    C = CELLS[f"wb_tabsyn_{ds}"]
    p = np.random.default_rng(C["split"]).permutation(15) + 1
    if plan["targets"] != sorted(p[:5]) or plan["shadows"] != sorted(p[5:]):
        raise ValueError(f"TabSyn {ds}: need the original split-{C['split']} plan (see README.md)")
    lab = lambda k: np.array([e["label"] for e in plan["models"][str(k)]])
    f = lambda st, k: torch.as_tensor(np.load(required(W / "features" / ds / f"folder_{k:02d}" / f"{st}.npy")), device=dev)
    st = C["streams"]
    tr = {s_: torch.cat([f(s_, k) for k in plan["shadows"]]) for s_ in st}
    ev = {s_: [f(s_, k) for k in plan["targets"]] for s_ in st}
    y = torch.as_tensor(np.concatenate([lab(k) for k in plan["shadows"]]), dtype=torch.float32, device=dev)
    return tr, y, ev, [lab(k) for k in plan["targets"]]

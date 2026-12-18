"""Train fresh TabSyn VAE + latent EDM with upstream network definitions.

Preprocessors are fitted on generator TRAIN rows only, saved and reused at probe
time. Never re-fit them on challenge records. No attack metric selects weights.
"""
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import OrdinalEncoder, QuantileTransformer

from common import environment, load, modeldir, save, seed_all, sha
from data import keys, table
from tabsyn.model import MLPDiffusion, Model
from tabsyn.vae.model import Encoder_model, Model_VAE


class Preprocessor:
    def __init__(self, schema, seed):
        self.schema = schema
        self.seed = seed

    def raw(self, df):
        s = self.schema
        # Upstream TabSyn concatenates the regression target FIRST.
        num = df[s["target"] + s["numeric"]].to_numpy(dtype=np.float64)
        cat = df[s["categorical"]].to_numpy(dtype=np.float64).astype(str)
        if not np.isfinite(num).all():
            raise ValueError("Non-finite numeric value")
        return num, cat

    def fit(self, df):
        num, cat = self.raw(df)
        self.num = QuantileTransformer(output_distribution="normal",
                                       n_quantiles=min(len(df), max(min(len(df) // 30, 1000), 10)),
                                       subsample=int(1e9), random_state=self.seed).fit(num)
        self.cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                  dtype=np.int64).fit(cat)
        encoded = self.cat.transform(cat)
        self.categories = [len(c) for c in self.cat.categories_]
        self.modes = [int(np.bincount(encoded[:, j]).argmax()) for j in range(encoded.shape[1])]
        self.d_numerical = num.shape[1]
        return self

    def transform(self, df):
        num, cat = self.raw(df)
        encoded = self.cat.transform(cat)
        rates = (encoded == -1).mean(axis=0)
        # Fixed TRAIN-only modal fallback. Do not extend vocabularies using
        # target records or pass out-of-range indices to the VAE embeddings.
        for j, mode in enumerate(self.modes):
            encoded[encoded[:, j] == -1, j] = mode
        return (self.num.transform(num).astype(np.float32),
                encoded.astype(np.int64), rates.tolist())


def vae_loss(xn, xc, output):
    rn, rc, mu, lv = output
    mse = (xn - rn).square().mean()
    ce = sum(F.cross_entropy(v, xc[:, j]) for j, v in enumerate(rc)) / len(rc)
    kl = -0.5 * (1 + lv - mu.square() - lv.exp()).mean()
    return mse, ce, kl


def check_finite(loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss: stop and report; do not replace scores")


def batches(n, size, device, shuffle=True):
    perm = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    return perm.split(size)


def load_state(path, device):
    # Only load trusted locally produced checkpoints, never untrusted .pt files.
    return torch.load(path, map_location=device, weights_only=False)


def checkpoint(path, state):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def restore_resume(path, model, opt, sched):
    if not path.exists():
        return None
    state = load_state(path, "cpu")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    torch.set_rng_state(state["torch_rng"])
    if torch.cuda.is_available() and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state


def resume_state(model, opt, sched, epoch, best, patience, **extra):
    return dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                epoch=epoch, best=best, patience=patience, torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, **extra)


def train(data, work, ds, st, k, cfg, run_id, device):
    out = modeldir(work, ds, st, k)
    done = out / "done.json"
    if done.exists():
        d = load(done)
        assert d["run_id"] == run_id
        for name, value in d["hashes"].items():
            assert sha(out / name) == value
        print("already complete", ds, st, k, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    seed_all(cfg["training_seed"])
    g = cfg["generator"]
    spec = load(Path(data) / "manifest.json")["datasets"][ds]["schemas"][st]
    tab, meta = table(data, ds, st, k), keys(data, ds, k)
    tr = tab[meta.is_train.to_numpy() == 1]
    va = tab[meta.is_train.to_numpy() == 0]
    if (out / "preprocessor.joblib").exists():
        prep = joblib.load(out / "preprocessor.joblib")
    else:
        prep = Preprocessor(spec, cfg["training_seed"]).fit(tr)
        joblib.dump(prep, out / "preprocessor.joblib")
    tn, tc, _ = prep.transform(tr)
    vn, vc, unknown = prep.transform(va)
    xn, xc, valn, valc = [torch.as_tensor(x, device=device) for x in (tn, tc, vn, vc)]
    model = Model_VAE(g["layers"], prep.d_numerical, prep.categories, g["token_dim"],
                      n_head=g["heads"], factor=g["factor"], bias=True).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=g["lr"], weight_decay=0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.95, patience=10)
    state = restore_resume(out / "vae_resume.pt", model, opt, sched)
    start, best, patience, beta = (0, float("inf"), 0, g["max_beta"]) if state is None else (
        state["epoch"] + 1, state["best"], state["patience"], state["beta"])
    t0 = time.time()
    for epoch in range(start, g["vae_epochs"]):
        model.train()
        total = 0.0
        for idx in batches(len(xn), g["batch_size"], device):
            opt.zero_grad()
            mse, ce, kl = vae_loss(xn[idx], xc[idx], model(xn[idx], xc[idx]))
            loss = mse + ce + beta * kl
            check_finite(loss)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            # The upstream schedule and selection use validation categorical CE.
            # These are generator-internal validation rows, NOT attack challenges.
            ce_sum = 0.0
            for idx in batches(len(valn), g["batch_size"], device, False):
                _, ce, _ = vae_loss(valn[idx], valc[idx], model(valn[idx], valc[idx]))
                check_finite(ce)
                ce_sum += float(ce) * len(idx)
            val = ce_sum / len(valn)
        sched.step(val)
        if val < best:
            best, patience = val, 0
            checkpoint(out / "vae_best.pt", model.state_dict())
        else:
            patience += 1
            if patience == 10:
                beta = max(g["min_beta"], beta * g["beta_decay"])
        if epoch % 50 == 0 or epoch + 1 == g["vae_epochs"]:
            print(ds, st, k, "vae", epoch + 1, "train", total / len(xn), "val_ce", val, "beta", beta, flush=True)
            checkpoint(out / "vae_resume.pt", resume_state(model, opt, sched, epoch, best, patience, beta=beta))
    # Keep the VAE/encoder/latents consistent: use the selected VAE, NOT the last
    # epoch when it differs from the selected checkpoint (an upstream mismatch).
    model.load_state_dict(load_state(out / "vae_best.pt", device))
    model.eval()
    encoder = Encoder_model(g["layers"], prep.d_numerical, prep.categories, g["token_dim"],
                            n_head=g["heads"], factor=g["factor"]).to(device)
    encoder.load_weights(model)
    encoder.eval()
    checkpoint(out / "encoder.pt", encoder.state_dict())
    with torch.no_grad():
        z = torch.cat([encoder(xn[idx], xc[idx])[:, 1:, :].flatten(1)
                       for idx in batches(len(xn), g["batch_size"], device, False)])
    mean = z.mean(0)
    np.save(out / "latent_mean.npy", mean.cpu().numpy())
    latent = (z - mean) / 2.0  # Exactly the TabSyn diffusion scaling, NOT std-normalisation.
    dim = latent.shape[1]
    del model, encoder, opt, sched
    seed_all(cfg["training_seed"])
    diff = Model(MLPDiffusion(dim, g["diffusion_width"]), hid_dim=dim).to(device)
    opt = torch.optim.Adam(diff.parameters(), lr=g["lr"], weight_decay=0)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.9, patience=20)
    state = restore_resume(out / "diffusion_resume.pt", diff, opt, sched)
    start, best, patience = (0, float("inf"), 0) if state is None else (state["epoch"] + 1, state["best"], state["patience"])
    stopped = start
    for epoch in range(start, g["diffusion_epochs"]):
        if patience >= g["diffusion_patience"]:
            break
        diff.train()
        total = 0.0
        for idx in batches(len(latent), g["batch_size"], device):
            opt.zero_grad()
            loss = diff(latent[idx])
            check_finite(loss)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        val = total / len(latent)
        sched.step(val)
        if val < best:
            best, patience = val, 0
            checkpoint(out / "diffusion.pt", diff.state_dict())
        else:
            patience += 1
        stopped = epoch + 1
        if epoch % 50 == 0 or stopped == g["diffusion_epochs"] or patience >= g["diffusion_patience"]:
            print(ds, st, k, "diffusion", stopped, "train_edm", val, "patience", patience, flush=True)
            checkpoint(out / "diffusion_resume.pt", resume_state(diff, opt, sched, epoch, best, patience))
    info = {"run_id": run_id, "dataset": ds, "stream": st, "fold": k,
            "generator_config": g, "training_seed": cfg["training_seed"], "train_rows": len(tr),
            "validation_rows": len(va), "vae_epochs": g["vae_epochs"], "diffusion_epochs_run": stopped,
            "latent_dim": int(dim), "d_numerical": prep.d_numerical, "categories": prep.categories,
            "validation_unknown_category_rates": dict(zip(spec["categorical"], unknown)),
            "vae_selection": "minimum generator-internal validation categorical CE",
            "diffusion_selection": "minimum training EDM loss; patience=500 unless smoke",
            "elapsed_seconds_this_invocation": time.time() - t0, "environment": environment()}
    info["hashes"] = {n: sha(out / n) for n in ["preprocessor.joblib", "encoder.pt", "latent_mean.npy", "diffusion.pt", "vae_best.pt"]}
    save(done, info)
    print("COMPLETE", ds, st, k, flush=True)


def get_model(work, ds, st, k, cfg, run_id, device):
    d = modeldir(work, ds, st, k)
    meta = load(d / "done.json")
    assert meta["run_id"] == run_id
    for name, value in meta["hashes"].items():
        assert sha(d / name) == value
    prep = joblib.load(d / "preprocessor.joblib")
    g = cfg["generator"]
    encoder = Encoder_model(g["layers"], prep.d_numerical, prep.categories, g["token_dim"],
                            n_head=g["heads"], factor=g["factor"]).to(device)
    encoder.load_state_dict(load_state(d / "encoder.pt", device))
    diff = Model(MLPDiffusion(meta["latent_dim"], g["diffusion_width"]), hid_dim=meta["latent_dim"]).to(device)
    diff.load_state_dict(load_state(d / "diffusion.pt", device))
    return prep, encoder.eval(), diff.eval(), torch.as_tensor(np.load(d / "latent_mean.npy"), device=device)

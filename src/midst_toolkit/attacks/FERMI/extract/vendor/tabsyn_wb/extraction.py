"""Chunked TabSyn latent-EDM features and label-preserving wrong-parent controls."""
import json
from pathlib import Path

import numpy as np
import torch

from common import featdir, load, save, sha
from data import frame, keys, make_plan
from generator import get_model


def derange_parents(parents, rng):
    """Preserve parent multiplicity, with zero original-parent matches.

    Each parent's indices form one contiguous block in a random block order.
    Rotating by the largest block size deranges parent identities whenever
    max_multiplicity <= n/2. If impossible, fail rather than quietly weaken it.
    """
    parents = np.asarray(parents)
    groups = [rng.permutation(np.flatnonzero(parents == p)) for p in np.unique(parents)]
    largest = max(map(len, groups))
    if 2 * largest > len(parents):
        raise ValueError("Cannot derange parents in this source/class group; report this, do not drop records or tune seeds")
    order = np.concatenate([groups[j] for j in rng.permutation(len(groups))])
    idx = np.empty(len(parents), dtype=int)
    idx[order] = np.roll(order, largest)
    assert (parents[idx] != parents).all()
    assert sorted(parents[idx].tolist()) == sorted(parents.tolist())
    return idx


def scramble(df, single, entries, metadata, rng):
    """Change ONLY complete extra relational blocks, within source folder/class."""
    extras = [c for c in df if c not in single.columns]
    if not extras:
        raise ValueError("No relational attribute block to scramble")
    out = df.copy()
    strata = sorted({(e["folder"], e["label"]) for e in entries})
    changes = 0
    for source, label in strata:
        rows = np.array([j for j, e in enumerate(entries) if (e["folder"], e["label"]) == (source, label)])
        parents = np.array([metadata[source].iloc[entries[j]["row"]].parent_id for j in rows])
        perm = derange_parents(parents, rng)
        out.loc[rows, extras] = df.iloc[rows[perm]][extras].to_numpy()
        changes += int((out.loc[rows, extras].to_numpy() != df.loc[rows, extras].to_numpy()).any(axis=1).sum())
    assert out[[c for c in out if c not in extras]].equals(df[[c for c in df if c not in extras]])
    return out, {"rows": len(df), "parent_change_rate": 1.0,
                 "effective_attribute_change_rate": changes / len(df),
                 "strata": "source folder and membership class", "extra_columns": extras}


@torch.no_grad()
def probe(df, model, cfg, device, record_batch=32, noise_batch=100):
    """Exact feature values independent of record/noise batching, to rounding."""
    prep, enc, diff, mean = model
    xn, xc, unknown = prep.transform(df)
    xn, xc = torch.as_tensor(xn, device=device), torch.as_tensor(xc, device=device)
    # Common, deterministic noise draws for every record, as in the old extractor.
    noise = np.random.RandomState(cfg["noise_seed"]).normal(size=(cfg["noise_draws"], mean.numel())).astype(np.float32)
    noise = torch.as_tensor(noise, device=device)
    result = np.empty((len(df), len(cfg["sigmas"]) * cfg["noise_draws"]), dtype=np.float32)
    for start in range(0, len(df), record_batch):
        stop = min(start + record_batch, len(df))
        z = (enc(xn[start:stop], xc[start:stop])[:, 1:, :].flatten(1) - mean) / 2.0
        for ti, sig in enumerate(cfg["sigmas"]):
            for j in range(0, len(noise), noise_batch):
                eps = noise[j:j + noise_batch]
                zr = z[:, None, :].expand(-1, len(eps), -1).reshape(-1, z.shape[1])
                noisy = zr + eps.repeat(len(z), 1) * sig
                pred = diff.denoise_fn_D(noisy, torch.full((len(noisy),), sig, device=device))
                sd = diff.denoise_fn_D.sigma_data
                loss = (sig**2 + sd**2) / (sig * sd)**2 * (pred - zr).square().mean(1)
                col = ti * cfg["noise_draws"] + j
                result[start:stop, col:col + len(eps)] = loss.reshape(len(z), len(eps)).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite extracted features")
    return result, dict(zip(prep.schema["categorical"], unknown))


def extract(data, work, ds, k, cfg, run_id, device, record_batch=32, noise_batch=100):
    plan = make_plan(data, ds, work, cfg)
    plan_sha = sha(Path(work) / "plans" / f"{ds}.json")
    entries = plan["models"][str(k)]
    out = featdir(work, ds, k)
    done = out / "done.json"
    if done.exists():
        meta = load(done)
        assert meta["run_id"] == run_id
        assert meta["plan_sha256"] == plan_sha
        for name, h in meta["hashes"].items():
            assert sha(out / name) == h
        print("features already complete", ds, k, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    schemas = load(Path(data) / "manifest.json")["datasets"][ds]["schemas"]
    single = frame(data, ds, "single", entries)
    metadata = {f: keys(data, ds, f) for f in sorted({e["folder"] for e in entries})}
    stats = {"run_id": run_id, "plan_sha256": plan_sha, "dataset": ds, "fold": k, "streams": {}, "hashes": {}}
    labs = np.array([e["label"] for e in entries])
    for st in schemas:
        df = single if st == "single" else frame(data, ds, st, entries)
        model = get_model(work, ds, st, k, cfg, run_id, device)
        f, unknown = probe(df, model, cfg, device, record_batch, noise_batch)
        name = st + ".npy"
        np.save(out / name, f)
        stats["hashes"][name] = sha(out / name)
        stats["streams"][st] = {"shape": list(f.shape), "unknown_category_rates": unknown,
                                  "mean_member_loss": float(f[labs == 1].mean()),
                                  "mean_nonmember_loss": float(f[labs == 0].mean()),
                                  "zero_variance_columns": int((f.std(0) == 0).sum())}
        if st != "single" and k in plan["shadows"]:
            # Identity sanity check before any wrong-parent feature extraction.
            identity, _ = probe(df.iloc[:min(5, len(df))], model, cfg, device, record_batch, noise_batch)
            check = float(np.max(np.abs(identity - f[:len(identity)])))
            assert np.allclose(identity, f[:len(identity)], atol=1e-4, rtol=1e-5), check
            stats["streams"][st]["identity_reextract_max_difference"] = check
            for ps in cfg["permutation_seeds"]:
                wrong, permstats = scramble(df, single, entries, metadata, np.random.default_rng(10000 * ps + k))
                fs, unknown_s = probe(wrong, model, cfg, device, record_batch, noise_batch)
                name = f"{st}_scr{ps}.npy"
                np.save(out / name, fs)
                stats["hashes"][name] = sha(out / name)
                stats["streams"][name] = {**permstats, "unknown_category_rates": unknown_s,
                                            "feature_change_rate": float((fs != f).any(axis=1).mean())}
        print("FEATURES", ds, k, st, stats["streams"][st], flush=True)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    save(done, stats)

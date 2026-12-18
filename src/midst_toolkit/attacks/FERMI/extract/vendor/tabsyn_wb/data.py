"""Audit identifiers, data schemas, whole-folder entity disjointness and paired rows."""
from pathlib import Path

import numpy as np
import pandas as pd

from common import folder, load, save, sha, split


def verify_file(data, path):
    manifest = load(Path(data) / "manifest.json")
    name = str(Path(path).relative_to(data))
    assert sha(path) == manifest["files"][name]["sha256"], f"Input changed: {name}"


def keys(data, ds, k):
    path = folder(data, ds, k) / "keys.csv"
    verify_file(data, path)
    return pd.read_csv(path, dtype={"record_id": str, "parent_id": str})


def table(data, ds, st, k):
    path = folder(data, ds, k) / f"{st}.csv"
    verify_file(data, path)
    return pd.read_csv(path)


def audit(data, work, cfg):
    m = load(Path(data) / "manifest.json")
    assert m["n_folders"] == cfg["n_folders"]
    for name, info in m["files"].items():
        assert sha(Path(data) / name) == info["sha256"], f"Hash mismatch: {name}"
    report = {"passed": False, "manifest_sha256": sha(Path(data) / "manifest.json"),
              "targets": split(cfg)[1], "datasets": {}}
    for ds, spec in m["datasets"].items():
        seen_record, seen_parent, seen_order = set(), set(), set()
        rows = []
        schemas = spec["schemas"]
        for k in range(1, cfg["n_folders"] + 1):
            meta = keys(data, ds, k)
            assert len(meta) == cfg["train_rows"] + cfg["test_rows"], (ds, k, "row count")
            assert meta.record_id.is_unique and not meta.isna().any().any(), (ds, k, "keys")
            assert set(meta.is_train) == {0, 1}
            assert int(meta.is_train.sum()) == cfg["train_rows"]
            ids, parents = set(meta.record_id), set(meta.parent_id)
            assert not ids & seen_record, (ds, k, "record leakage")
            assert not parents & seen_parent, (ds, k, "parent leakage")
            seen_record |= ids
            seen_parent |= parents
            if "order_id" in meta:
                orders = set(meta.order_id)
                assert not orders & seen_order, (ds, k, "order leakage")
                seen_order |= orders
            frames = {st: table(data, ds, st, k) for st in schemas}
            for st, t in frames.items():
                schema = schemas[st]
                assert list(t.columns) == schema["columns"] and len(t) == len(meta)
                assert schema["task_type"] == "regression" and len(schema["target"]) == 1
                assigned = schema["numeric"] + schema["categorical"] + schema["target"]
                assert len(assigned) == len(set(assigned)) == len(t.columns) and set(assigned) == set(t.columns)
                assert not t.isna().any().any() and np.isfinite(t.to_numpy(dtype=float)).all(), (ds, st, k)
                if set(spec["record_key"]) <= set(t.columns):
                    assert list(t[spec["record_key"]].astype(str).agg(":".join, axis=1)) == list(meta.record_id)
                for st2, t2 in frames.items():
                    shared = sorted(set(t.columns) & set(t2.columns))
                    assert np.allclose(t[shared].to_numpy(dtype=float), t2[shared].to_numpy(dtype=float), atol=0, rtol=0), (ds, st, st2, k, "alignment")
            single = frames["single"]
            if spec["parent_source_column"] in single:
                assert list(single[spec["parent_source_column"]].astype(str)) == list(meta.parent_id)
            # Metadata parent/record identifiers must be copied with the manifest;
            # in Berka the real account_id is deliberately absent from model inputs.
            rows.append({"fold": k, "train": int(meta.is_train.sum()),
                         "test": int((1 - meta.is_train).sum()), "parents": len(parents)})
        report["datasets"][ds] = {"folds": rows, "parents": len(seen_parent), "records": len(seen_record),
                                  "cross_folder_parent_overlap": 0, "cross_folder_record_overlap": 0,
                                  "cross_folder_order_overlap": 0 if ds == "instacart" else None}
    report["passed"] = True
    save(Path(work) / "audit.json", report)
    print("AUDIT PASSED: data hashes, row alignment, counts, parent/record/order disjointness", flush=True)
    return report


def make_plan(data, ds, work, cfg):
    """Store the SAME rows for every mode; challenge and training populations never mix."""
    path = Path(work) / "plans" / f"{ds}.json"
    shadows, targets = split(cfg)
    if path.exists():
        return load(path)
    plan = {"shadows": shadows, "targets": targets, "models": {}}
    for k in shadows + targets:
        population = shadows if k in shadows else targets
        n = cfg["n_per_class_shadow"] if k in shadows else cfg["n_per_class_target"]
        own = np.flatnonzero(keys(data, ds, k).is_train.to_numpy() == 1)
        rng = np.random.default_rng(1000 + k)
        mem = rng.choice(own, n, replace=False)
        pool = [(f, int(r)) for f in population if f != k for r in np.flatnonzero(keys(data, ds, f).is_train.to_numpy() == 1)]
        picked = rng.choice(len(pool), n, replace=False)
        entries = [{"folder": pool[j][0], "row": pool[j][1], "label": 0} for j in picked]
        entries += [{"folder": k, "row": int(r), "label": 1} for r in mem]
        # No positional label structure during extraction or classification.
        entries = [entries[j] for j in rng.permutation(len(entries))]
        assert all(e["folder"] in population for e in entries)
        plan["models"][str(k)] = entries
    save(path, plan)
    return plan


def frame(data, ds, st, entries):
    tabs = {f: table(data, ds, st, f) for f in sorted({e["folder"] for e in entries})}
    return pd.concat([tabs[e["folder"]].iloc[[e["row"]]] for e in entries], ignore_index=True)

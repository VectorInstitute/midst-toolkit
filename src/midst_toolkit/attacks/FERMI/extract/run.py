import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import probe as P
from .layout import CLAVA, FOLDS, blackbox, frame, whitebox

HERE = Path(__file__).resolve().parents[1]
CELLS = P.read(HERE/'configs.json')
EXTRA = ('shift_p1', 'shift_p2', 'wrong_parent')


def extract(c, raw, out, tmp, device, plan_only, variant, base, perm_seed):
    model, ds, kind, streams = (c[x] for x in ('model','dataset','kind','streams'))
    if kind == 'ts':
        return P.tabsyn_wb(raw, ds, streams, out, device, plan_only)
    clava, bb = model == 'clavaddpm', kind == 'bb'
    shift = variant[-2:] if variant.startswith('shift_') else None
    if bb:
        tables_root = raw('bb_tables')
        root = tables_root/model/ds
        audit = P.read(tables_root/'audit.json')
        if not audit['passed']:
            raise ValueError(f'Black-box data audit did not pass: {tables_root}')
        hashes = {'/'.join(p.split('/')[-4:]): h for p,h in audit['prepared_data_hashes'].items()}
        def csv_path(k, name):
            path = root/f'folder_{k:02d}'/f'{name}.csv'
            if P.sha(path) != hashes[path.relative_to(tables_root).as_posix()]:
                raise ValueError(f'Black-box input hash mismatch: {path}')
            return path
        for k in FOLDS:
            csv_path(k, 'keys')
        meta = blackbox(root)
    else:
        meta, folder, tables, keyed = whitebox(raw, model, ds, streams, shift)
    np.savez(out/'meta.npz', **meta)
    if plan_only:
        return
    P.init('clava' if clava else model)
    targets = np.sort(np.random.default_rng(c['split']).permutation(15)[:5] + 1)
    shadows = np.setdiff1d(list(FOLDS), targets)
    n = meta['src'].shape[1]
    dim = 7000 if model == 'tabdiff' else 3500
    all_rows = np.arange(n)
    def array(path, shape):
        return np.lib.format.open_memmap(path, 'w+', dtype=np.float32, shape=shape)

    def checked(probe, df):
        f = probe(df)
        if f.shape != (len(df), dim) or not np.isfinite(f).all():
            raise ValueError(f'Invalid features: {model}/{ds}, shape {f.shape}')
        return f

    if variant == 'wrong_parent':
        from permute_parent_link import permute
        with np.load(base/'meta.npz') as original:
            for key in ('ids', 'src'):
                np.testing.assert_array_equal(original[key], meta[key])
        true = np.load(base/'pcsi.npy', mmap_mode='r')
        dest = array(out/f'pcsi_scr{perm_seed}.npy', true.shape)
        dest[:] = true
        for k in shadows:
            src = meta['src'][k-1]
            mem = np.flatnonzero(src < 0)
            sel = np.r_[mem, np.flatnonzero(np.isin(src, shadows))]
            dsingle, dmerged = (frame(tables[st], meta, k, sel, keyed) for st in streams)
            wrong, _ = permute(dsingle, dmerged, [('members',0,len(mem)), ('non-members',len(mem),len(sel))],
                               'household_id', seed=1000*perm_seed+k, model_num=k)
            dest[k-1,sel] = checked(P.tabdiff_wb(raw, ds, 1, k, device), wrong)
        dest.flush()
        return

    for j, st in enumerate(streams):
        if bb:
            tabs = {k: pd.read_csv(csv_path(k, st)) for k in FOLDS}
        else:
            dest = array(out/f'{st}.npy', (15,n,dim))
            tabs = tables[st]
        for k in FOLDS:
            selected, src = all_rows, meta['src'][k-1]
            if bb:
                pop = 'train' if k in shadows else 'surrogate'
                population = shadows if pop == 'train' else targets
                selected = np.flatnonzero((src == (-1 if pop == 'train' else -2)) | np.isin(src, population))
                dr = out/pop/f'folder_{k:02d}'
                dr.mkdir(parents=True, exist_ok=True)
                dest = array(dr/f'{st}.npy', (n,dim))
                dest[:] = np.nan
                fn = (P.clava_bb(raw, ds, st, j, k, pop, tmp, device) if clava
                      else P.native_bb(raw, model, ds, st, j, k, pop, device))
            elif clava:
                _, _, parent, child = CLAVA[ds]
                fn = P.clava(folder(st,k), parent if j == 0 else 'None', child, tmp, device)
            else:
                fn = P.tabdiff_wb(raw, ds, j, k, device)
            df = frame(tabs, meta, k, selected, not bb and keyed)
            perm = np.random.default_rng(777+k).permutation(len(selected)) if (bb or clava) else all_rows
            chunk = 2000 if clava else 50 if bb else n
            dest_k = dest if bb else dest[k-1]
            for i in range(0,len(perm),chunk):
                sel = perm[i:i+chunk]
                dest_k[selected[sel]] = checked(fn, df.iloc[sel])
            dest.flush()
            print(st, k, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True, choices=[*CELLS, *EXTRA])
    ap.add_argument('--out', required=True, type=Path, help='New output directory')
    ap.add_argument('--base', type=Path, help='Unpermuted TabDiff California cache for wrong_parent')
    ap.add_argument('--perm-seed', type=int, choices=[0,1,2], default=2)
    ap.add_argument('--plan-only', action='store_true')
    ap.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    a = ap.parse_args()
    path_file = Path(os.environ.get('FERMI_PATHS', HERE/'paths.json')).expanduser().resolve()
    paths = P.read(path_file)
    def raw(name):
        return (path_file.parent/Path(paths['raw'][name]).expanduser()).resolve()
    if a.cell.startswith('shift_'):
        c = dict(CELLS['wb_clavaddpm_berka'], streams=['single','pcsi'])
    else:
        c = CELLS['wb_tabdiff_california' if a.cell == 'wrong_parent' else a.cell]
    out = a.out.resolve()
    if out.exists():
        ap.error(f'Output already exists: {out}')
    if not a.plan_only and a.device == 'cuda':
        import torch
        if not torch.cuda.is_available():
            ap.error('CUDA is unavailable. Run on the remote GPU, or use --plan-only.')
    base = (a.base or path_file.parent/paths['wb']['feats_tabdiff_cal']).resolve() if a.cell == 'wrong_parent' and not a.plan_only else None
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.extract-', dir=out.parent) as staging, TemporaryDirectory(prefix='fermi_probe_') as tmp:
        result = Path(staging)/'result'
        result.mkdir()
        extract(c, raw, result, Path(tmp)/'probe.csv', a.device, a.plan_only, a.cell, base, a.perm_seed)
        result.rename(out)


if __name__ == '__main__':
    main()

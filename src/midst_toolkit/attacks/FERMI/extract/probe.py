import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from .layout import CLAVA, NATIVE

VENDOR = Path(__file__).resolve().parent / 'vendor'


def sha(p):
    with p.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
        return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def init(family):
    root = VENDOR / family
    sys.path.insert(0, str(root))
    return root


def clava(data, parent, child, tmp, device):
    import clava_fe as ex
    ex.DEVICE = device

    def run(df):
        df.to_csv(tmp, index=False)
        ex.reset_cluster_cache()
        return ex.get_loss_features(str(data), str(tmp), str(data/'dataset_meta.json'), parent, child,
                                    child+'_id', 'src_train', len(df), [5,10,20,30,40,50,100], [0], 500, 0)
    return run


def clava_bb(raw, ds, st, j, k, pop, tmp, device):
    dirs, prefix, parent, child = CLAVA[ds]
    parent = parent if st == 'single' else 'None'
    base = raw('bb_units') / 'clavaddpm' / ds / st / f'folder_{k:02d}'
    if pop == 'surrogate':
        data = base / 'surrogate/data'
        ready = read(base/'surrogate_ready.json')
        assert ready['no_private_weights_or_transformers_copied'] is True, base
        assert (base/'done.json').is_file(), base
        for name, checksum in ready['hashes'].items():
            assert sha(data/'workspace/train_1/models'/name) == checksum, (base, name)
    else:
        dr = 'berka_full_b' if ds == 'berka' and st == 'frsi' else dirs[j]
        source = raw('mia') / dr / 'train' / f'{prefix}{k}'
        data = source
        if ds == 'instacart':
            name = f"{('ip_', 'ipm_', 'ipf_')[j]}{k}"
            ck = raw('clava_ws') / name / name
            data = tmp.parent / f'{name}_train'
            workspace = data/'workspace/train_1'
            workspace.mkdir(parents=True)
            (workspace/'models').symlink_to(ck/'models', target_is_directory=True)
            (data/'cluster_ckpt.pkl').symlink_to(ck/'cluster_ckpt.pkl')
            for p in source.iterdir():
                if p.suffix in ('.csv', '.json') and 'challenge' not in p.name:
                    (data/p.name).symlink_to(p)
    return clava(data, parent, child, tmp, device)


class SafeCategorical:
    def __init__(self, transform, train, categories):
        self.original, self.categories = transform, categories
        self.modes = [np.bincount(train[:, j]).argmax() for j in range(len(categories))]

    def transform(self, x):
        y = self.original.transform(x).astype(np.int64)
        for j, n in enumerate(self.categories):
            y[(y[:, j] < 0) | (y[:, j] >= n), j] = self.modes[j]
        return y


def tabdiff_wb(raw, ds, j, k, device):
    import whitebox_fe as ex
    ex.config.DATA_DIR, ex.config.CKPT_DIR = map(str, (raw('tabdiff_data'), raw('tabdiff_ckpt')))
    ex.reset_caches()
    return lambda df: ex.get_loss_features(NATIVE[ds][j], k, df, device=device)


def native_bb(raw, model, ds, st, j, k, pop, device):
    root = VENDOR / model
    prefix = NATIVE[ds][j]
    if pop == 'surrogate':
        prefix = f'bb26s_{model}_{ds}_{st}_'
    elif model == 'tabsyn' and (ds == 'instacart' or st == 'frsi'):
        prefix = 'bb26r_' + prefix
    repo = raw(f'bb_{model}')
    data = repo/'data'
    if model == 'tabdiff':
        import extractor_tabdiff as ex
        ex.configure(str(root), str(data), str(repo/'tabdiff/ckpt'), batch_size=50)
        ex.reset_caches()
        if not hasattr(ex, '_original_make_dataset'):
            ex._original_make_dataset = ex.make_dataset
        ex.make_dataset = ex._original_make_dataset
        m = ex.load_tabdiff_model(prefix, k, device)
        reference = []

        def training_reference(*args, **kwargs):
            if not reference:
                ref = ex._original_make_dataset(*args, **kwargs)
                if ref.cat_transform is not None:
                    ref.cat_transform = SafeCategorical(ref.cat_transform, ref.X_cat['train'], m['categories'])
                reference.append(ref)
            return reference[0]
        ex.make_dataset = training_reference
    else:
        import extractor_tabsyn as ex
        ex.configure(str(root), str(data), str(repo/'tabsyn/ckpt'), str(repo/'tabsyn/vae/ckpt'))
        ex.reset_caches()
        m = ex.load_tabsyn_model(prefix, k, device)
        xc = ex.preprocess(str(data/f'{prefix}{k}'), task_type=m['info']['task_type'])[1][0]
        m['dataset'].cat_transform = SafeCategorical(m['dataset'].cat_transform, xc, m['categories'])
    return lambda df: ex.get_loss_features(prefix, k, df, device=device, noise_seed=0)


def tabsyn_wb(raw, ds, streams, out, device, plan_only):
    root = init('tabsyn_wb')
    from data import frame, make_plan
    data, work = raw('tabsyn_wb_data'), raw('tabsyn_wb_work')
    cfg = read(root/'config.json')
    plan = make_plan(data, ds, out, cfg)
    if plan_only:
        return
    from extraction import probe
    from generator import get_model
    protocol = read(work/'protocol.json') if (work/'protocol.json').is_file() else read(root/'reference_protocol.json')
    assert protocol['config'] == cfg and protocol['manifest_sha256'] == sha(data/'manifest.json'), work
    for k, entries in plan['models'].items():
        out_dir = out/'features'/ds/f'folder_{int(k):02d}'
        out_dir.mkdir(parents=True)
        for st in streams:
            model = get_model(work, ds, st, int(k), cfg, protocol['run_id'], device)
            values, _ = probe(frame(data, ds, st, entries), model, cfg, device, 32, 100)
            np.save(out_dir/f'{st}.npy', values)
            del model

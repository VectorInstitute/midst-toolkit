from collections import defaultdict

import numpy as np
import pandas as pd

FOLDS = range(1, 16)
CLAVA = {
    'berka': (('berka', 'berka_merged', 'berka_full_a'), 'clavaddpm_', 'account', 'trans'),
    'california': (('cal', 'cal_merged'), 'california_', 'household', 'individual'),
    'instacart': (('insta_p', 'insta_p_merged', 'insta_p_full'), 'insta_', 'product', 'order'),
}
NATIVE = {'berka': ('b_', 'b_m_', 'bf_'), 'california': ('california_', 'california_merged_'),
          'instacart': ('ip_', 'ip_m_', 'ip_f_')}
CART = ['order_id', 'add_to_cart_order']


def layout(pool, challenge, own=None, shift=False):
    ids, src, fold = [], [], []
    for k in FOLDS:
        group = (range(1, 11) if k <= 10 else range(11, 16)) if shift else FOLDS
        n = 2700 // (len(group) - 1) if shift else 300
        members = np.random.default_rng(k).choice(pool[k], 1000, replace=False) if own is None else own[k]
        rows, sources, folders = [members, challenge[k]], [[-1]*1000, [-2]*100], [[k]*1100]
        for f in group:
            if f != k:
                rows.append(np.random.default_rng(1000*k+f).choice(pool[f], n, replace=False))
                sources.append([f]*n)
                folders.append([f]*n)
        ids.append(np.concatenate(rows))
        src.append(np.concatenate(sources))
        fold.append(np.concatenate(folders))
    meta = dict(ids=np.asarray(ids, dtype=np.int32 if own is not None else np.int64),
                src=np.asarray(src, dtype=np.int16), fold=np.asarray(fold, dtype=np.int16), n_mem=1000, n_chal=100)
    if not shift:
        meta['n_pool'] = 300
    return meta


def blackbox(root):
    sizes = {k: len(pd.read_csv(root / f'folder_{k:02d}/keys.csv')) for k in FOLDS}
    draw = {k: np.random.default_rng(k).choice(sizes[k], 1100, replace=False) for k in FOLDS}
    return layout({k: np.setdiff1d(np.arange(sizes[k]), draw[k][1000:]) for k in FOLDS},
                  {k: draw[k][1000:] for k in FOLDS}, {k: draw[k][:1000] for k in FOLDS})


def whitebox(raw, model, ds, streams, shift=None):
    clava = model == 'clavaddpm'
    if clava:
        dirs, prefix, parent, child = CLAVA[ds]
        if shift:
            dirs = (f'berka_shift_{shift}', f'berka_shift_{shift}_merged')
        def folder(st, k):
            dr = dirs[streams.index(st)]
            if shift == 'p2' and k <= 10:
                dr = dr.replace('shift_p2', 'shift_p1')
            return raw('mia') / dr / 'train' / f'{prefix}{k}'
        name, chal = f'{child}.csv', 'challenge_with_id.csv'
        suffix = '.pre_phase_e' if ds == 'berka' and not shift else ''
    else:
        def folder(st, k):
            return raw('tabdiff_data') / f'{NATIVE[ds][streams.index(st)]}{k}'
        name, chal, suffix = 'train.csv', 'challenge.csv', ''
    tables = {st: {k: pd.read_csv(folder(st,k) / name) for k in FOLDS} for st in streams}
    idcol = ('trans_id' if ds == 'berka' else 'individual_id') if (ds == 'california' or (clava and ds == 'berka')) else None
    pools, challenges = {}, {}
    for k, single in tables['single'].items():
        d = folder('single', k)
        ch = pd.read_csv(d / (chal + suffix))
        labels = pd.read_csv(d / ('challenge_label.csv' + suffix)).iloc[:, 0].to_numpy()
        assert len(ch) == len(labels) and np.isin(labels, [0, 1]).all(), d
        if idcol:
            keys, challenge = single[idcol].to_numpy(), ch[idcol].to_numpy()
            pools[k], challenges[k] = keys[~np.isin(keys, challenge)], challenge[labels == 1][:100]
            assert np.isin(challenges[k], keys).all(), d
            for st in streams:
                tab = tables[st][k]
                if clava and st == 'frsi':
                    tab = tab.drop_duplicates(idcol)
                assert set(tab[idcol]) == set(keys) and tab[idcol].is_unique, (st, d)
                tables[st][k] = tab.set_index(idcol, drop=False)
        else:
            if ds == 'instacart':
                key = lambda tab: list(map(tuple, tab[CART].astype(int).to_numpy()))
                assert all(tables[st][k][CART].equals(single[CART]) for st in streams), d
            else:
                cols = list(single.columns)
                key = lambda tab: list(map(tuple, tab[cols].astype(float).round(4).to_numpy()))
                assert single.equals(tables['pcsi'][k][cols]), d
                fr = tables['frsi'][k]
                assert len(fr) == len(single), d
                for col in ['trans_date','trans_type','operation','k_symbol','bank','frequency','account_date']:
                    assert np.allclose(fr[col].astype(float), tables['pcsi'][k][col].astype(float), atol=1e-3), (d, col)
                assert np.allclose(fr[['amount','balance']], single[['amount','balance']], rtol=1e-4, atol=.06), d
            positions = defaultdict(list)
            for i, x in enumerate(key(single)):
                positions[x].append(i)
            hits = [positions[x] for x in key(ch)]
            assert all(len(hit) == label for hit, label in zip(hits, labels)), d
            challenges[k] = np.array([hit[0] for hit in hits if hit])
            pools[k] = np.setdiff1d(np.arange(len(single)), challenges[k])
        assert len(challenges[k]) == 100, d
    meta = layout(pools, challenges, shift=bool(shift))
    if shift:
        meta['models'] = np.arange(11 if shift == 'p2' else 1, 16)
    return meta, folder, tables, idcol


def frame(tables, meta, k, selection, keyed=False):
    ids, folds = (meta[name][k-1, selection] for name in ('ids','fold'))
    groups = [np.flatnonzero(folds == f) for f in np.unique(folds)]
    parts = [(tables[folds[p[0]]].loc if keyed else tables[folds[p[0]]].iloc)[ids[p]] for p in groups]
    return pd.concat(parts).iloc[np.argsort(np.concatenate(groups))].reset_index(drop=True)

# permute_parent_link.py
"""
Permutation control for the relational-supervision claim.

The objection
-------------
FERMI hands the adversary a rich auxiliary relational dataset, so the reported
gain might come from generic knowledge of attribute domains and cross-table
dependencies rather than from membership leakage tied to the specific record's
own relational context.

The control
-----------
Retrain the mapper against a permuted target Phi_multi(x~'), where x~' is each
child row joined to a DIFFERENT parent row.  If performance collapses to the
single-table baseline, the gain is record-specific relational structure; if it
survives, it is generic auxiliary knowledge.

Why permute the FK and not relabel parent primary keys
------------------------------------------------------
Permuting the child table's foreign-key column preserves the MULTISET of FK
values, so every parent row enters the join with exactly the same multiplicity
as before and the merged table's parent-side marginals are identical by
construction -- not merely similar.  Relabelling parent PKs instead reassigns
degree (a 5-child household could land on a 1-child block), which shifts those
marginals and confounds the result.

Equivalence used by the implementation
--------------------------------------
In these datasets the merged table is a pre-computed denormalisation whose
parent-attribute columns are a deterministic function of the FK (asserted at
run time).  Permuting the FK vector is therefore exactly equivalent to
permuting the intact parent-attribute BLOCK across rows, which is what happens
here.  Each parent row stays internally intact -- columns are never shuffled
independently of one another.

Three constraints on the permutation
------------------------------------
1. Within partition.  A merged shadow model theta_s only ever saw parents from
   partition s, so replacements are drawn only from within the same partition.
   The pairing is wrong; the parent must not be unseen.
2. Within membership class.  Under entity-level partitioning, members' parents
   are in the training partition and non-members' are not.  Members are permuted
   against members and non-members against non-members, preserving that
   seen/unseen structure.  THIS USES MEMBERSHIP LABELS, which is acceptable only
   because this is a diagnostic and not a deployable attack.
3. True derangement with respect to the parent, not the index.  A naive shuffle
   returns a child to its own parent with probability ~deg(p)/n; expected
   self-pairings are sum_p deg(p)^2 / n, which is non-trivial for high-degree
   parents.  The permutation is repaired until no row retains its original
   parent.

Since the rows handed to this module for one model come from a single partition
and are grouped by membership class, constraints 1 and 2 are both satisfied by
permuting strictly inside each class block.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

MAX_REPAIR_PASSES = 200


class PermutationError(RuntimeError):
    """Raised when the control cannot be constructed as specified."""


@dataclass
class PermutationStats:
    """What the permutation did, for the run log and the writeup.

    ``original_fk`` / ``permuted_fk`` are exposed so the invariants can be
    re-checked independently of this module.

    ``identical_parent_block`` counts rows that moved to a genuinely different
    parent whose attribute vector happens to be identical to the old one.  The
    parent block is a function of the foreign key but NOT an injection -- two
    distinct households can carry the same attributes -- so those rows satisfy
    the derangement yet leave the merged record unchanged and contribute
    nothing to the control.  It is the honest measure of how much of the
    permutation actually bites.
    """
    model_num: int
    n_rows: int
    classes: List[dict] = field(default_factory=list)
    parent_columns: List[str] = field(default_factory=list)
    original_fk: np.ndarray = field(default=None, repr=False)
    permuted_fk: np.ndarray = field(default=None, repr=False)

    @property
    def effective_change_rate(self) -> float:
        """Fraction of rows whose merged record actually changed."""
        n_same = sum(c["identical_parent_block"] for c in self.classes)
        return 1.0 - n_same / self.n_rows if self.n_rows else 0.0

    def summary(self) -> str:
        parts = [
            f"{c['name']}: n={c['n']} parents={c['n_parents']} "
            f"E[self-pairings]={c['expected_self_pairings']:.2f} "
            f"repairs={c['repairs']} "
            f"identical-block={c['identical_parent_block']}"
            for c in self.classes
        ]
        return (f"  model {self.model_num}: {self.n_rows} rows, "
                f"{len(self.parent_columns)} parent columns, "
                f"effective change {100 * self.effective_change_rate:.1f}% | "
                + " | ".join(parts))


def parent_columns(df_single: pd.DataFrame,
                   df_merged: pd.DataFrame,
                   fk_column: str) -> List[str]:
    """Merged-table columns contributed by the parent.

    Derived rather than hard-coded: the merged view is the child table with its
    foreign key replaced by the parent's attributes, so the parent block is
    exactly the columns the merged table has and the single table does not.
    """
    if fk_column not in df_single.columns:
        raise PermutationError(
            f"foreign key {fk_column!r} not in the single table "
            f"(columns: {list(df_single.columns)})"
        )
    if fk_column in df_merged.columns:
        raise PermutationError(
            f"foreign key {fk_column!r} is present in the merged table; the "
            "merged view is expected to carry parent attributes instead"
        )
    cols = [c for c in df_merged.columns if c not in set(df_single.columns)]
    if not cols:
        raise PermutationError(
            "merged table contributes no parent columns over the single table"
        )
    return cols


def _assert_parent_block_is_function_of_fk(fk: np.ndarray,
                                           block: np.ndarray,
                                           label: str) -> None:
    """Every row sharing an FK must carry an identical parent block.

    This is what makes "permute the FK" and "permute the parent block"
    the same operation.  If it fails, the merged view is not a clean join and
    the control would not be well defined.
    """
    order = np.argsort(fk, kind="stable")
    fk_sorted, block_sorted = fk[order], block[order]
    boundaries = np.flatnonzero(fk_sorted[1:] != fk_sorted[:-1]) + 1
    for start, end in zip(np.r_[0, boundaries], np.r_[boundaries, len(fk_sorted)]):
        if end - start > 1 and not (block_sorted[start:end] == block_sorted[start]).all():
            raise PermutationError(
                f"{label}: parent attributes are not constant within "
                f"foreign key {fk_sorted[start]!r}; the merged view is not a "
                "clean join, so permuting the FK is not well defined"
            )


def _deranged_permutation(fk: np.ndarray, rng: np.random.Generator,
                          label: str) -> Tuple[np.ndarray, int]:
    """A permutation p with fk[p[i]] != fk[i] for every i.

    Derangement is with respect to the PARENT, so rows sharing a parent may not
    simply swap with each other.  Returns the permutation and the number of
    repair swaps performed.
    """
    n = len(fk)
    distinct = pd.unique(fk)
    if n < 2 or len(distinct) < 2:
        raise PermutationError(
            f"{label}: {n} rows over {len(distinct)} distinct parents -- no "
            "derangement with respect to the parent exists"
        )

    perm = rng.permutation(n)
    repairs = 0
    for _ in range(MAX_REPAIR_PASSES):
        bad = np.flatnonzero(fk[perm] == fk)
        if bad.size == 0:
            return perm, repairs
        # Repair by swapping each offending row's assignment with a random other
        # row, accepting only swaps that leave neither row on its own parent.
        for i in bad:
            for j in rng.permutation(n):
                if fk[perm[j]] != fk[i] and fk[perm[i]] != fk[j]:
                    perm[i], perm[j] = perm[j], perm[i]
                    repairs += 1
                    break
    raise PermutationError(
        f"{label}: could not reach a parent-derangement in "
        f"{MAX_REPAIR_PASSES} passes ({np.flatnonzero(fk[perm] == fk).size} "
        "rows still on their own parent)"
    )


def permute(df_single: pd.DataFrame,
            df_merged: pd.DataFrame,
            class_slices: Sequence[Tuple[str, int, int]],
            fk_column: str,
            seed: int,
            model_num: int = -1) -> Tuple[pd.DataFrame, PermutationStats]:
    """Return ``df_merged`` with each row joined to a different parent.

    Parameters
    ----------
    df_single, df_merged
        Row-aligned single-table and merged-table views of the same records.
        ``df_single`` supplies the foreign key; ``df_merged`` supplies the
        parent block that gets permuted.
    class_slices
        ``(name, start, stop)`` row ranges that must be permuted independently
        -- one per membership class, so members are never paired with a
        non-member's parent or vice versa.
    fk_column
        The child table's foreign key.
    seed
        Permutation seed.  Only this changes between repeat runs of the control.
    """
    if len(df_single) != len(df_merged):
        raise PermutationError(
            f"single ({len(df_single)}) and merged ({len(df_merged)}) views are "
            "not row-aligned"
        )

    pcols = parent_columns(df_single, df_merged, fk_column)
    fk_all = df_single[fk_column].to_numpy()
    if pd.isna(fk_all).any():
        # A missing foreign key means a child with no parent; the degree
        # bookkeeping below would silently drop those rows.
        raise PermutationError(
            f"{int(pd.isna(fk_all).sum())} rows have a missing {fk_column!r}"
        )
    block_all = df_merged[pcols].to_numpy()
    permuted_block = block_all.copy()
    permuted_fk = fk_all.copy()

    stats = PermutationStats(model_num=model_num, n_rows=len(df_merged),
                             parent_columns=pcols)
    rng = np.random.default_rng(seed)

    covered = np.zeros(len(df_merged), dtype=bool)
    for name, start, stop in class_slices:
        if stop <= start:
            continue
        label = f"model {model_num} / {name}"
        fk = fk_all[start:stop]
        block = block_all[start:stop]
        _assert_parent_block_is_function_of_fk(fk, block, label)

        degrees = pd.Series(fk).value_counts()
        perm, repairs = _deranged_permutation(fk, rng, label)

        permuted_block[start:stop] = block[perm]
        permuted_fk[start:stop] = fk[perm]
        covered[start:stop] = True

        identical = int((block[perm] == block).all(axis=1).sum())

        stats.classes.append(dict(
            name=name, n=int(stop - start), n_parents=int(degrees.size),
            expected_self_pairings=float((degrees ** 2).sum() / (stop - start)),
            repairs=int(repairs),
            identical_parent_block=identical,
        ))

    if not covered.all():
        raise PermutationError(
            f"{int((~covered).sum())} rows were not covered by any membership "
            "class; every row must be permuted or the control is partial"
        )

    stats.original_fk = fk_all
    stats.permuted_fk = permuted_fk

    out = df_merged.copy()
    out[pcols] = permuted_block
    _assert_invariants(df_single, df_merged, out, fk_all, permuted_fk,
                       pcols, fk_column, model_num)
    return out, stats


def _assert_invariants(df_single, df_merged_true, df_merged_perm,
                       fk_true, fk_perm, pcols, fk_column, model_num) -> None:
    """The four properties the control's validity rests on, plus two guards."""
    tag = f"model {model_num}"

    # 1. The multiset of FK values is preserved, so every parent enters the join
    #    with exactly its original multiplicity.
    if sorted(map(repr, fk_true)) != sorted(map(repr, fk_perm)):
        raise PermutationError(f"{tag}: foreign-key multiset changed")

    # 2. Row count is unchanged.
    if len(df_merged_perm) != len(df_merged_true):
        raise PermutationError(
            f"{tag}: row count changed "
            f"({len(df_merged_true)} -> {len(df_merged_perm)})"
        )

    # 3. No row is still joined to its original parent.
    self_paired = int((fk_perm == fk_true).sum())
    if self_paired:
        raise PermutationError(
            f"{tag}: {self_paired} rows are still joined to their own parent"
        )

    # 4. Per-parent join degree distribution is unchanged.
    d_true = pd.Series(fk_true).value_counts().sort_index()
    d_perm = pd.Series(fk_perm).value_counts().sort_index()
    if not d_true.equals(d_perm):
        raise PermutationError(f"{tag}: per-parent join degree distribution changed")

    # 5. Child-side columns are untouched -- only the parent block moved.
    child_cols = [c for c in df_merged_true.columns if c not in set(pcols)]
    if not df_merged_perm[child_cols].equals(df_merged_true[child_cols]):
        raise PermutationError(f"{tag}: child-side columns were modified")

    # 5b. Each parent row is still internally intact: the permuted parent blocks
    #     are a permutation of the original blocks as WHOLE ROWS, which is what
    #     rules out having shuffled parent columns independently.
    a = df_merged_true[pcols].to_numpy()
    b = df_merged_perm[pcols].to_numpy()
    if sorted(map(tuple, a.tolist())) != sorted(map(tuple, b.tolist())):
        raise PermutationError(
            f"{tag}: parent blocks are not a row-wise permutation of the "
            "originals (columns may have been shuffled independently)"
        )

    # 6. The realised parent blocks agree with the permuted foreign keys: row i
    #    carries exactly the attributes of parent fk_perm[i].  This is what ties
    #    "we permuted the FK vector" to "the merged table changed accordingly";
    #    without it the two could drift apart silently.
    canonical = {}
    for k, blk in zip(fk_true, map(tuple, a.tolist())):
        canonical.setdefault(k, blk)
    for i, (k, blk) in enumerate(zip(fk_perm, map(tuple, b.tolist()))):
        if canonical[k] != blk:
            raise PermutationError(
                f"{tag}: row {i} carries attributes that do not belong to its "
                f"permuted parent {k!r}"
            )


def report(all_stats: Dict[int, PermutationStats], seed: int) -> str:
    lines = [
        "=" * 60,
        f"Permutation control ACTIVE (seed {seed})",
        "=" * 60,
        "Mapper supervision target is Phi_multi(x~'), each child row joined to a",
        "different parent.  Merged diffusion models are unchanged and still",
        "trained on true joins; only the input they are evaluated at differs.",
        "Permutation is within-partition and within-membership-class, and is a",
        "true derangement with respect to the parent.  NOTE: using membership",
        "labels to keep the permutation inside a class is legitimate here only",
        "because this is a diagnostic, not a deployable attack.",
    ]
    lines += [all_stats[m].summary() for m in sorted(all_stats)]
    lines.append("=" * 60)
    return "\n".join(lines)

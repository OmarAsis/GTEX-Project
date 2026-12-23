"""Verify exact module recovery across the 200 Pearson half-networks."""

import pandas as pd

from shared.paths import PROCESSED


def main():
    members = pd.read_parquet(
        PROCESSED / "module_membership_louvain_res1.0.parquet"
    ).set_index("gene_id").module_id
    half = pd.read_parquet(PROCESSED / "stability/gene_module_assignments_repeats.parquet")
    preservation = pd.read_parquet(PROCESSED / "stability/module_preservation_repeats.parquet")
    assert len(members) == 5000 and members.index.is_unique
    reference = {
        label: frozenset(group.index) for label, group in members.groupby(members) if label != "M0"
    }
    assert len(reference) == 21 and len(reference["M015"]) == 15
    assert half.groupby("repeat").split.nunique().eq(2).all() and half.repeat.nunique() == 100

    # Compare sets of genes because module labels can change between partitions.
    rows = []
    for (repeat, split), part in half.groupby(["repeat", "split"]):
        assert len(part) == 5000 and set(part.gene_id) == set(members.index)
        seen = {frozenset(g.gene_id) for key, g in part.groupby("module_id") if key != "M0"}
        rows.extend((repeat, split, key, genes in seen) for key, genes in reference.items())
    checks = pd.DataFrame(rows, columns=["repeat", "split", "full_module_id", "exact"])
    paired = checks.merge(preservation, on=["repeat", "split", "full_module_id"], validate="1:1")
    assert len(paired) == 4200 and paired.exact.eq(paired.jaccard.eq(1)).all()
    stats = checks.groupby("full_module_id").exact.agg(exact_matches="sum", networks="size")
    stats.insert(0, "genes", [len(reference[m]) for m in stats.index])
    assert stats.loc["M015", "exact_matches"] == 200 and stats.loc["M012", "exact_matches"] == 22
    out = PROCESSED / "module_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out / "exact_membership.csv")
    print(stats)


if __name__ == "__main__":
    main()

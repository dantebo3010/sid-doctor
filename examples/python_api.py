"""End-to-end Python API example for sid-doctor on tiny synthetic data.

Runs offline using only the Python 3.10+ standard library (no files written):
  1. Generate synthetic clustered Gaussian embeddings
  2. Tokenize with RK-Means and run diagnostics
  3. Audit pre-computed semantic IDs (exact metrics)
  4. Compare two assignments across random seeds (ARI & pair retention)
  5. Plan a codebook size (uniform-random reference baseline)
  6. Repair pre-suffix collisions with deterministic suffixes
  7. Run collision-corrected evaluation (CCE) on synthetic queries
  8. Evaluate opt-in quality gates

Run from the repository root:
    PYTHONPATH=src python3 examples/python_api.py
"""

from __future__ import annotations

from collections import Counter

from sid_doctor import (
    EvaluationQuery,
    RKMeansTokenizer,
    SidCatalog,
    audit_sids,
    build_diagnostic_gates,
    compare_sids,
    diagnose,
    evaluate_gates,
    evaluate_predictions,
    generate_synthetic_embeddings,
    plan_codebook,
    repair_sids,
)


def main() -> None:
    print("=== sid-doctor Python API Example (synthetic data) ===")

    # 1. Generate tiny synthetic clustered embeddings (60 items, 12 dims, 6 skewed clusters)
    dataset = generate_synthetic_embeddings(
        n_items=60,
        dim=12,
        n_clusters=6,
        cluster_std=0.45,
        skew=0.8,
        seed=42,
    )
    print(
        f"\n[1] Synthetic embeddings: items={dataset.n_items}, dim={dataset.dim}, "
        f"source={dataset.source}"
    )

    # 2. Tokenize with RK-Means and run diagnostics
    levels = 3
    codebook_size = 6
    tok_a = RKMeansTokenizer(
        levels=levels,
        codebook_size=codebook_size,
        max_iter=20,
        seed=42,
    ).fit_transform(dataset)
    diag = diagnose(tok_a, n_samples=200, temperature=0.7, seed=42)
    print(
        f"\n[2] Diagnostics (L={diag.levels}, K={diag.codebook_size}, seed=42):\n"
        f"    health_score={diag.health_score}/100 (grade={diag.health_grade})\n"
        f"    pre_suffix_collisions={diag.collision_count}/{diag.n_items} "
        f"({diag.collision_rate:.2%}), max_bucket={diag.max_bucket_size}\n"
        f"    mean_codebook_utilization={diag.mean_codebook_utilization:.2%}\n"
        f"    mse={diag.initial_mse:.4f} -> {diag.reconstruction_error_per_level[-1]:.4f} "
        f"(final_relative_mse={diag.final_relative_mse:.4f})\n"
        f"    invalid_rate: uniform={diag.unconstrained_uniform_invalid_rate:.2%}, "
        f"temp={diag.unconstrained_temp_invalid_rate:.2%}, "
        f"trie={diag.trie_constrained_invalid_rate:.2%}"
    )

    # 3. Audit pre-computed base semantic IDs (exact metrics, no sampling)
    catalog_a = SidCatalog(
        item_ids=tok_a.item_ids,
        codes=tok_a.base_codes,
        source="synthetic:rkmeans_seed42",
    )
    audit = audit_sids(catalog_a, codebook_sizes=[codebook_size] * levels)
    print(
        f"\n[3] Audit (exact, codebook_size_source={audit.codebook_size_source}):\n"
        f"    unique_base_codes={audit.unique_base_codes}/{audit.n_items}, "
        f"collision_rate={audit.collision_rate:.2%}\n"
        f"    items_needing_suffix={audit.items_needing_suffix}, "
        f"min_suffix_alphabet={audit.min_suffix_alphabet_size}\n"
        f"    catalog_coverage={audit.catalog_coverage:.2%}, "
        f"exact_uniform_invalid_rate={audit.exact_uniform_unconstrained_invalid_rate:.2%}"
    )

    # 4. Compare two SID assignments on the same items (seed 42 vs. seed 7)
    tok_b = RKMeansTokenizer(
        levels=levels,
        codebook_size=codebook_size,
        max_iter=20,
        seed=7,
    ).fit_transform(dataset)
    catalog_b = SidCatalog(
        item_ids=tok_b.item_ids,
        codes=tok_b.base_codes,
        source="synthetic:rkmeans_seed7",
    )
    cmp = compare_sids(catalog_a, catalog_b)
    print(
        f"\n[4] Compare (seed=42 vs seed=7, common_items={cmp.common_items}):\n"
        f"    prefix1_ari={cmp.prefix_ari[0].ari:.4f}, "
        f"full_code_ari={cmp.full_code_ari:.4f}\n"
        f"    exact_full_code_match_rate={cmp.exact_full_code_match_rate:.2%}\n"
        f"    pair_retention_prefix1_f1={cmp.pair_retention_prefix1.f1:.4f}"
    )

    # 5. Plan a codebook size (uniform-random reference baseline, not a prediction)
    plan = plan_codebook(
        n_items=dataset.n_items,
        levels=levels,
        codebook_size=codebook_size,
        target_collision_rate=0.05,
    )
    assert plan.requested_estimate is not None
    assert plan.recommended_estimate is not None
    print(
        f"\n[5] Codebook Plan (uniform-random baseline, N={plan.n_items}, L={plan.levels}, "
        f"target<={plan.target_collision_rate:.0%}):\n"
        f"    requested K={plan.requested_codebook_size}: "
        f"expected_collision_rate={plan.requested_estimate.expected_collision_rate:.2%} "
        f"(capacity={plan.requested_estimate.capacity})\n"
        f"    recommended K={plan.recommended_codebook_size}: "
        f"expected_collision_rate={plan.recommended_estimate.expected_collision_rate:.2%} "
        f"(capacity={plan.recommended_estimate.capacity})"
    )

    # 6. Repair collisions by appending deterministic 0-based suffixes (L -> L + 1)
    repaired_catalog, repair = repair_sids(catalog_a)
    print(
        f"\n[6] Repair (deterministic suffix, levels {repair.levels_before}->{repair.levels_after}):\n"
        f"    pre_repair_collisions={repair.pre_repair_collision_count}/{repair.n_items} "
        f"({repair.pre_repair_collision_rate:.2%}), "
        f"colliding_buckets={repair.colliding_buckets}\n"
        f"    suffix_vocab_size={repair.suffix_vocab_size}, "
        f"items_needing_nonzero_suffix={repair.items_needing_nonzero_suffix}\n"
        f"    post_repair_uniqueness={repair.post_repair_uniqueness:.4f} "
        f"({repaired_catalog.n_items} unique length-{repaired_catalog.levels} codes)"
    )

    # 7. Collision-Corrected Evaluation (CCE) on 3 tiny synthetic queries
    counts = Counter(catalog_a.codes)
    colliding_item = next(
        item_id for item_id, code in zip(catalog_a.item_ids, catalog_a.codes) if counts[code] > 1
    )
    unique_item = next(
        item_id for item_id, code in zip(catalog_a.item_ids, catalog_a.codes) if counts[code] == 1
    )
    item_to_sid = dict(zip(catalog_a.item_ids, catalog_a.codes))
    invalid_sid = (codebook_size + 1, codebook_size + 1, codebook_size + 1)
    queries = [
        EvaluationQuery(
            query_id="q_colliding",
            target=colliding_item,
            predictions=(item_to_sid[colliding_item], item_to_sid[unique_item]),
        ),
        EvaluationQuery(
            query_id="q_unique_with_invalid",
            target=unique_item,
            predictions=(invalid_sid, item_to_sid[unique_item]),
        ),
        EvaluationQuery(
            query_id="q_miss",
            target=unique_item,
            predictions=(item_to_sid[colliding_item],),
        ),
    ]
    eval_report = evaluate_predictions(catalog_a, queries, ks=(1, 3))
    print(
        f"\n[7] Evaluate (CCE on {eval_report.n_queries} synthetic queries, "
        f"colliding_targets={eval_report.colliding_target_queries}/{eval_report.n_queries}):"
    )
    for row in eval_report.per_k:
        print(
            f"    K={row.k}: sid_hit={row.sid_hit:.4f}, item_hit={row.item_hit:.4f}, "
            f"sid_ndcg={row.sid_ndcg:.4f}, item_ndcg={row.item_ndcg:.4f}, "
            f"invalid_preds={row.invalid_predictions}/{row.total_predictions}"
        )

    # 8. Opt-in quality gates against the DiagnosticReport
    gates = build_diagnostic_gates(max_collision_rate=0.25, min_health_score=70.0)
    gate_eval = evaluate_gates(diag, gates)
    status = "PASS" if gate_eval.passed else "FAIL"
    print(
        f"\n[8] Quality Gates ({status}: {gate_eval.total_count - gate_eval.failed_count}/"
        f"{gate_eval.total_count} passed):"
    )
    for res in gate_eval.results:
        label = "PASS" if res.passed else "FAIL"
        print(
            f"    {label} {res.metric}: actual={res.actual:.4f} "
            f"({res.operator} {res.threshold:g})"
        )


if __name__ == "__main__":
    main()

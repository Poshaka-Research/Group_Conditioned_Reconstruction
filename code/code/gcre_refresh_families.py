"""Deterministic duplicate-evidence sensitivity; no split or outcome access."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import math
from typing import Any

import numpy as np


def _identifier(value: Any, label: str) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{label} must be a nonempty identifier")
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{label} must be a finite integer or string")
        value = int(value)
    if not isinstance(value, (str, int, np.integer)):
        raise ValueError(f"{label} has an unsupported type")
    result = str(value)
    if not result.strip():
        raise ValueError(f"{label} must be nonempty")
    return result


def merge_duplicate_families(
    recipe_ids: Sequence[Any],
    family_ids: Sequence[Any],
    crosswalk_rows: Iterable[Mapping[str, Any]],
) -> np.ndarray:
    """Union legacy families with full-crosswalk duplicate cluster membership.

    Null/NaN clusters mean absent evidence. Other cluster values must be
    nonblank strings. Crosswalk IDs may repeat, allowing a noneligible recipe
    to bridge clusters. All rows must therefore be supplied, not cohort-filtered.
    An unchanged legacy component retains its ID. A component merging multiple
    legacy families takes the lexical minimum *eligible* recipe ID; noneligible
    nodes carry connectivity only. Input order and crosswalk order do not affect
    labels. No confidence threshold or outcome-dependent decision is applied.
    """
    ids = [_identifier(v, "recipe_id") for v in recipe_ids]
    families = [_identifier(v, "family_id") for v in family_ids]
    if len(ids) != len(families):
        raise ValueError("recipe_ids and family_ids must have equal length")
    if len(set(ids)) != len(ids):
        raise ValueError("recipe_ids must be unique")
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first_family: dict[str, str] = {}
    for recipe, family in zip(ids, families):
        union(recipe, first_family.setdefault(family, recipe))
    first_cluster: dict[str, str] = {}
    for row in crosswalk_rows:
        if "recipe_id" not in row or "dup_cluster_id" not in row:
            raise ValueError("crosswalk rows require recipe_id and dup_cluster_id")
        recipe = _identifier(row["recipe_id"], "crosswalk recipe_id")
        cluster = row["dup_cluster_id"]
        if cluster is None or (
            isinstance(cluster, (float, np.floating)) and math.isnan(cluster)
        ):
            continue
        if not isinstance(cluster, str) or not cluster.strip():
            raise ValueError("dup_cluster_id must be a nonblank string or null")
        union(recipe, first_cluster.setdefault(cluster, recipe))
    members: dict[str, list[int]] = defaultdict(list)
    for i, recipe in enumerate(ids):
        members[find(recipe)].append(i)
    labels: dict[str, str] = {}
    for root, indices in members.items():
        old = {families[i] for i in indices}
        labels[root] = next(iter(old)) if len(old) == 1 else min(ids[i] for i in indices)
    # A preserved arbitrary legacy label must not collide with a new merged label.
    if len(set(labels.values())) != len(labels):
        raise ValueError("merged label collides with a preserved legacy family ID")
    return np.asarray([labels[find(recipe)] for recipe in ids], dtype=str)

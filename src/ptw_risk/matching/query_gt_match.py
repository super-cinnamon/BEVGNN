"""
query_gt_match.py

Matches queries to ground-truth instances of the same sample by BEV centre distance
(Hungarian, pairs farther than max_dist rejected; spec §12). Used for label transfer and
evaluation only, never at inference. The ego is not a ground-truth target (spec §19), so
callers pass non-ego instances only: a query on the ego stays unmatched ("no object").

Inputs : query centres [Q, 2], ground-truth centres [G, 2] (ego frame, metres)
Outputs: per-query ground-truth index [Q] (-1 unmatched)
Used by: caching/run_matching_cache.py, evaluation/
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from ptw_risk.matching.hungarian import assign, assignment_vector


def match_queries_to_gt(query_xy_m: np.ndarray, gt_xy_m: np.ndarray, max_dist_m: float) -> np.ndarray:
    """
    Hungarian matching on BEV centre distance.

    Args:
        query_xy_m: [Q, 2] query box centres, ego frame, metres.
        gt_xy_m:    [G, 2] ground-truth box centres, ego frame, metres.
        max_dist_m: rejection distance (config: query_gt_max_dist_m).

    Returns:
        [Q] int, index into the ground-truth rows, -1 where unmatched.
    """
    query_xy_m = np.asarray(query_xy_m, float).reshape(-1, 2)
    gt_xy_m = np.asarray(gt_xy_m, float).reshape(-1, 2)
    if len(query_xy_m) == 0 or len(gt_xy_m) == 0:
        return np.full(len(query_xy_m), -1, dtype=int)
    rows, cols = assign(cdist(query_xy_m, gt_xy_m), max_cost=max_dist_m)
    return assignment_vector(len(query_xy_m), rows, cols)

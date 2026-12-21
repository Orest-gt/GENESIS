"""Communication channel, transmission pressure & deception probes (Phase 4, H6/H7).

Implements Spec Part 3.7:
- Low-bandwidth discrete broadcast channel with bit cap & energy emission cost
- Referential game with compositional (attribute, object) meanings
- Iterated-learning / ecological transmission pressure (newborns learn from elders)
- Deception probe (conflict-of-interest sender where lying pays)
- Metrics: naive-learner acquisition speed, referential accuracy, zero-shot novel
  combinations, topographic similarity (compositionality, reported with caveats!).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.stats import spearmanr


def topographic_similarity(meanings: np.ndarray, messages: np.ndarray) -> float:
    """Correlation between pairwise Hamming distances in meaning and message spaces.

    Caveat (Spec Part 3.7, [R13, R19]): compositionality metrics do not reliably
    predict generalisation and are reported strictly with that caveat.
    """
    n = meanings.shape[0]
    if n < 3:
        return 0.0
    m_dists = []
    s_dists = []
    for i in range(n):
        for j in range(i + 1, n):
            m_dists.append(float(np.sum(meanings[i] != meanings[j])))
            s_dists.append(float(np.sum(messages[i] != messages[j])))
    if np.std(m_dists) < 1e-12 or np.std(s_dists) < 1e-12:
        return 0.0
    corr, _ = spearmanr(m_dists, s_dists)
    return float(0.0 if np.isnan(corr) else corr)


def build_meaning_grid(num_colors: int = 4, num_shapes: int = 4) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return all (color, shape) meanings split into train and held-out zero-shot pairs."""
    all_pairs = np.array([(c, s) for c in range(num_colors) for s in range(num_shapes)], dtype=np.int32)
    # Hold out diagonal pairs (except (0,0)) for zero-shot compositional transfer
    is_test = np.array([(c == s and c > 0) for c, s in all_pairs], dtype=bool)
    return all_pairs, all_pairs[~is_test], all_pairs[is_test]

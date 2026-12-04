from __future__ import annotations

import numpy as np

from src.topology.persistence_analyzer import TopologicalPersistenceAnalyzer


def test_enforce_metric_space_accepts_non_contiguous_input() -> None:
    base = np.array(
        [
            [0.0, 2.0, np.inf],
            [2.0, 0.0, 3.0],
            [np.inf, 3.0, 0.0],
        ],
        dtype=np.float32,
    )
    non_contiguous = base.T
    assert non_contiguous.flags["C_CONTIGUOUS"] is False

    analyzer = TopologicalPersistenceAnalyzer()
    corrected = analyzer.enforce_metric_space(non_contiguous)

    assert corrected.flags["C_CONTIGUOUS"] is True
    assert np.all(np.isfinite(corrected))
    assert np.allclose(np.diag(corrected), 0.0)


def test_calculate_dynamic_threshold_ignores_infinite_entries() -> None:
    matrix = np.array(
        [
            [0.0, 4.0, np.inf],
            [4.0, 0.0, 6.0],
            [np.inf, 6.0, 0.0],
        ],
        dtype=np.float32,
    )
    analyzer = TopologicalPersistenceAnalyzer()

    threshold = analyzer.calculate_dynamic_threshold(matrix)

    assert np.isfinite(threshold)
    assert threshold > 0.0

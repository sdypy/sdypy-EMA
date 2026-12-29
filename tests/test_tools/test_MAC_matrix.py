import pytest
import numpy as np

from sdypy import EMA as pyEMA


@pytest.mark.parametrize("dtype", [np.int64, np.int8])
def test_MAC_integer_modes(dtype):
    X = np.array([10, 0], dtype=dtype)
    A = np.array([[10, 0], [10, 10]], dtype=dtype)

    np.testing.assert_allclose(pyEMA.MAC(X, A), [[0.5, 0.0]])
    np.testing.assert_allclose(pyEMA.MAC(A[:, 0], X), 0.5)


def test_MAC_matrix():
    """
    Test MAC matrix computation on simple complex vector matrices.
    """

    PX = np.zeros((5, 5), dtype=complex)
    PX[::2] = 1.
    
    PY = np.zeros((5, 5), dtype=complex)
    PY[1::2] = 1.
    
    PZ = np.array([
        [0., 1., 0.],
        [0.+1.j, 0. ,0.+1.j]
        ], dtype=complex).T
    
    assert np.allclose(pyEMA.MAC(PX, PY), np.zeros((5, 5)))
    assert np.allclose(pyEMA.MAC(PX, PX), np.ones((5, 5)))
    assert np.allclose(pyEMA.MAC(PZ, PZ), np.identity(2))
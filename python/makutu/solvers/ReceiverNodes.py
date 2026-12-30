import numpy as np

import pyfuntides.solver as FTSolver

from ..tools.kokkosarrays import from_numpy, funtides_array, to_numpy


class ReceiverNodes:
    """
    Values of a nodal field at the receivers of this rank. Only the nodes used by the
    receivers are copied from the GPU to the host, not the whole field.

    Parameters
    ----------
        nodes : np.ndarray of int, shape (n_receivers, n)
            Nodes of each receiver: those of its element, or the nearest one (n = 1)
        weights : np.ndarray of float32, shape (n_receivers, n), optional
            Interpolation weights (default: 1)
    """

    def __init__(self, nodes, weights=None):
        nodes = np.asarray(nodes)
        self.weights = np.ones(nodes.shape, dtype=np.float32) if weights is None else weights
        used, position = np.unique(nodes, return_inverse=True)
        self._position = position.reshape(nodes.shape)
        self.size = used.size          # number of values copied at each read
        if self.size:
            self._kk_nodes = from_numpy(used.astype(np.int32))
            self._kk_values = funtides_array([self.size])

    def read(self, field):
        """Values at the receivers (float32, one per receiver) of a field, a Kokkos view [n_dof]."""
        if not self.size:              # no receiver on this rank
            return np.zeros(len(self.weights), dtype=np.float32)
        FTSolver.gather_nodes(field, self._kk_nodes, self._kk_values)
        return np.sum(to_numpy(self._kk_values)[self._position] * self.weights, axis=1)

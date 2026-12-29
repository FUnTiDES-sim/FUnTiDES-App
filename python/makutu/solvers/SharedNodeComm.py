import numpy as np

from ..tools.kokkosarrays import copy_to_device, from_numpy, funtides_array, to_numpy


class SharedNodeComm:
    """
    Sum of a nodal vector over the ranks sharing its nodes, for a partition of any shape.

    Same interface as :class:`BoundaryComm` (slabs along x), for any number of neighbours. Every
    rank sends its own part to all its neighbours before adding anything: a node shared by more
    than two ranks receives each part once.

    All the ranks add the parts in the same order (by rank), so that the copies of a node hold
    the same float32 value. Otherwise the copies of a node shared by three ranks or more differ
    by a rounding error at each time step, and drift apart since nothing ties them together.

    Parameters
    ----------
    comm : mpi4py communicator
    shared_nodes : dict {rank: array of int}
        Local index of the nodes shared with each neighbour; two neighbours list the same nodes in
        the same order (``shared_nodes`` of ``pyfuntides.model.extract_partition``).
    """

    def __init__(self, comm, shared_nodes):
        self.comm = comm
        shared = {int(r): np.asarray(n, dtype=np.int32) for r, n in sorted(shared_nodes.items())}
        # Each shared node once, and its position in this list for each neighbour: a single
        # device <-> host transfer per exchange, whatever the number of neighbours
        self.nodes = np.unique(np.concatenate(list(shared.values()))) if shared else np.empty(0, np.int32)
        self.position = {r: np.searchsorted(self.nodes, n) for r, n in shared.items()}
        self._views = None

    def _total(self, values):
        """Sum over the ranks at ``self.nodes``, given the part of this rank."""
        from mpi4py import MPI
        received = {r: np.empty(p.size, np.float32) for r, p in self.position.items()}
        sent = {r: values[p] for r, p in self.position.items()}
        requests = [self.comm.Irecv(received[r], source=r) for r in received]
        requests += [self.comm.Isend(sent[r], dest=r) for r in sent]
        MPI.Request.Waitall(requests)
        total = np.zeros(self.nodes.size, np.float32)
        for r in sorted([*received, self.comm.Get_rank()]):
            if r in received:
                total[self.position[r]] += received[r]   # the nodes of one neighbour are distinct
            else:
                total += values
        return total

    def sync_accumulate(self, field):
        """Sum the shared nodes of a 1-D float32 array or Kokkos view, in place."""
        if self.nodes.size == 0:
            return
        if isinstance(field, np.ndarray):
            field[self.nodes] = self._total(field[self.nodes].astype(np.float32))
            return
        import pyfuntides.solver as Solver
        if self._views is None:
            self._views = from_numpy(self.nodes), funtides_array([self.nodes.size])
        nodes, buffer = self._views
        Solver.gather_nodes(field, nodes, buffer)
        values = to_numpy(buffer)
        # Replace the values by the total: x - x is exactly 0, then 0 + total is exactly total
        for increment in (-values, self._total(values)):
            copy_to_device(buffer, increment)
            Solver.scatter_add_nodes(field, nodes, buffer)

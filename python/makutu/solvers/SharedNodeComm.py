import numpy as np

import kokkos

from ..tools.gpu import mpi_reads_gpu
from ..tools.kokkosarrays import from_numpy, funtides_array


class SharedNodeComm:
    """
    Sum of a nodal vector over the ranks sharing its nodes, for a partition of any shape.

    Same interface as :class:`BoundaryComm` (slabs along x), for any number of neighbours. Every
    rank sends its own part to all its neighbours before adding anything: a node shared by more
    than two ranks receives each part once.

    All the ranks add the parts in the same order (by rank), so that the copies of a node hold
    the same float32 value. Otherwise the copies of a node shared by three ranks or more differ
    by a rounding error at each time step, and drift apart since nothing ties them together.

    A Kokkos view is packed and summed on the device. The messages go from device to device when
    MPI can read the device memory (``gpu_direct``), through host buffers otherwise; the result is
    the same to the last bit.

    Parameters
    ----------
    comm : mpi4py communicator
    shared_nodes : dict {rank: array of int}
        Local index of the nodes shared with each neighbour; two neighbours list the same nodes in
        the same order (``shared_nodes`` of ``pyfuntides.model.extract_partition``).
    gpu_direct : bool, optional
        Give the device buffers to MPI. Default: if the MPI library supports it
        (:func:`makutu.tools.gpu.mpi_reads_gpu`). True with an MPI that does not crashes the run.
    """

    def __init__(self, comm, shared_nodes, gpu_direct=None):
        self.comm = comm
        shared = {int(r): np.asarray(n, dtype=np.int32) for r, n in sorted(shared_nodes.items())}
        # Messages: the nodes of each neighbour one after the other, slice[r] for the rank r
        self.send_nodes = np.concatenate(list(shared.values())) if shared else np.empty(0, np.int32)
        ends = np.cumsum([0] + [n.size for n in shared.values()])
        self.slices = {r: slice(int(a), int(b)) for r, a, b in zip(shared, ends[:-1], ends[1:])}
        # Parts of each shared node, by rank: position in the received values, -1 for this rank
        self.nodes, position = np.unique(self.send_nodes, return_inverse=True)
        n = self.nodes.size
        node = np.concatenate([position.ravel(), np.arange(n)])
        source = np.concatenate([np.arange(self.send_nodes.size), np.full(n, -1)])
        rank = np.concatenate([np.repeat(list(shared), np.diff(ends)), np.full(n, comm.Get_rank())])
        order = np.lexsort((rank, node))
        self.sources = source[order].astype(np.int32)
        self.offsets = np.concatenate([[0], np.cumsum(np.bincount(node, minlength=n))]).astype(np.int32)
        # On a CPU build the views are in host memory: MPI always reads them
        self.on_host = kokkos.DefaultMemorySpace == kokkos.HostSpace
        self.gpu_direct = False
        if not self.on_host:
            self.gpu_direct = mpi_reads_gpu(comm) if gpu_direct is None else bool(gpu_direct)
        self._views = None

    def _exchange(self, sent, received):
        """Send ``sent[r]`` to each neighbour r and receive its values in ``received[r]`` (MPI buffers)."""
        from mpi4py import MPI
        requests = [self.comm.Irecv([received[r], MPI.FLOAT], source=r) for r in self.slices]
        requests += [self.comm.Isend([sent[r], MPI.FLOAT], dest=r) for r in self.slices]
        MPI.Request.Waitall(requests)

    def _device_views(self):
        """Index lists and message buffers in device memory, and the MPI buffers of the messages."""
        import pyfuntides.solver as Solver
        from mpi4py import MPI
        if not hasattr(Solver, "sum_shared_nodes"):
            raise RuntimeError("this FUnTiDES has no sum_shared_nodes: rebuild and install it")
        index = [from_numpy(a) for a in (self.send_nodes, self.nodes.astype(np.int32), self.offsets, self.sources)]
        buffers = [funtides_array([self.send_nodes.size]) for _ in range(2)]         # sent, received
        if self.gpu_direct or self.on_host:
            mirrors = [None, None]
            messages = [{r: MPI.buffer.fromaddress(Solver.data_address(b) + 4 * s.start, 4 * (s.stop - s.start))
                         for r, s in self.slices.items()} for b in buffers]
        else:
            mirrors = [kokkos.create_mirror_view(b) for b in buffers]
            messages = [{r: np.asarray(m)[s] for r, s in self.slices.items()} for m in mirrors]
        return index, buffers, mirrors, messages

    def sync_accumulate(self, field):
        """Sum the shared nodes of a 1-D float32 array or Kokkos view, in place."""
        if self.nodes.size == 0:
            return
        if isinstance(field, np.ndarray):
            sent, received = field[self.send_nodes].astype(np.float32), np.empty(self.send_nodes.size, np.float32)
            self._exchange(*({r: b[s] for r, s in self.slices.items()} for b in (sent, received)))
            # np.add.at adds in the order of the list, as on the device
            parts = np.where(self.sources < 0, np.repeat(field[self.nodes], np.diff(self.offsets)),
                             received[self.sources])
            total = np.zeros(self.nodes.size, np.float32)
            np.add.at(total, np.repeat(np.arange(self.nodes.size), np.diff(self.offsets)), parts.astype(np.float32))
            field[self.nodes] = total
            return
        import pyfuntides.solver as Solver
        if self._views is None:
            self._views = self._device_views()
        (send_nodes, nodes, offsets, sources), (sent, received), mirrors, messages = self._views
        Solver.gather_nodes(field, send_nodes, sent)      # ends with a fence: the buffer is ready for MPI
        if mirrors[0] is not None:
            kokkos.deep_copy(mirrors[0], sent)
        self._exchange(*messages)
        if mirrors[1] is not None:
            kokkos.deep_copy(received, mirrors[1])
        Solver.sum_shared_nodes(field, nodes, offsets, sources, received)

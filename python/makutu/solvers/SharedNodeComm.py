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

    :meth:`start` and :meth:`finish` do the exchange in two parts, to compute in between what does not
    change the shared nodes.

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
        self._index = None          # device copies of send_nodes, nodes, offsets and sources
        self._buffers = []          # see _device_buffers, one per field exchanged at the same time
        self._pending = []          # MPI requests between start and finish

    def _post(self, sent, received, tag=0):
        """Start to send ``sent[r]`` to each neighbour r and to receive ``received[r]``: list of requests."""
        from mpi4py import MPI
        return ([self.comm.Irecv([received[r], MPI.FLOAT], source=r, tag=tag) for r in self.slices]
                + [self.comm.Isend([sent[r], MPI.FLOAT], dest=r, tag=tag) for r in self.slices])

    def _device_buffers(self):
        """Message buffers in device memory (sent, received), their host mirrors and the MPI buffers of the messages."""
        import pyfuntides.solver as Solver
        from mpi4py import MPI
        buffers = [funtides_array([self.send_nodes.size]) for _ in range(2)]         # sent, received
        if self.gpu_direct or self.on_host:
            mirrors = [None, None]
            messages = [{r: MPI.buffer.fromaddress(Solver.data_address(b) + 4 * s.start, 4 * (s.stop - s.start))
                         for r, s in self.slices.items()} for b in buffers]
        else:
            mirrors = [kokkos.create_mirror_view(b) for b in buffers]
            messages = [{r: np.asarray(m)[s] for r, s in self.slices.items()} for m in mirrors]
        return buffers, mirrors, messages

    def start(self, fields):
        """
        Send the shared nodes of Kokkos views (one per component), without waiting for those of the neighbours.

        The views can be changed until :meth:`finish`, except at the shared nodes.
        """
        if self.nodes.size == 0:
            return
        import pyfuntides.solver as Solver
        if self._pending:
            raise RuntimeError("SharedNodeComm.start called twice without finish")
        if self._index is None:
            if not hasattr(Solver, "sum_shared_nodes"):
                raise RuntimeError("this FUnTiDES has no sum_shared_nodes: rebuild and install it")
            self._index = [from_numpy(a) for a in (self.send_nodes, self.nodes.astype(np.int32), self.offsets,
                                                   self.sources)]
        while len(self._buffers) < len(fields):
            self._buffers.append(self._device_buffers())
        for tag, field in enumerate(fields):
            (sent, _), mirrors, messages = self._buffers[tag]
            Solver.gather_nodes(field, self._index[0], sent)      # ends with a fence: the buffer is ready for MPI
            if mirrors[0] is not None:
                kokkos.deep_copy(mirrors[0], sent)
            self._pending += self._post(*messages, tag)

    def finish(self, fields):
        """Wait for the values of the neighbours and sum the shared nodes of the views given to :meth:`start`."""
        if self.nodes.size == 0:
            return
        import pyfuntides.solver as Solver
        from mpi4py import MPI
        if len(self._pending) != 2 * len(self.slices) * len(fields):
            raise RuntimeError("SharedNodeComm.finish: not the fields given to start")
        MPI.Request.Waitall(self._pending)
        self._pending = []
        for field, ((_, received), mirrors, _) in zip(fields, self._buffers):
            if mirrors[1] is not None:
                kokkos.deep_copy(received, mirrors[1])
            Solver.sum_shared_nodes(field, *self._index[1:], received)

    def sync_accumulate(self, field):
        """Sum the shared nodes of a 1-D float32 array or Kokkos view, in place."""
        if not isinstance(field, np.ndarray):
            self.start([field])
            self.finish([field])
        elif self.nodes.size > 0:
            from mpi4py import MPI
            sent, received = field[self.send_nodes].astype(np.float32), np.empty(self.send_nodes.size, np.float32)
            MPI.Request.Waitall(self._post(*({r: b[s] for r, s in self.slices.items()} for b in (sent, received))))
            # np.add.at adds in the order of the list, as on the device
            parts = np.where(self.sources < 0, np.repeat(field[self.nodes], np.diff(self.offsets)),
                             received[self.sources])
            total = np.zeros(self.nodes.size, np.float32)
            np.add.at(total, np.repeat(np.arange(self.nodes.size), np.diff(self.offsets)), parts.astype(np.float32))
            field[self.nodes] = total

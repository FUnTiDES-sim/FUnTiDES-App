"""
Exchange of the shared nodes between MPI ranks: check of the sums, then time through the host and from
GPU to GPU.

    mpirun -np 4 python -m mpi4py bench_exchange.py [--nodes 10000 100000 1000000] [--repeat 200] [--all-visible]

The time is that of one exchange (packing, messages, sum) of a rank with all the others, for a number of
nodes shared with each of them; the largest of the ranks, median of the repetitions. ``GPU direct`` needs a
CUDA-aware MPI (makutu.tools.gpu.mpi_reads_gpu); the ranks must have one GPU each for the time to mean
anything.

``--all-visible`` leaves the GPUs of the node visible to every rank, Kokkos taking the one of its local
rank, instead of hiding those of the other ranks (select_gpu). Some MPI libraries copy directly between
two GPUs only if both are visible: compare the two times.
"""

import argparse
import time

import numpy as np
from mpi4py import MPI

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--nodes", type=int, nargs="*", default=[10_000, 100_000, 1_000_000])
ap.add_argument("--repeat", type=int, default=200)
ap.add_argument("--all-visible", action="store_true")
a = ap.parse_args()

if not a.all_visible:
    from makutu.tools.gpu import select_gpu
    select_gpu()

import kokkos  # noqa: E402

kokkos.initialize()

import pyfuntides.solver as Solver  # noqa: E402

from makutu.solvers import SharedNodeComm  # noqa: E402
from makutu.tools.gpu import mpi_reads_gpu  # noqa: E402
from makutu.tools.kokkosarrays import from_numpy, to_numpy  # noqa: E402

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()


def check(paths):
    """Random parts: each node on some of the ranks, summed by rank in float32. Exact equality."""
    held = np.random.default_rng(1).random((size, 20_000)) < 0.6
    rng = np.random.default_rng(100 + rank)
    mine = rng.permutation(np.flatnonzero(held[rank]))               # local numbering of its own
    local = np.full(held.shape[1], -1)
    local[mine] = np.arange(mine.size)
    shared = {r: local[held[rank] & held[r]] for r in range(size) if r != rank}
    shared = {r: n[n >= 0] for r, n in shared.items()}
    values = (rng.standard_normal(mine.size) * 10.0 ** rng.integers(-3, 4, mine.size)).astype(np.float32)
    whole = np.zeros(held.shape, np.float32)
    whole[rank, mine] = values
    comm.Allreduce(MPI.IN_PLACE, whole)
    expected = np.zeros(held.shape[1], np.float32)
    for r in range(size):
        expected += whole[r]
    for name, direct in paths.items():
        exchange = SharedNodeComm(comm, shared, direct)
        field = values.copy() if direct is None else from_numpy(values)
        exchange.sync_accumulate(field)
        result = field if direct is None else to_numpy(field)
        if not np.array_equal(result, expected[mine]):
            raise AssertionError(f"rank {rank}, {name}: wrong sum of the shared nodes")
        if direct is not None:
            # Three components at the same time; the other nodes change between start and finish
            views = [from_numpy(values * c) for c in (1, 2, -4)]
            inside = np.setdiff1d(np.arange(mine.size), exchange.nodes).astype(np.int32)
            exchange.start(views)
            for view in views:
                Solver.scatter_add_nodes(view, from_numpy(inside), from_numpy(np.ones(inside.size, np.float32)))
            exchange.finish(views)
            for c, view in zip((1, 2, -4), views):
                total = expected[mine] * np.float32(c)
                total[inside] = values[inside] * np.float32(c) + np.float32(1)
                if not np.array_equal(to_numpy(view), total):
                    raise AssertionError(f"rank {rank}, {name}: wrong sums in two parts, component x{c}")
            del views
        del exchange, field
    if rank == 0:
        print(f"{size} ranks: same sums to the last bit ({', '.join(paths)})", flush=True)


def measure(n, direct):
    """Median time (s) of an exchange of n nodes with each of the other ranks."""
    shared = {r: (np.arange(n) + n * k) * 3 for k, r in enumerate(r for r in range(size) if r != rank)}
    field = from_numpy(np.ones(3 * n * max(1, size - 1), np.float32))
    exchange = SharedNodeComm(comm, shared, direct)
    times = []
    for _ in range(a.repeat + 5):
        comm.Barrier()
        start = time.perf_counter()
        exchange.sync_accumulate(field)
        times.append(time.perf_counter() - start)
    del exchange, field
    return float(np.median(np.max(comm.allgather(times[5:]), axis=0)))            # first ones: set-up


def main():
    direct = mpi_reads_gpu(comm) and kokkos.DefaultMemorySpace != kokkos.HostSpace
    if rank == 0:
        print(f"MPI: {MPI.Get_library_version().splitlines()[0][:60]}; GPU direct: {'yes' if direct else 'no'}", flush=True)
    check({"numpy": None, "through the host": False, **({"GPU direct": True} if direct else {})})
    if rank == 0 and a.nodes:
        print(f"{'nodes/neighbour':>16} {'message':>10} {'host':>11}" + (f" {'GPU direct':>11} {'gain':>6}" if direct else ""))
    for n in a.nodes:
        t = [measure(n, d) for d in ([False, True] if direct else [False])]
        if rank == 0:
            print(f"{n:16d} {4e-6 * n:7.2f} MB" + "".join(f" {1e3 * x:8.3f} ms" for x in t)
                  + (f" {t[0] / t[1]:6.1f}" if direct else ""), flush=True)


main()
import gc  # noqa: E402
gc.collect()
kokkos.finalize()

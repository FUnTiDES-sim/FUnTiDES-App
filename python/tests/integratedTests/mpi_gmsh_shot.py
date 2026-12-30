"""
Shot on a Gmsh mesh partitioned by METIS.

Run with ``mpirun -np N python mpi_gmsh_shot.py MESH.msh OUTPUT.npz [SPONGE [elastic]]`` (width of the sponge
layers, m; acoustic by default): rank 0 writes the traces (reduced over the ranks), the last field and the partition. Used by test_mpi_metis.py.
"""

import os
import sys
from functools import partial

import numpy as np
from mpi4py import MPI

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import kokkos  # noqa: E402

kokkos.initialize()

import pyfuntides.solver as FTSolver  # noqa: E402

from makutu.mesh import GmshMesh  # noqa: E402
from makutu.solvers import AcousticSolver, ElasticSolver  # noqa: E402
from makutu.tools.kokkosarrays import to_numpy  # noqa: E402

DT, TMAX = 5e-4, 0.7


def points(dim):
    """Source and receivers; the free surface and the absorbing edges are reached before TMAX."""
    if dim == 2:
        return [510.0, 0.0, 330.0], [[x, 0.0, z] for x in (110.0, 500.0, 870.0) for z in (45.0, 500.0, 910.0)]
    return [510.0, 480.0, 330.0], [[x, y, z] for x in (110.0, 500.0, 870.0) for y in (210.0, 500.0)
                                   for z in (45.0, 500.0)]


def main(filename, output, sponge=0.0, physics="acoustic"):
    elastic = physics == "elastic"
    comm = MPI.COMM_WORLD
    on_gpu = kokkos.DefaultMemorySpace != kokkos.HostSpace
    materials = ({10: (2250.0, 2000.0, 1300.0), 11: (3000.0, 2200.0, 1700.0)} if elastic
                 else {10: (1500.0, 1000.0), 11: (2500.0, 1000.0)})
    mesh = GmshMesh(filename, 3 if elastic else 2, materials, comm=comm)
    source, receivers = points(mesh.dim)
    if mesh.partition is not None:
        assert np.array_equal(np.flatnonzero(mesh.element_rank == comm.Get_rank()), mesh.partition.elements)
    # Mesh vertices as receivers: some lie on the interfaces between the parts
    receivers = receivers + np.load(output + ".nodes.npy").tolist()
    solver_class = partial(ElasticSolver, sourceComponents=("x", "z")) if elastic else AcousticSolver
    solver = solver_class(implem_type=FTSolver.ImplemType.MAKUTU, mesh_type=FTSolver.MeshType.UNSTRUCT,
                            model_location=FTSolver.ModelLocationType.ONELEMENTS, dt=DT, minTime=0.0,
                            maxTime=TMAX, dtSeismo=DT, sourceType="ricker2", sourceFreq=8.0,
                            sponge_size=[float(sponge)] * 3, surface_sponge=True, taper_delta=1e-3,
                            **mesh.solver_kwargs())
    solver.initialize()
    # MAKUTU_OVERLAP=0: whole step before the exchange
    overlap = mesh.partition is not None and os.environ.get("MAKUTU_OVERLAP", "1") == "1" and on_gpu
    assert (solver._overlap is not None) == overlap
    solver.updateSourceAndReceiversFromCoords([source], receivers)
    solver.evaluateSource()
    for t in range(solver.n_time_steps):
        solver.execute(t)
    # One column per component
    current = np.stack([to_numpy(solver.data.get_current_field(c)) for c in range(solver._numComponents())], axis=1)
    xyz = np.array([[mesh.model.node_coord(n, a) for a in range(3)] for n in range(len(current))])
    field = comm.gather(np.column_stack([xyz, current]), root=0)
    if mesh.partition is not None:
        # The copies of a shared node are the same float32: otherwise they drift apart
        assert mesh.shared_nodes
        requests = [comm.isend((xyz[n], current[n]), dest=r) for r, n in mesh.shared_nodes.items()]
        for r, n in mesh.shared_nodes.items():
            there, values = comm.recv(source=r)
            assert np.abs(there - xyz[n]).max() < 1e-2 and np.array_equal(values, current[n])
        MPI.Request.waitall(requests)
    # Exchange of the shared nodes: from GPU to GPU or through the host, size of each message
    exchange = solver.boundary_comm
    gpu_direct = comm.gather(bool(getattr(exchange, "gpu_direct", False)), root=0)
    message_bytes = comm.gather([4 * (s.stop - s.start) for s in getattr(exchange, "slices", {}).values()], root=0)
    interface = comm.gather(0 if mesh.partition is None else mesh.interface_elements.size, root=0)
    # Elastic: ux, uy and uz one after the other
    traces = np.hstack(solver.getAllDisplacementAtReceivers()) if elastic else solver.getPressureAtReceivers()
    held = comm.gather(int(sum(e >= 0 for e in solver.receiverElementIndices)), root=0)
    neighbours = comm.gather(sorted(mesh.shared_nodes or {}), root=0)
    centres = comm.gather(mesh._corners.mean(axis=1), root=0)
    if comm.Get_rank() == 0:
        assert sum(held) == len(receivers)              # each receiver on one rank only
        np.savez(output, traces=traces, centres=np.concatenate(centres),
                 rank=np.repeat(np.arange(len(centres)), [len(c) for c in centres]),
                 max_neighbours=max(map(len, neighbours)), receivers=receivers, interface=interface, on_gpu=on_gpu,
                 gpu_direct=gpu_direct, message_bytes=np.concatenate(message_bytes),
                 field=np.concatenate(field))
    try:
        solver.updateSourceAndReceiversFromCoords([source], [[5000.0, 0.0, 10.0]])
    except ValueError:
        pass
    else:
        raise AssertionError("a point outside the mesh must be an error on every rank")
    del solver, mesh


if __name__ == "__main__":
    main(*sys.argv[1:])
    kokkos.finalize()

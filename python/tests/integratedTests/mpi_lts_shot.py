"""
2-D acoustic shot with local time stepping (dt and dt/2) on a Gmsh mesh partitioned by METIS.

Run with ``mpirun -np N python mpi_lts_shot.py MESH.msh OUTPUT.npz MODE STEPS.npz``. MODE: ``lts``;
``weighted`` (the same, METIS gives each rank its share of the elements at dt/2); ``half`` or ``global`` (the
whole mesh at dt/2 or dt, with AcousticSolver). STEPS.npz holds dt and the cfl that separates the two groups
of elements; the mode ``lts`` computes them, and writes the file if it does not exist. Used by test_mpi_metis.py.
"""

import os
import sys

import numpy as np
from mpi4py import MPI

from makutu.tools.gpu import select_gpu

select_gpu()
import kokkos  # noqa: E402

kokkos.initialize()
import pyfuntides.solver as FTSolver  # noqa: E402

from makutu.mesh import GmshMesh, LocalTimeStepWeights  # noqa: E402
from makutu.solvers import AcousticSolver, LocalTimeStepSolver, suggestLocalTimeStep  # noqa: E402
from makutu.tools.kokkosarrays import to_numpy  # noqa: E402

ORDER, TMAX, F0 = 3, 0.7, 10.0
SOURCE = [430.0, 0.0, 560.0]                     # above the fast layer, whose top is at the depth 600 m
RECEIVERS = [[x, 0.0, z] for z in (40.0, 700.0) for x in (150.0, 330.0, 510.0, 690.0, 870.0)]


def main(filename, output, mode, steps_file):
    comm = MPI.COMM_WORLD
    materials = {10: (1500.0, 1000.0), 11: (2500.0, 1000.0)}
    weights = None
    if mode == "weighted":
        steps = np.load(steps_file)
        weights = LocalTimeStepWeights(ORDER, materials, steps["dt"], steps["cfl"])
    mesh = GmshMesh(filename, ORDER, materials, comm=comm, weights=weights)
    if mode == "lts":
        dt, cfl = suggestLocalTimeStep(mesh)
        if not os.path.exists(steps_file):
            assert comm.Get_size() == 1
            np.savez(steps_file, dt=dt, cfl=cfl)
        steps = np.load(steps_file)              # the same steps on any partition
        assert abs(dt / steps["dt"] - 1) < 1e-3 and abs(cfl / steps["cfl"] - 1) < 1e-3
    steps = np.load(steps_file)
    dt, cfl = float(steps["dt"]), float(steps["cfl"])

    kwargs = dict(minTime=0.0, maxTime=TMAX, dtSeismo=dt, sourceType="ricker2", sourceFreq=F0, **mesh.solver_kwargs())
    if mode in ("half", "global"):
        solver = AcousticSolver(implem_type=FTSolver.ImplemType.MAKUTU, mesh_type=FTSolver.MeshType.UNSTRUCT,
                                dt=dt / 2 if mode == "half" else dt, **kwargs)
    else:
        solver = LocalTimeStepSolver(dt=dt, cfl=cfl, **kwargs)
    solver.initialize()
    local = mode in ("lts", "weighted")
    limit = solver.timeStepLimit() / dt if mode == "lts" else np.nan
    solver.updateSourceAndReceiversFromCoords([SOURCE], RECEIVERS)
    solver.evaluateSource()
    solver.resetWaveField()
    comm.Barrier()
    start = MPI.Wtime()
    solver.runForward()
    seconds = MPI.Wtime() - start
    traces = solver.getPressureAtReceivers()

    model, n = mesh.model, mesh.model.get_number_of_nodes()
    field = to_numpy(solver.data.get_current_field(0))
    # The copies of a shared node have the same time step and the same float32 value
    is_fine_node, is_fine, support, extra = np.zeros(n, bool), np.zeros(mesh.n_elements, bool), 0, 0
    if local:
        plan = solver.plan
        is_fine_node[plan["fine_nodes"]] = True
        is_fine[plan["fine_elements"]] = True
        support = len(plan["fine_support_elements"])
        own = FTSolver.build_sem2d_local_time_step_plan(model, cfl, dt)["fine_nodes"]
        extra = is_fine_node.sum() - len(own)
    shared = mesh.shared_nodes or {}
    requests = [comm.isend((is_fine_node[s], field[s]), dest=r) for r, s in shared.items()]
    for r, s in shared.items():
        their_fine, theirs = comm.recv(source=r)
        assert np.array_equal(their_fine, is_fine_node[s]) and np.array_equal(theirs, field[s], equal_nan=True)
    MPI.Request.waitall(requests)
    xz = np.array([[model.node_coord(i, 0), model.node_coord(i, 2)] for i in range(n)])
    parts = comm.gather((mesh._corners.mean(axis=1), is_fine, np.column_stack([xz, field]), support, extra), root=0)
    if parts is not None:
        centres, is_fine, field, support, extra = zip(*parts)
        np.savez(output, traces=traces, dt=solver.dtSeismoRecorded, seconds=seconds, n_steps=solver.n_time_steps,
                 centres=np.concatenate(centres), rank=np.repeat(np.arange(len(centres)), [len(c) for c in centres]),
                 fine=np.concatenate(is_fine), field=np.concatenate(field), support=support, extra=extra, limit=limit,
                 on_gpu=kokkos.DefaultMemorySpace != kokkos.HostSpace,
                 gpu_direct=solver.boundary_comm is not None and solver.boundary_comm.gpu_direct)


if __name__ == "__main__":
    main(*sys.argv[1:])
    kokkos.finalize()

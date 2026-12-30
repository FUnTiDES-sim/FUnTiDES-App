"""
2-D acoustic shot with local time stepping (dt and dt/2) on a Gmsh mesh partitioned by METIS.

Run with ``mpirun -np N python mpi_lts_shot.py MESH.msh OUTPUT.npz MODE STEPS.npz``. MODE: ``lts``;
``weighted`` (the same, METIS gives each rank its share of the elements at dt/2); ``half`` (the whole mesh at
dt/2) or ``global`` (the whole mesh at dt). STEPS.npz holds dt and the cfl that separates
the two groups of elements; one rank computes it if the file does not exist. Used by test_mpi_metis.py.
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
from makutu.solvers import SharedNodeComm  # noqa: E402
from makutu.solvers.ReceiverNodes import ReceiverNodes  # noqa: E402
from makutu.tools.kokkosarrays import copy_to_device, from_numpy, funtides_array, to_numpy  # noqa: E402

ORDER, TMAX, F0, DT_SEISMO = 3, 0.7, 10.0, 2e-3
SOURCE = (430.0, 0.0, 560.0)                     # above the fast layer, whose top is at the depth 600 m
RECEIVERS = [(x, 0.0, z) for z in (40.0, 700.0) for x in (150.0, 330.0, 510.0, 690.0, 870.0)]


def ricker(t):
    a = (np.pi * F0 * (t - 1.5 / F0)) ** 2
    return 1e3 * (1.0 - 2.0 * a) * np.exp(-a)


def largest_eigenvalue(solver, n, apply, iterations=400):
    """Largest eigenvalue of M^-1 A by power iteration; ``apply(u, result)`` gives A u."""
    m = np.sqrt(to_numpy(solver.get_mass_matrix()))
    x = np.random.default_rng(1).standard_normal(n).astype(np.float32)
    u, au = funtides_array([n]), funtides_array([n])
    for _ in range(iterations):
        x /= np.linalg.norm(x)
        copy_to_device(u, (x / m).astype(np.float32))
        apply(u, au)
        y = to_numpy(au) / m
        value, x = float(x @ y), y.astype(np.float32)
    return value


def main(filename, output, mode, steps_file):
    comm = MPI.COMM_WORLD
    materials = {10: (1500.0, 1000.0), 11: (2500.0, 1000.0)}
    weights = None
    if mode == "weighted":
        steps = np.load(steps_file)
        weights = LocalTimeStepWeights(ORDER, materials, steps["dt"], steps["cfl"])
    mesh = GmshMesh(filename, ORDER, materials, comm=comm, weights=weights)
    model, n = mesh.model, mesh.model.get_number_of_nodes()
    solver = FTSolver.create_local_time_step_solver_2d(ORDER, FTSolver.ModelLocationType.ONELEMENTS)
    solver.compute_fe_init(model)
    exchange = SharedNodeComm(comm, mesh.shared_nodes or {})
    exchange.sync_accumulate(solver.get_mass_matrix())
    exchange.sync_accumulate(solver.get_damping_matrix(0))

    if not os.path.exists(steps_file):
        assert comm.Get_size() == 1
        spacing = FTSolver.build_sem2d_local_time_step_plan(model, 1.0, 1e-9)["estimate"]
        limit = 2.0 / np.sqrt(largest_eigenvalue(solver, n, solver.apply_stiffness))
        dt, cfl = 1.5 * limit, 0.85 * limit / spacing.min()
        solver.configure_local_time_step(dt, cfl)
        lts_limit = 2.0 / np.sqrt(largest_eigenvalue(solver, n, solver.apply_effective_stiffness))
        np.savez(steps_file, dt=dt, cfl=cfl, limit=limit, lts_limit=lts_limit)
    steps = np.load(steps_file)
    dt, cfl = float(np.float32(steps["dt"])), float(steps["cfl"])
    if mode in ("half", "global"):
        cfl = 1e6                                # no element at the half step
    if mode == "half":
        dt /= 2

    # The ranks agree on the fine nodes: a shared node is fine if it is fine on one of them
    fine = np.zeros(n, np.float32)
    fine[FTSolver.build_sem2d_local_time_step_plan(model, cfl, dt)["fine_nodes"]] = 1.0
    every = fine.copy()
    exchange.sync_accumulate(every)
    extra = np.flatnonzero((every > 0) & (fine == 0))
    solver.configure_local_time_step(dt, cfl, extra_fine_nodes=extra.tolist())
    plan = solver.get_local_time_step_plan()

    n_steps = int(np.ceil(TMAX / dt))
    every_seismo = 1 if mode != "half" else 2    # traces at the times n * dt of the local time stepping
    points = [mesh.locate(*p) for p in [SOURCE] + RECEIVERS]
    owner = np.argmax(comm.allgather([e >= 0 for e, _ in points]), axis=0)     # first rank holding the point
    mine = owner == comm.Get_rank()
    e, xi = points[0] if mine[0] else (0, None)
    term = ricker(0.5 * dt * np.arange(2 * n_steps))[None].astype(np.float32)  # samples at dt/2
    source_weights = mesh.sourceWeights(xi) if mine[0] else np.zeros((ORDER + 1) ** 2, np.float32)
    rhs = FTSolver.RhsAcoustic(from_numpy(term), from_numpy(np.array([e], np.int32)), from_numpy(source_weights[None]))
    data = FTSolver.SEMsolverDataAcoustic(FTSolver.WavefieldAcoustic(funtides_array([n]), funtides_array([n])), rhs)
    held = [j for j in range(len(RECEIVERS)) if mine[j + 1]]
    nodes = np.array([[model.global_node_index(points[j + 1][0], i, 0, k) for k in range(ORDER + 1)
                       for i in range(ORDER + 1)] for j in held], dtype=np.int64).reshape(len(held), (ORDER + 1) ** 2)
    receivers = ReceiverNodes(nodes, np.array([mesh.receiverWeights(points[j + 1][1]) for j in held],
                                              dtype=np.float32).reshape(nodes.shape))

    traces = np.zeros((n_steps // every_seismo, len(RECEIVERS)), np.float32)
    correction = funtides_array([n])
    force = solver.get_force_vector(0)
    # The fine correction is exchanged only if one of the ranks has fine nodes
    two_exchanges = comm.allreduce(len(plan["fine_nodes"])) > 0
    comm.Barrier()
    start = MPI.Wtime()
    for t in range(n_steps):
        if comm.Get_size() == 1:
            solver.compute_forces(dt, t, data)
        else:
            solver.compute_uncorrected_forces(dt, t, data)
            exchange.sync_accumulate(force)
            if two_exchanges:
                solver.compute_fine_correction(t, data, correction)
                exchange.sync_accumulate(correction)
                solver.add_fine_correction(correction)
        solver.update_solution_forward(dt, data)
        data.swap_wavefields()
        if (t + 1) % every_seismo == 0 and (t + 1) // every_seismo <= len(traces):
            traces[(t + 1) // every_seismo - 1, held] = receivers.read(data.get_current_field(0))
    seconds = MPI.Wtime() - start
    traces = comm.allreduce(traces)

    field = to_numpy(data.get_current_field(0))
    # The copies of a shared node have the same time step and the same float32 value
    is_fine_node = np.isin(np.arange(n), plan["fine_nodes"])
    requests = [comm.isend((is_fine_node[s], field[s]), dest=r) for r, s in (mesh.shared_nodes or {}).items()]
    for r, s in (mesh.shared_nodes or {}).items():
        their_fine, theirs = comm.recv(source=r)
        assert np.array_equal(their_fine, is_fine_node[s]) and np.array_equal(theirs, field[s], equal_nan=True)
    MPI.Request.waitall(requests)
    xz = np.array([[model.node_coord(i, 0), model.node_coord(i, 2)] for i in range(n)])
    is_fine = np.zeros(mesh.n_elements, bool)
    is_fine[plan["fine_elements"]] = True
    parts = comm.gather((mesh._corners.mean(axis=1), is_fine, np.column_stack([xz, field]),
                         len(plan["fine_support_elements"]), len(extra)), root=0)
    if parts is not None:
        centres, is_fine, field, support, extra = zip(*parts)
        np.savez(output, traces=traces, dt=dt * every_seismo, seconds=seconds, n_steps=n_steps,
                 centres=np.concatenate(centres), rank=np.repeat(np.arange(len(centres)), [len(c) for c in centres]),
                 fine=np.concatenate(is_fine), field=np.concatenate(field), support=support, extra=extra,
                 on_gpu=kokkos.DefaultMemorySpace != kokkos.HostSpace, gpu_direct=exchange.gpu_direct)


if __name__ == "__main__":
    main(*sys.argv[1:])
    kokkos.finalize()

"""Seismograms: only the nodes around the receivers are copied from the GPU, same values as with the whole field."""

import numpy as np
import pytest

import shots
from makutu.mesh.seismesh import plots
from makutu.solvers import AcousticSolver, ElasticSolver
from makutu.solvers import ReceiverNodes as receiver_nodes
from makutu.tools.kokkosarrays import to_numpy

DT, TMAX = 1e-3, 0.7
RECEIVERS = [[775.0 + dx, 791.3, 508.7] for dx in (-350.0, -175.0, 0.0, 175.0, 350.0)]


@pytest.mark.parametrize("nearest", [False, True], ids=["interpolated", "nearest"])
@pytest.mark.parametrize("physics", ["acoustic", "elastic"])
def test_same_seismograms_as_the_whole_field(physics, nearest, monkeypatch, figure_path):
    elastic = physics == "elastic"
    model, mesh_type = shots.build_model("struct", elastic=elastic)
    solver = (ElasticSolver if elastic else AcousticSolver)(
        model=model, mesh_type=mesh_type, **shots.solver_kwargs(DT, TMAX))
    solver.initialize()
    solver.updateSourceAndReceiversFromCoords([list(shots.SOURCE)], RECEIVERS)
    nodes, weights = solver._receiverElementNodes(solver.receiverElementIndices), np.array(solver.receiverWeights)
    if nearest:
        # Node of largest weight; the last receiver is on another rank (-1)
        nodes = np.take_along_axis(nodes, np.abs(weights).argmax(axis=1)[:, None], axis=1)
        nodes[-1] = -1
        solver.receiverElementIndices = solver.receiverWeights = None
        solver.updateSourceAndReceivers(solver.sourceElementIndices, nodes[:, 0], solver.sourceWeights)
        weights = np.ones(nodes.shape, dtype=np.float32)
        weights[-1] = 0.0

    copied = []

    def counted(view):
        values = to_numpy(view)
        copied.append(values.size)
        return values

    monkeypatch.setattr(receiver_nodes, "to_numpy", counted)
    components = 3 if elastic else 1
    expected = np.zeros((solver.n_time_steps, len(RECEIVERS), components), dtype=np.float32)
    record = solver._recordSeismogram

    def record_both(t, data):
        for c in range(components):
            field = to_numpy(data.get_current_field(c))
            expected[t, :, c] = np.sum(field[nodes] * weights, axis=1)
        record(t, data)

    monkeypatch.setattr(solver, "_recordSeismogram", record_both)
    shots.run(solver)
    if elastic:
        expected[:, :, 2] *= -1.0          # z downwards
        traces = np.stack(solver.getAllDisplacementAtReceivers(), axis=2)
    else:
        traces = solver.getPressureAtReceivers()[:, :, None]
    assert np.isfinite(expected).all() and all(np.abs(expected[..., c]).max() > 0 for c in range(components))
    if figure_path():
        plots.plot_traces(figure_path(), expected[..., -1], traces[..., -1], DT,
                          [f"récepteur {r}" for r in RECEIVERS],
                          f"{physics}, {'nœud le plus proche' if nearest else 'interpolation'}",
                          ("champ entier copié", "nœuds des récepteurs"))
    assert np.array_equal(traces, expected)
    assert len(copied) == components * solver.n_time_steps
    assert max(copied) <= len(RECEIVERS) * (1 if nearest else (shots.ORDER + 1) ** 3) < solver.n_dof

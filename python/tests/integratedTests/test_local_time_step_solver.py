"""LocalTimeStepSolver on one rank (dt and dt / 2, 2-D acoustic); on a partitioned mesh: test_mpi_metis.py."""

from types import SimpleNamespace

import numpy as np
import pytest

import pyfuntides.model as FTModel
import pyfuntides.solver as FTSolver

import shots

pytestmark = pytest.mark.skipif(
    not hasattr(FTSolver, "create_local_time_step_solver_2d") or not hasattr(FTModel, "CartesianUnstruct2DBuilder_f32_i32"),
    reason="FUnTiDES built without the 2-D local time stepping")

from makutu.forwardBackward.dataprocessing import applySourceCorrection  # noqa: E402
from makutu.mesh import CartesianMesh2D  # noqa: E402
from makutu.solvers import AcousticSolver, LocalTimeStepSolver, suggestLocalTimeStep  # noqa: E402

F0, TMAX = 10.0, 0.7
SOURCE, RECEIVERS = [410.0, 0.0, 330.0], [[x, 0.0, z] for z in (50.0, 750.0) for x in (210.0, 490.0, 770.0)]


def layers(order=3, fast=3000.0, ne=30):
    """1000 m x 1000 m, 1500 m/s; ``fast`` below the depth 600 m."""
    vp = np.full((ne, ne), 1500.0, np.float32)
    vp[int(0.6 * ne):] = fast
    return CartesianMesh2D(1000.0, 1000.0, ne, ne, order=order, vp=vp)


def make(cls, mesh, dt, tmax=TMAX, **kwargs):
    if cls is AcousticSolver:
        kwargs.update(implem_type=FTSolver.ImplemType.MAKUTU, mesh_type=FTSolver.MeshType.UNSTRUCT)
    solver = cls(dt=dt, minTime=0.0, maxTime=tmax, sourceType="ricker2", sourceFreq=F0, **kwargs,
                 **mesh.solver_kwargs())
    solver.initialize()
    solver.updateSourceAndReceiversFromCoords([SOURCE], RECEIVERS)
    solver.evaluateSource()
    return solver


def shot(solver):
    solver.resetWaveField()
    solver.runForward()
    return solver.getPressureAtReceivers().astype(np.float64)


def phaseError(dt):
    """Phase error of the leap-frog scheme at the end of the run at F0 (rad): the order of its relative error."""
    w = 2 * np.pi * F0
    return (w * dt) ** 2 / 24 * w * TMAX


def difference(a, b):
    k = min(len(a), len(b))
    assert abs(len(a) - len(b)) <= 1
    return np.linalg.norm(a[:k] - b[:k]) / np.linalg.norm(b[:k])


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_same_traces_as_the_small_step_everywhere(order, figure_path):
    """dt / 2 in the fast layer only, against AcousticSolver at dt / 2; dt everywhere is unstable."""
    mesh = layers(order, ne=120 // order)
    dt, cfl = suggestLocalTimeStep(mesh)
    solver = make(LocalTimeStepSolver, mesh, dt, cfl=cfl)
    n_fine, n_elements = len(solver.plan["fine_elements"]), mesh.model.get_number_of_elements()
    assert 0 < n_fine < 0.45 * n_elements
    assert solver.dtSource == dt / 2 and solver.sourceValue.shape == (2 * solver.n_time_steps, 1)
    p = shot(solver)
    reference = shot(make(AcousticSolver, mesh, dt / 2, dtSeismo=dt))
    with np.errstate(all="ignore"):
        unstable = shot(make(AcousticSolver, mesh, dt))
    error = difference(p, reference)
    print(f"[ local time step solver ] order {order}: dt {dt:.2e} s, {n_fine} elements of {n_elements} at dt / 2, "
          f"limit {solver.timeStepLimit() / dt:.4f} dt, relative difference with dt / 2 everywhere {error:.1e} "
          f"(phase error of the step dt {phaseError(dt):.1e})")
    if figure_path():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
        k = min(len(p), len(reference))
        t, scale = np.arange(k) * dt, np.abs(reference).max(axis=0)
        for j in range(p.shape[1]):
            ax[0].plot(t, reference[:k, j] / scale[j] + 2 * j, "k", lw=2, label="dt / 2 partout" if j == 0 else None)
            ax[0].plot(t, p[:k, j] / scale[j] + 2 * j, "r--", lw=1, label="LocalTimeStepSolver" if j == 0 else None)
        ax[0].set(title=f"ordre {order} : pression aux récepteurs", xlabel="t (s)", ylabel="récepteur (décalage 2)")
        ax[0].legend(loc="upper left")
        ax[1].semilogy(t, np.abs(p[:k] - reference[:k]).max(axis=1) / scale.max() + 1e-12, "r",
                       label="écart avec dt / 2 partout")
        with np.errstate(all="ignore"):
            grown = np.abs(unstable[:k]).max(axis=1) / scale.max()
        ax[1].semilogy(t, np.where(grown < 1e3, grown, np.nan) + 1e-12, "k:", label="amplitude avec dt partout (instable)")
        ax[1].set(title="rapporté à l'amplitude max", xlabel="t (s)", ylim=(1e-8, 1e3))
        ax[1].legend(loc="upper left")
        fig.tight_layout()
        figure_path().parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path())
        plt.close(fig)
    assert np.isfinite(p).all() and error < phaseError(dt)
    with np.errstate(all="ignore"):
        assert not np.abs(unstable).max() < 100 * np.abs(p).max()


def test_same_as_acoustic_solver_without_fine_element():
    mesh = layers()
    dt = suggestLocalTimeStep(mesh)[0] / 2
    solver = make(LocalTimeStepSolver, mesh, dt, cfl=1e6, dtSeismo=3 * dt)
    assert len(solver.plan["fine_elements"]) == 0 and solver.dtSeismoRecorded == pytest.approx(3 * dt)
    p, reference = shot(solver), shot(make(AcousticSolver, mesh, dt, dtSeismo=3 * dt))
    assert p.shape == reference.shape and difference(p, reference) < 2e-5


def test_the_time_steps_follow_the_model():
    """updateVelocityModel, then the traces of a solver built on the new model."""
    dt, cfl = suggestLocalTimeStep(layers())
    solver = make(LocalTimeStepSolver, layers(fast=1500.0), dt, cfl=cfl)
    assert len(solver.plan["fine_elements"]) == 0
    new = layers()
    solver.updateVelocityModel(new.vp.ravel())
    expected = make(LocalTimeStepSolver, new, dt, cfl=cfl)
    np.testing.assert_array_equal(solver.plan["fine_elements"], expected.plan["fine_elements"])
    assert len(expected.plan["fine_elements"]) > 0
    assert difference(shot(solver), shot(expected)) < 2e-5


def test_source_is_filtered_at_its_own_sampling():
    """filterSource and applySourceCorrection: the source is sampled at dt / 2, the duration does not change."""
    mesh = layers()
    dt, cfl = suggestLocalTimeStep(mesh)
    local, small = make(LocalTimeStepSolver, mesh, dt, cfl=cfl), make(AcousticSolver, mesh, dt / 2, dtSeismo=dt)
    n_steps = local.n_time_steps
    correction = np.array([0.0, 200.0]), np.array([1.0, 0.0], complex)                # frequencies, c(f)
    for solver in (local, small):
        solver.filterSource(12.0)
        applySourceCorrection(solver, correction)
    assert local.n_time_steps == n_steps
    k = min(len(local.sourceValue), len(small.sourceValue))
    peak = np.abs(small.sourceValue).max()
    np.testing.assert_allclose(local.sourceValue[:k], small.sourceValue[:k], atol=1e-2 * peak)
    assert difference(shot(local), shot(small)) < phaseError(dt)


def test_unsuitable_settings():
    mesh = layers()
    dt, cfl = suggestLocalTimeStep(mesh)
    kwargs = dict(cfl=cfl, dt=dt, maxTime=0.1, sourceType="ricker2", sourceFreq=F0)
    with pytest.raises(ValueError, match="sponge"):
        LocalTimeStepSolver(sponge_size=[100.0, 0.0, 100.0], **kwargs, **mesh.solver_kwargs())
    with pytest.raises(ValueError, match="solver_setup"):
        LocalTimeStepSolver(solver_setup=lambda solver: None, **kwargs, **mesh.solver_kwargs())
    box, _ = shots.build_model("unstruct")
    with pytest.raises(ValueError, match="2-D"):
        LocalTimeStepSolver(model=box, order=shots.ORDER, **kwargs)
    with pytest.raises(ValueError, match="2-D"):
        suggestLocalTimeStep(SimpleNamespace(dim=3, order=shots.ORDER, model=box))
    with pytest.raises(ValueError, match="factor"):
        suggestLocalTimeStep(mesh, 1.9)
    with pytest.raises(ValueError):                       # dt / 2 is too large for the fast layer
        make(LocalTimeStepSolver, mesh, 1.3 * dt, cfl=cfl)
    solver = make(LocalTimeStepSolver, mesh, dt, cfl=cfl, tmax=0.1)
    with pytest.raises(NotImplementedError):
        solver.computeGradient()
    # Too few elements at dt / 2: the limit tells it
    assert solver.timeStepLimit() > dt > make(LocalTimeStepSolver, mesh, dt, cfl=1e6).timeStepLimit()

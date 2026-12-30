import numpy as np

import kokkos
import pyfuntides.solver as FTSolver

from .AcousticSolver import AcousticSolver
from .SharedNodeComm import SharedNodeComm
from ..tools.kokkosarrays import copy_to_device, funtides_array, to_numpy


def _largestEigenvalue(solver, n, apply, exchange=None, iterations=400):
    """
    Largest eigenvalue of M^-1 A by power iteration (slightly underestimated). ``apply(u)`` returns the view
    of A u, already summed over the ranks. Collective on a distributed mesh.
    """
    def total(value):
        return value if exchange is None else exchange.comm.allreduce(value)

    m = np.sqrt(to_numpy(solver.get_mass_matrix()))
    copies = np.ones(n, np.float32)                  # number of ranks holding each node
    x = np.random.default_rng(1).standard_normal(n).astype(np.float32)
    if exchange is not None:
        exchange.sync_accumulate(copies)
        exchange.sync_accumulate(x)                  # the same value on every rank
    u, value = funtides_array([n]), 0.0
    for _ in range(iterations):
        x = x / np.sqrt(total(float(np.sum(x.astype(float) ** 2 / copies))))
        copy_to_device(u, (x / m).astype(np.float32))
        y = to_numpy(apply(u)) / m
        value, x = total(float(np.sum(x.astype(float) * y / copies))), y
    return value


def suggestLocalTimeStep(mesh, factor=1.5):
    """
    Time step and ``cfl`` for :class:`LocalTimeStepSolver` on a 2-D mesh.

    The stability limit of a uniform time step is computed on the assembled operator; dt is ``factor`` times
    this limit. Collective on a distributed mesh, whose partition does not need to be balanced: the result
    then gives the weights of a balanced one (:class:`makutu.mesh.LocalTimeStepWeights`).

    Parameters
    ----------
        mesh : GmshMesh or CartesianMesh2D
            2-D mesh
        factor : float
            In ]1, 1.7]: the elements at dt / 2 keep a margin of 15 %. The larger it is, the more
            elements advance at dt / 2 and the larger the error of the time scheme

    Returns
    -------
        (dt, cfl)
    """
    if mesh.dim != 2:
        raise ValueError("the local time stepping is 2-D")
    if not 1.0 < factor <= 1.7:
        raise ValueError(f"suggestLocalTimeStep: factor must be in ]1, 1.7], not {factor}")
    solver = FTSolver.create_local_time_step_solver_2d(mesh.order, FTSolver.ModelLocationType.ONELEMENTS)
    solver.compute_fe_init(mesh.model)
    shared_nodes = getattr(mesh, "shared_nodes", None)
    exchange = None if shared_nodes is None else SharedNodeComm(mesh.comm, shared_nodes)
    n = mesh.model.get_number_of_nodes()
    result = funtides_array([n])
    if exchange is not None:
        exchange.sync_accumulate(solver.get_mass_matrix())

    def stiffness(u):
        solver.apply_stiffness(u, result)
        if exchange is not None:
            exchange.sync_accumulate(result)
        return result

    limit = 2.0 / np.sqrt(_largestEigenvalue(solver, n, stiffness, exchange))
    # With cfl = 1, the estimate of an element is (smallest distance between GLL nodes) / vp
    smallest = float(FTSolver.build_sem2d_local_time_step_plan(mesh.model, 1.0, 1e-12)["estimate"].min())
    if exchange is not None:
        smallest = min(mesh.comm.allgather(smallest))
    return factor * limit, 0.85 * limit / smallest


class LocalTimeStepSolver(AcousticSolver):
    """
    2-D acoustic solver with two time steps: dt, and dt / 2 on the elements that need it.

    Same use as :class:`AcousticSolver`; ``execute`` advances the whole mesh by dt. On a mesh partitioned by
    METIS the nodes shared by the ranks are summed twice per step, after the forces and after the correction
    of the elements at dt / 2::

        dt, cfl = suggestLocalTimeStep(mesh)
        solver = LocalTimeStepSolver(dt=dt, cfl=cfl, maxTime=tmax, sourceType="ricker2", sourceFreq=f0,
                                     **mesh.solver_kwargs())

    The source is sampled at dt / 2 (``sourceValue``, ``dtSource``) and is zero before the first sample; the
    receivers are read at the steps dt. No sponge layers, no gradient.

    Parameters
    ----------
        cfl : float
            An element advances at dt / 2 if cfl * (smallest distance between GLL nodes) / vp < dt. An error
            is raised if dt / 2 is too large for an element
        nu : float
            Stabilization of the scheme, in [0, 0.5]
        kwargs : passed to AcousticSolver; ``dt`` is the large time step
    """

    sourceSamplesPerStep = 2

    def __init__(self, cfl, nu=0.01, **kwargs):
        kwargs.setdefault("implem_type", FTSolver.ImplemType.MAKUTU)
        kwargs.setdefault("mesh_type", FTSolver.MeshType.UNSTRUCT)
        super().__init__(**kwargs)
        if self.dim != 2:
            raise ValueError("the local time stepping is 2-D")
        if any(s > 0 for s in self.sponge_size):
            raise ValueError("the local time stepping has no sponge layers")
        if self.solver_setup is not None:
            raise ValueError("the local time stepping does not take a solver_setup (mortar blocks)")
        self.cfl = cfl
        self.nu = nu
        self._kk_correction = None

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def _createSolver(self):
        return FTSolver.create_local_time_step_solver_2d(self.order, self.model_location)

    def initialize(self):
        """See :meth:`WaveSolver.initialize`; also chooses the time step of each element."""
        super().initialize()
        self._configure()

    def reinitSolver(self):
        """See :meth:`Solver.reinitSolver`; the time step of the elements follows the model."""
        super().reinitSolver()
        self._configure()

    def _configure(self):
        """Time step of each element. The ranks agree: a shared node is fine if it is fine on one of them."""
        extra = []
        if self.boundary_comm is not None:
            from ..mesh.partfiles import _together

            def fine_nodes():
                return FTSolver.build_sem2d_local_time_step_plan(self.model, self.cfl, self.dt)["fine_nodes"]

            fine = np.zeros(self.n_dof, np.float32)
            fine[_together(self.comm, fine_nodes)] = 1.0
            every = fine.copy()
            self.boundary_comm.sync_accumulate(every)
            extra = np.flatnonzero((every > 0) & (fine == 0)).tolist()
        self.solver.configure_local_time_step(self.dt, self.cfl, self.nu, extra)
        self._kk_correction = funtides_array([self.n_dof])
        n_fine = len(self.plan["fine_nodes"])
        self._corrected = n_fine > 0 if self.boundary_comm is None else self.comm.allreduce(n_fine) > 0

    @property
    def plan(self):
        """Time step of the elements and of the nodes of this rank: dict of arrays (``fine_elements``, ...)."""
        return self.solver.get_local_time_step_plan()

    def timeStepLimit(self):
        """
        Stability limit of the scheme as configured [s], by power iteration (slightly overestimated). The run
        is unstable if dt is larger: ``cfl`` leaves then too many elements at dt. By construction of the
        scheme, the limit stays just above dt otherwise (0.3 % with nu = 0.01). Collective.
        """
        u = funtides_array([self.n_dof])
        rhs = FTSolver.RhsAcoustic(funtides_array([0, 0]), funtides_array([0], kokkos.int32), funtides_array([0, 0]))
        data = FTSolver.SEMsolverDataAcoustic(FTSolver.WavefieldAcoustic(u, funtides_array([self.n_dof])), rhs)
        force = self.solver.get_force_vector(0)

        def effective_stiffness(field):
            self.solver.apply_stiffness(field, force)
            self._correctForces(0, data)
            return force

        return 2.0 / np.sqrt(_largestEigenvalue(self.solver, self.n_dof, effective_stiffness, self.boundary_comm))

    # ------------------------------------------------------------------
    # Time step
    # ------------------------------------------------------------------

    def _correctForces(self, time_sample, data):
        """Sum of the forces over the ranks, then correction of the elements at dt / 2, summed too."""
        exchange = self.boundary_comm
        if exchange is not None:
            exchange.sync_accumulate(self.solver.get_force_vector(0))
        if self._corrected:
            self.solver.compute_fine_correction(time_sample, data, self._kk_correction)
            if exchange is not None:
                exchange.sync_accumulate(self._kk_correction)
            self.solver.add_fine_correction(self._kk_correction)

    def execute(self, time_sample):
        """One step dt of the whole mesh, see :meth:`WaveSolver.execute`."""
        if self.boundary_comm is None:
            self.solver.compute_one_step(self.dt, time_sample, self.data)
        else:
            self.solver.compute_uncorrected_forces(self.dt, time_sample, self.data)
            self._correctForces(time_sample, self.data)
            self.solver.update_solution_forward(self.dt, self.data)
        self._recordSeismogram(time_sample, self.data)
        self.data.swap_wavefields()

    def computeGradient(self, *args, **kwargs):
        raise NotImplementedError("no gradient with the local time stepping")

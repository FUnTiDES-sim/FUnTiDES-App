"""
Partition of an unstructured mesh over the MPI ranks with METIS.

METIS is the one built in Gmsh (``gmsh`` Python module): it splits the graph of the elements
(edges between elements sharing a side) into parts of equal size with a small interface. The
parts have any shape, in (x, z) and in (x, y, z), and any number of neighbours.

Gmsh gives the same weight to all the elements. With weights, the METIS library itself is called
(``libmetis.so``: Ubuntu package ``libmetis5``, or the path in ``MAKUTU_METIS_LIBRARY``).
"""

import ctypes
import ctypes.util
import os
from dataclasses import dataclass

import numpy as np

_GMSH_Q4, _GMSH_HEX8 = 3, 5
# Sides of the elements, Gmsh numbering of the vertices
_SIDES = {4: np.array([[0, 1], [1, 2], [2, 3], [3, 0]]),
          8: np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [3, 2, 6, 7], [0, 3, 7, 4]])}


@dataclass(frozen=True)
class LocalTimeStepWeights:
    """
    Weights of the elements of a 2-D mesh for the two-level local time stepping of FUnTiDES.

    A time step has two computations, each followed by an exchange: the forces on all the elements, then
    the correction on the elements at dt / 2 and those that touch them. Each one is a constraint of METIS:
    every rank gets its share of both.

    Parameters
    ----------
        order : int
            Polynomial order of the SEM
        vp : dict
            ``{physical_tag: vp}``, or the materials ``{physical_tag: (vp, rho)}``
        dt, cfl : float
            As in ``configure_local_time_step``: an element is at dt / 2 if cfl * (smallest distance between
            GLL nodes) / vp < dt
    """

    order: int
    vp: dict
    dt: float
    cfl: float

    def __post_init__(self):
        vp = {int(t): float(np.ravel(v)[0]) for t, v in sorted(self.vp.items())}
        for name, value in (("vp", vp), ("dt", float(np.float32(self.dt))), ("cfl", float(np.float32(self.cfl)))):
            object.__setattr__(self, name, value)

    def fineElements(self, xz, material):
        """Elements at dt / 2, from their vertices (n_elem, 4, 2) and their physical tag: same as in FUnTiDES."""
        from .gmshmesh import _gll
        unknown = set(np.unique(material).tolist()) - set(self.vp)
        if unknown:
            raise ValueError(f"LocalTimeStepWeights: no velocity for the physical tags {sorted(unknown)}")
        g = 0.5 * (_gll(self.order) + 1.0)
        a, b = np.meshgrid(g, g)
        nodes = np.einsum("kiv,evd->ekid",
                          np.stack([(1 - a) * (1 - b), a * (1 - b), a * b, (1 - a) * b], axis=-1), xz)
        spacing = np.minimum(*[np.linalg.norm(np.diff(nodes, axis=d), axis=-1).min(axis=(1, 2)) for d in (1, 2)])
        vp = np.array([self.vp[t] for t in material.tolist()])
        return self.dt > self.cfl * spacing / vp * (1.0 + 8.0 * np.finfo(np.float32).eps)

    def __call__(self, corners, coordinates, material):
        """
        Weights (n_elem, 2) from the vertices of the elements (index in ``coordinates``, Gmsh numbering), the
        coordinates (n_vertices, 3) and the physical tag of the elements.
        """
        if corners.shape[1] != 4:
            raise ValueError("LocalTimeStepWeights: the local time stepping is 2-D")
        fine = self.fineElements(coordinates[corners][:, :, [0, 2]], np.asarray(material))
        touched = np.zeros(len(coordinates), bool)
        touched[corners[fine]] = True
        return np.column_stack([np.ones(len(corners), np.int64), touched[corners].any(axis=1)])


def _libmetis():
    """(METIS library, its integer type)."""
    path = os.environ.get("MAKUTU_METIS_LIBRARY")
    for name in [path] if path else [ctypes.util.find_library("metis"), "libmetis.so.5", "libmetis.so"]:
        try:
            lib = ctypes.CDLL(name) if name else None
        except OSError:
            lib = None
        if lib is not None and hasattr(lib, "METIS_PartGraphRecursive"):
            # METIS is built with 32 or 64 bit integers: it writes its 40 options in one or the other
            options = np.zeros(40, np.int64)
            lib.METIS_SetDefaultOptions(options.ctypes.data_as(ctypes.c_void_p))
            return lib, np.int64 if options[-1] == -1 else np.int32
    raise RuntimeError(f"METIS library not found{f' ({path})' if path else ''}: weights need libmetis (Ubuntu package "
                       "libmetis5), or its path in MAKUTU_METIS_LIBRARY")


def elementGraph(corners):
    """Graph of the elements that share a side: (offsets, neighbours), the neighbours of e being
    ``neighbours[offsets[e]:offsets[e + 1]]``."""
    ne, nv = corners.shape
    sides = _SIDES[nv]
    rows = np.sort(corners[:, sides].reshape(ne * len(sides), -1), axis=1)
    order = np.lexsort(rows.T)
    twice = np.flatnonzero((rows[order[1:]] == rows[order[:-1]]).all(axis=1))
    i, j = order[twice] // len(sides), order[twice + 1] // len(sides)
    source, target = np.concatenate([i, j]), np.concatenate([j, i])
    by_source = np.argsort(source, kind="stable")
    return np.concatenate([[0], np.cumsum(np.bincount(source, minlength=ne))]), target[by_source]


def _weightedPartition(corners, nparts, weights):
    """METIS with one or several weights per element, each of them balanced over the parts."""
    ne = len(corners)
    weights = np.asarray(weights)
    if weights.ndim == 1:
        weights = weights[:, None]
    if weights.ndim != 2 or len(weights) != ne:
        raise ValueError(f"metisPartition: weights of shape ({ne},) or ({ne}, n) expected, not {weights.shape}")
    if np.any(weights < 0) or np.any(weights != np.round(weights)):
        raise ValueError("metisPartition: the weights must be integers >= 0")
    weights = weights[:, weights.any(axis=0)]                    # nothing to balance in a null column
    if weights.shape[1] == 0:
        raise ValueError("metisPartition: all the weights are zero")
    lib, integer = _libmetis()
    if weights.sum(axis=0).max() > np.iinfo(integer).max:
        raise ValueError("metisPartition: weights too large for this METIS library")
    arrays = [np.ascontiguousarray(a, dtype=integer) for a in (*elementGraph(corners), weights)]
    part, cut = np.zeros(ne, integer), np.zeros(1, integer)

    def pointer(a):
        return a.ctypes.data_as(ctypes.c_void_p)

    sizes = [np.array([n], integer) for n in (ne, weights.shape[1], nparts)]
    status = lib.METIS_PartGraphRecursive(pointer(sizes[0]), pointer(sizes[1]), *map(pointer, arrays), None, None,
                                          pointer(sizes[2]), None, None, None, pointer(cut), pointer(part))
    if status != 1:                                              # METIS_OK
        raise RuntimeError(f"metisPartition: METIS error {status}")
    return part.astype(np.int32)


def metisPartition(corners, nparts, weights=None):
    """
    Part of each element, computed by METIS.

    Parameters
    ----------
        corners : np.ndarray of int, shape (n_elem, 4) or (n_elem, 8)
            Vertices of the quadrilaterals or hexahedra, Gmsh numbering
            (``pyfuntides.model.corner_nodes``)
        nparts : int
        weights : np.ndarray of int, shape (n_elem,) or (n_elem, n), optional
            Weights of the elements; each column is balanced over the parts. Default: same number of
            elements in each part. Needs the METIS library (see the module)

    Returns
    -------
        np.ndarray of int32, shape (n_elem,), values in [0, nparts)
    """
    corners = np.asarray(corners)
    ne, nv = corners.shape
    if nv not in (4, 8):
        raise ValueError("metisPartition: quadrilaterals (4 vertices) or hexahedra (8) expected")
    if not 1 <= nparts <= ne:
        raise ValueError(f"metisPartition: {nparts} parts for {ne} elements")
    if nparts == 1:
        return np.zeros(ne, np.int32)
    if weights is not None:
        part = _weightedPartition(corners, nparts, weights)
        _checkParts(part, nparts)
        return part

    from .gmshmesh import _gmsh
    gmsh = _gmsh()
    dim = 2 if nv == 4 else 3
    vertices, cells = np.unique(corners, return_inverse=True)
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize(["gmsh", "-nopopup"], interruptible=False)
    previous = None if own else gmsh.model.getCurrent()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("makutu_partition")
        entity = gmsh.model.addDiscreteEntity(dim)
        # Only the connectivity matters to METIS: the coordinates are left at zero
        gmsh.model.mesh.addNodes(dim, entity, np.arange(1, vertices.size + 1), np.zeros(3 * vertices.size))
        gmsh.model.mesh.addElementsByType(entity, _GMSH_Q4 if dim == 2 else _GMSH_HEX8,
                                          np.arange(1, ne + 1), cells.ravel() + 1)
        gmsh.option.setNumber("Mesh.PartitionCreateTopology", 0)
        gmsh.model.mesh.partition(nparts)
        part = np.full(ne, -1, np.int32)
        for d, tag in gmsh.model.getEntities(dim):
            owner = gmsh.model.getPartitions(d, tag)
            for tags in gmsh.model.mesh.getElements(d, tag)[1]:
                if len(tags):
                    part[np.asarray(tags, dtype=np.int64) - 1] = owner[0] - 1
        gmsh.model.remove()
        if previous is not None:
            gmsh.model.setCurrent(previous)
    finally:
        if own:
            gmsh.finalize()
    _checkParts(part, nparts)
    return part


def _checkParts(part, nparts):
    if part.min() < 0 or np.bincount(part, minlength=nparts).min() == 0:
        raise RuntimeError(f"metisPartition: METIS left an empty part ({nparts} parts, {part.size} elements)")


def partitionData(data, comm, element_rank=None):
    """
    Local mesh of this rank.

    Parameters
    ----------
        data : pyfuntides ModelUnstructData_f32_i32
            Whole mesh, the same on every rank
        comm : mpi4py communicator
        element_rank : array of int, optional
            Rank of each element. Default: METIS, computed by rank 0

    Returns
    -------
        (pyfuntides MeshPartition_f32_i32, np.ndarray): local mesh with its shared nodes, and
        the rank of each element of the whole mesh
    """
    import pyfuntides.model as FTModel
    if not hasattr(FTModel, "extract_partition"):
        raise RuntimeError("this FUnTiDES has no extract_partition: rebuild and install it")
    rank, size = comm.Get_rank(), comm.Get_size()
    error = None
    if rank == 0 and element_rank is None:
        try:
            element_rank = metisPartition(FTModel.corner_nodes(data), size)
        except Exception as e:                       # raised on every rank, not a deadlock
            error = e
    error = comm.bcast(error, root=0)
    if error is not None:
        raise error
    element_rank = np.asarray(comm.bcast(element_rank, root=0), dtype=np.int32)
    return FTModel.extract_partition(data, element_rank, rank, size), element_rank

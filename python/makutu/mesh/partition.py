"""
Partition of an unstructured mesh over the MPI ranks with METIS.

METIS is the one built in Gmsh (``gmsh`` Python module): it splits the graph of the elements
(edges between elements sharing a side) into parts of equal size with a small interface. The
parts have any shape, in (x, z) and in (x, y, z), and any number of neighbours.
"""

import numpy as np

_GMSH_Q4, _GMSH_HEX8 = 3, 5


def metisPartition(corners, nparts):
    """
    Part of each element, computed by METIS.

    Parameters
    ----------
        corners : np.ndarray of int, shape (n_elem, 4) or (n_elem, 8)
            Vertices of the quadrilaterals or hexahedra, Gmsh numbering
            (``pyfuntides.model.corner_nodes``)
        nparts : int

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
    if part.min() < 0 or np.bincount(part, minlength=nparts).min() == 0:
        raise RuntimeError(f"metisPartition: METIS left an empty part ({nparts} parts, {ne} elements)")
    return part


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

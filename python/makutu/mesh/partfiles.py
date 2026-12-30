"""
Gmsh mesh split into one file per MPI rank, so that no rank builds the whole mesh.

:func:`writePartition` reads the vertices and the elements of the mesh (not the GLL nodes, which take
nearly all the memory), calls METIS and writes ``part_00000.msh``, ``part_00001.msh``, ... It is run once,
before the computation or by rank 0. Each rank then reads its own file only.

A part file is a MSH 2.2 mesh with the vertex and element tags of the whole mesh. The faces (edges in
2-D) between two parts have their own physical tag: they are not boundaries of the domain.
"""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .partition import metisPartition

INTERFACE = "partition_interface"
_LINE2, _Q4, _HEX8, _POINT = 1, 3, 5, 15
# Corner position of the vertices, Gmsh numbering, and vertices of each face (of each edge in 2-D)
_CORNERS = {2: np.array([[0, 0], [1, 0], [1, 1], [0, 1]]),
            3: np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])}
_FACES = {2: np.array([[0, 1], [1, 2], [2, 3], [3, 0]]),
          3: np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [3, 2, 6, 7], [0, 3, 7, 4]])}


@dataclass
class Part:
    """Part of a mesh held by a rank."""

    rank: int
    size: int
    elements: np.ndarray        #: index in the file of the local elements
    shared_nodes: dict          #: {neighbour rank: local index of the shared nodes}, same order on both ranks
    element_rank: np.ndarray    #: rank of each element of the whole mesh
    interface_elements: np.ndarray   #: local elements holding a shared node, increasing


def partitionDirectory(filename, nparts, weights=None):
    """Default directory of the part files: ``mesh_np4`` next to ``mesh.msh``, ``mesh_np4_weighted`` with weights."""
    filename = Path(filename)
    return filename.with_name(f"{filename.stem}_np{nparts}{'' if weights is None else '_weighted'}")


def _signature(filename, nparts, element_rank, weights=None):
    st = Path(filename).stat()
    owner = "metis" if element_rank is None else hashlib.sha1(np.asarray(element_rank, np.int32).tobytes()).hexdigest()
    if weights is not None:
        if element_rank is not None:
            raise ValueError("give element_rank or weights, not both: the weights are for METIS")
        owner = "metis " + (repr(weights) if callable(weights) else
                            hashlib.sha1(np.asarray(weights, np.int64).tobytes()).hexdigest())
    return dict(version=1, size=st.st_size, mtime_ns=st.st_mtime_ns, nparts=int(nparts), owner=owner)


def isPartitioned(filename, nparts, directory=None, element_rank=None, weights=None):
    """
    True if the directory holds the parts of this version of the mesh file: same size, same date.

    A copy may cut the date of the mesh to the second (tar, some file systems): the parts are still valid.
    """
    info = Path(directory or partitionDirectory(filename, nparts, weights)) / "partition.json"
    if not info.exists():
        return False
    found = json.loads(info.read_text())
    expected = _signature(filename, nparts, element_rank, weights)
    date, written = expected.pop("mtime_ns"), found.get("mtime_ns", -1)
    return (any(date == written - written % unit for unit in (1, 10**3, 10**6, 10**9))
            and all(found.get(k) == v for k, v in expected.items()))


def _readMsh22(filename):
    """Vertices, elements and boundary faces of a Q4 or Hex8 mesh in MSH 2.2 ASCII, in the order of the file."""
    text = Path(filename).read_bytes()

    def section(name):
        start = text.find(b"$" + name)
        if start < 0:
            raise ValueError(f"{filename}: no ${name.decode()} section")
        return text[text.index(b"\n", start) + 1:text.index(b"$End" + name, start)]

    table = np.fromstring(section(b"Nodes"), sep=" ")[1:].reshape(-1, 4)
    table = table[np.argsort(table[:, 0])]
    rows = {}                                                        # (type, number of tags): lines
    for line in section(b"Elements").splitlines()[1:]:
        if line.strip():
            rows.setdefault(tuple(map(int, line.split(None, 3)[1:3])), []).append(line)
    dim = 3 if any(kind == _HEX8 for kind, _ in rows) else 2

    def cells(kind, nv):
        ids, nodes, physical = [np.empty(0, np.int64)], [np.empty((0, nv), np.int64)], [np.empty(0, np.int64)]
        for (k, ntags), lines in rows.items():
            if k == kind:
                values = np.fromstring(b" ".join(lines), sep=" ", dtype=np.int64).reshape(len(lines), 3 + ntags + nv)
                ids.append(values[:, 0])
                physical.append(values[:, 3] if ntags else np.zeros(len(lines), np.int64))
                nodes.append(values[:, 3 + ntags:])
        return np.concatenate(ids), np.concatenate(nodes), np.concatenate(physical)

    allowed = {_LINE2, _Q4, _POINT} | ({_HEX8} if dim == 3 else set())
    if not {kind for kind, _ in rows} <= allowed:
        raise ValueError(f"{filename}: only linear Q4 (2-D) or Hex8 (3-D) meshes can be partitioned")
    elements = cells(_HEX8 if dim == 3 else _Q4, 2 ** dim)
    faces = cells(_Q4 if dim == 3 else _LINE2, 2 ** (dim - 1))
    if not len(elements[0]):
        raise ValueError(f"{filename}: no quadrilateral nor hexahedron")
    tags, xyz = table[:, 0].astype(np.int64), table[:, 1:]
    if dim == 2:                                                     # orientation chosen by the FUnTiDES reader
        corners = elements[1]
        x, _, z = np.moveaxis(xyz[np.searchsorted(tags, corners)], 2, 0)
        area = (x * np.roll(z, -1, axis=1) - np.roll(x, -1, axis=1) * z).sum(axis=1)
        corners[area < 0] = corners[area < 0][:, [0, 3, 2, 1]]
    return dim, tags, xyz, elements, faces


def _uniqueRows(rows):
    """(first index, inverse, count) of the distinct rows of an integer array."""
    order = np.lexsort(rows.T[::-1])
    new = np.r_[True, np.any(np.diff(rows[order], axis=0) != 0, axis=1)] if len(rows) else np.empty(0, bool)
    group = np.cumsum(new) - 1
    inverse = np.empty(len(rows), np.int64)
    inverse[order] = group
    return order[new], inverse, np.bincount(group, minlength=int(new.sum()))


def writePartition(filename, nparts, directory=None, element_rank=None, weights=None):
    """
    Split a Gmsh mesh into ``nparts`` files, one per rank. Returns their directory.

    Parameters
    ----------
        filename : str or Path
            Q4 (2-D, (x, z) plane) or Hex8 (3-D) mesh; another format than MSH 2.2 ASCII is converted first
        nparts : int
        directory : str or Path, optional
            Default: ``mesh_npN`` next to the mesh (``mesh_npN_weighted`` with weights)
        element_rank : array of int, optional
            Rank of each element, in the order of the file, instead of METIS
        weights : LocalTimeStepWeights or array of int, optional
            Weights of the elements for METIS (:func:`makutu.mesh.metisPartition`), in the order of the file
    """
    directory = Path(directory or partitionDirectory(filename, nparts, weights))
    signature = _signature(filename, nparts, element_rank, weights)
    from .gmshmesh import convertToMsh22, mshVersion, physicalNames
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(filename)
        if mshVersion(path) != (2.2, False):
            path = Path(tmp) / "mesh22.msh"
            convertToMsh22(filename, path)
        dim, tags, xyz, (ids, corners, material), (_, faces, face_tag) = _readMsh22(path)
        names = {k: name for k, name in physicalNames(path).items() if k[0] in (dim - 1, dim)}
    if callable(weights):
        weights = weights(np.searchsorted(tags, corners), xyz, material)
    owner = (metisPartition(corners, nparts, weights) if element_rank is None
             else np.asarray(element_rank, np.int32))
    if owner.shape != ids.shape or owner.min() < 0 or owner.max() >= nparts:
        raise ValueError(f"writePartition: element_rank must give a rank in [0, {nparts}) to each of the {len(ids)} elements")
    if np.bincount(owner, minlength=nparts).min() == 0:
        raise ValueError("writePartition: a rank has no element")

    # Faces of the elements: the same face in two parts is an interface
    nf = len(_FACES[dim])
    sides = np.sort(corners[:, _FACES[dim]].reshape(len(ids) * nf, -1), axis=1)
    first, group, count = _uniqueRows(np.concatenate([sides, np.sort(faces, axis=1)]))
    n_sides = len(sides)
    side_owner = np.repeat(owner, nf)
    lowest, highest = np.full(len(first), nparts), np.full(len(first), -1)
    np.minimum.at(lowest, group[:n_sides], side_owner)
    np.maximum.at(highest, group[:n_sides], side_owner)
    interface = lowest[group[:n_sides]] < highest[group[:n_sides]]
    # Two parts may also touch by an edge or a vertex only: their common nodes are looked for on every
    # face with a vertex held by several ranks
    vertex, which = np.unique(corners, return_inverse=True)
    pairs = np.unique(which.ravel().astype(np.int64) * nparts + np.repeat(owner, corners.shape[1]))
    several = np.bincount(pairs // nparts, minlength=len(vertex)) > 1
    touching = several[which.reshape(corners.shape)][:, _FACES[dim]].any(axis=2).ravel()
    face_group = group[n_sides:]
    if np.any(highest[face_group] < 0):
        raise ValueError(f"{filename}: a boundary face is not the face of an element")
    face_owner = lowest[face_group]

    tag = int(max(material.max(), face_tag.max() if len(face_tag) else 0, *[t for _, t in names] or [0])) + 1
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "partition.json").unlink(missing_ok=True)       # written last: marks a complete set
    kinds = (_LINE2, _Q4) if dim == 2 else (_Q4, _HEX8)
    flat = corners[:, _FACES[dim]].reshape(n_sides, -1)
    for r in range(nparts):
        mine = owner == r
        cut = interface & (side_owner == r)
        vertices = np.unique(corners[mine])
        with open(directory / f"part_{r:05d}.msh", "w") as f:
            f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n%d\n" % (len(names) + 1))
            for (d, t), name in names.items():
                f.write(f'{d} {t} "{name}"\n')
            f.write(f'{dim - 1} {tag} "{INTERFACE}"\n$EndPhysicalNames\n$Nodes\n{len(vertices)}\n')
            table = np.empty(len(vertices), dtype=[("n", np.int64), ("x", float), ("y", float), ("z", float)])
            table["n"] = vertices
            for a, c in zip("xyz", xyz[np.searchsorted(tags, vertices)].T):
                table[a] = c
            np.savetxt(f, table, fmt="%d %.17g %.17g %.17g")
            on = face_owner == r
            n_faces = int(on.sum() + cut.sum())
            f.write(f"$EndNodes\n$Elements\n{n_faces + int(mine.sum())}\n")
            top = int(ids.max())                                 # face tags above those of the elements
            face_rows = np.concatenate([np.column_stack([face_tag[on], face_tag[on], faces[on]]),
                                        np.column_stack([np.full((int(cut.sum()), 2), tag), flat[cut]])])
            np.savetxt(f, np.column_stack([top + 1 + np.arange(n_faces), np.full(n_faces, kinds[0]),
                                           np.full(n_faces, 2), face_rows]), fmt="%d")
            np.savetxt(f, np.column_stack([ids[mine], np.full(int(mine.sum()), kinds[1]), np.full(int(mine.sum()), 2),
                                           material[mine], material[mine], corners[mine]]), fmt="%d")
            f.write("$EndElements\n")
        # What the rank needs to find its shared nodes: the faces that touch another part and their vertex tags
        local = np.cumsum(mine) - 1
        element, side = np.divmod(np.flatnonzero(touching & (side_owner == r)), nf)
        np.savez(directory / f"part_{r:05d}.npz", elements=np.flatnonzero(mine), interface_element=local[element],
                 interface_side=side, interface_corners=corners[element],
                 shared_vertices=vertices[several[np.searchsorted(vertex, vertices)]])
    np.save(directory / "element_rank.npy", owner)
    tmp = directory / "partition.json.tmp"
    tmp.write_text(json.dumps(dict(signature, dim=dim, n_elements=len(ids),
                                   elements_per_rank=np.bincount(owner, minlength=nparts).tolist())))
    os.replace(tmp, directory / "partition.json")
    return directory


def interfaceNodes(part, connectivity, order, dim):
    """
    GLL nodes of a part that may be shared with another one: (local index, key), sorted by key.

    The key of a node is made of the tags of the vertices it depends on and of its integer weights on
    them (those of the FUnTiDES reader): it is the same on every rank, whatever the orientation of the
    elements, and no coordinate is compared.
    """
    corner = _CORNERS[dim]
    lattice = np.stack(np.meshgrid(*[np.arange(order + 1)] * dim, indexing="ij"), axis=-1)
    lattice = lattice.transpose(*range(dim - 1, -1, -1), dim).reshape(-1, dim)       # i fastest
    weight = np.prod(np.where(corner[None] == 1, lattice[:, None], order - lattice[:, None]), axis=2)
    nodes, keys = [np.empty(0, np.int64)], [np.empty((0, 2 ** dim), np.int64)]
    for s, face in enumerate(_FACES[dim]):
        on = part["interface_side"] == s
        if not on.any():
            continue
        others = np.setdiff1d(np.arange(2 ** dim), face)
        points = np.flatnonzero((weight[:, others] == 0).all(axis=1))
        w = weight[points][:, face]                                                  # (n_pts, n_v)
        tags = part["interface_corners"][on][:, face]                                # (n_faces, n_v)
        t = np.where(w[None] > 0, tags[:, None], 0)
        w = np.broadcast_to(w[None], t.shape)
        rank = np.argsort(t, axis=2)
        key = np.concatenate([np.take_along_axis(t, rank, 2), np.take_along_axis(w, rank, 2)], axis=2)
        keys.append(key.reshape(-1, 2 ** dim))
        nodes.append(connectivity[part["interface_element"][on]][:, points].ravel())
    nodes, keys = np.concatenate(nodes), np.concatenate(keys)
    # A shared node depends on shared vertices only
    tags = keys[:, :2 ** (dim - 1)]
    on = ((tags == 0) | np.isin(tags, part["shared_vertices"])).all(axis=1)
    nodes, keys = nodes[on], keys[on]
    first = _uniqueRows(keys)[0]
    return nodes[first], keys[first]


def _exchange(comm, arrays):
    """Send ``arrays[r]`` to each rank r and receive its array: ``{rank: array}`` (symmetric neighbours)."""
    requests = [comm.isend(a, dest=r, tag=71) for r, a in arrays.items()]
    received = {r: comm.recv(source=r, tag=71) for r in arrays}
    for q in requests:
        q.wait()
    return received


def sharedNodes(comm, nodes, keys):
    """``{rank: local index of the nodes shared with it}``, listed in the same order on both ranks."""
    # Only ranks with a common vertex can share a node
    tags = np.unique(keys[:, :keys.shape[1] // 2])
    everyone = comm.allgather(tags)
    me = comm.Get_rank()
    near = [r for r, t in enumerate(everyone) if r != me and np.intersect1d(t, tags).size > (tags[:1] == 0).sum()]
    received = _exchange(comm, {r: keys for r in near})
    row = np.dtype((np.void, keys.shape[1] * keys.itemsize))
    mine = np.ascontiguousarray(keys).view(row).ravel()
    shared = {}
    for r, theirs in received.items():
        common = np.isin(mine, np.ascontiguousarray(theirs).view(row).ravel())       # keys are sorted: same order
        if common.any():
            shared[r] = nodes[common].astype(np.int32)
    return shared


def readPart(comm, filename, order, materials, boundaries, directory=None, element_rank=None, weights=None):
    """
    Local mesh of this rank, from its own part file. Rank 0 writes the parts first if they are missing or
    older than the mesh. Collective.

    Parameters
    ----------
        comm : mpi4py communicator
        filename, directory, element_rank, weights
            See :func:`writePartition`; the directory must be seen by every rank
        materials : dict
            ``{physical_tag: pyfuntides GmshAcousticMaterial}``
        boundaries : callable
            ``(dim, {(dim, tag): name}) -> {physical_tag: pyfuntides BoundaryFlag}``

    Returns
    -------
        (dim, {physical_tag: BoundaryFlag}, pyfuntides ModelUnstructData, Part)
    """
    import pyfuntides.model as FTModel
    from .gmshmesh import physicalNames
    if not hasattr(FTModel, "set_boundary_flags"):
        raise RuntimeError("this FUnTiDES has no set_boundary_flags: rebuild and install it")
    rank, size = comm.Get_rank(), comm.Get_size()
    directory = Path(directory or partitionDirectory(filename, size, weights))
    _together(comm, lambda: rank or isPartitioned(filename, size, directory, element_rank, weights)
              or writePartition(filename, size, directory, element_rank, weights))

    def local():
        info = json.loads((directory / "partition.json").read_text())
        path = directory / f"part_{rank:05d}.msh"
        names = physicalNames(path)
        interface = next(t for (_, t), name in names.items() if name == INTERFACE)
        flags = boundaries(info["dim"], {k: name for k, name in names.items() if name != INTERFACE})
        reader = FTModel.read_gmsh_3d if info["dim"] == 3 else FTModel.read_gmsh_2d
        data = reader(str(path), order, materials, {**flags, interface: FTModel.BoundaryFlag.InteriorNode})
        with np.load(path.with_suffix(".npz")) as f:
            part = dict(f)
        connectivity = FTModel.node_index(data)
        return info["dim"], flags, data, part, *interfaceNodes(part, connectivity, order, info["dim"]), connectivity

    dim, boundary_flags, data, part, nodes, keys, connectivity = _together(comm, local)
    shared = sharedNodes(comm, nodes, keys)
    is_shared = np.zeros(connectivity.max() + 1, bool)
    for n in shared.values():
        is_shared[n] = True
    interface_elements = np.flatnonzero(is_shared[connectivity].any(axis=1))
    del connectivity
    # A part may touch a boundary of the domain by an edge or a vertex only, without any face on it: the flag
    # of a shared node is the strongest one of its copies (interior < damping < free surface)
    flags = FTModel.boundary_flags(data)
    merged = flags.copy()
    for r, theirs in _exchange(comm, {r: flags[n] for r, n in shared.items()}).items():
        merged[shared[r]] = np.maximum(merged[shared[r]], theirs)
    changed = np.flatnonzero(merged != flags)
    FTModel.set_boundary_flags(data, changed, merged[changed])
    element_rank = np.load(directory / "element_rank.npy", mmap_mode="r")
    return dim, boundary_flags, data, Part(rank, size, part["elements"], shared, element_rank,
                                            interface_elements)


def _together(comm, action):
    """Result of ``action()``; an exception on one rank is raised on every rank (no deadlock)."""
    result = error = None
    try:
        result = action()
    except Exception as e:
        error = e
    error = next((e for e in comm.allgather(error) if e is not None), None)
    if error is not None:
        raise error
    return result

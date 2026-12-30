"""
The part files give the same local meshes as the partition of the whole mesh in memory.

Run with ``mpirun -np N python -m mpi4py mpi_part_files.py MESH.msh ORDER [random]``; used by test_mpi_metis.py.
``random`` scatters the elements over the ranks: parts touching by a face, an edge or a vertex only.
"""

import os
import sys

import numpy as np
from mpi4py import MPI

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import kokkos  # noqa: E402

kokkos.initialize()

import pyfuntides.model as FTModel  # noqa: E402

from makutu.mesh import GmshMesh, partitionData  # noqa: E402


def main(filename, order, scatter=None):
    comm = MPI.COMM_WORLD
    materials = {10: (1500.0, 1000.0), 11: (2500.0, 1000.0)}
    whole = GmshMesh(filename, int(order), materials)
    owner = None
    if scatter:
        owner = np.random.default_rng(0).integers(0, comm.Get_size(), whole.n_elements).astype(np.int32)
    mesh = GmshMesh(filename, int(order), materials, comm=comm, element_rank=owner)
    expected, element_rank = partitionData(whole.data, comm, mesh.element_rank)
    assert np.array_equal(mesh.element_rank, element_rank)
    assert np.array_equal(mesh.partition.elements, expected.elements)
    # Same elements in the same order: their points give the correspondence of the local nodes
    a, b = FTModel.node_index(mesh.data), FTModel.node_index(expected.data)
    n = mesh.model.get_number_of_nodes()
    assert a.shape == b.shape and n == b.max() + 1
    to = np.full(n, -1)
    to[a.ravel()] = b.ravel()
    assert np.array_equal(to[a], b) and np.array_equal(np.sort(to), np.arange(n))
    here, there = (np.stack(FTModel.node_coordinates(d), axis=1) for d in (mesh.data, expected.data))
    assert np.abs(here - there[to]).max() < 1e-3
    assert np.array_equal(FTModel.boundary_flags(mesh.data), FTModel.boundary_flags(expected.data)[to])
    assert sorted(mesh.shared_nodes) == sorted(expected.shared_nodes)
    for r, nodes in mesh.shared_nodes.items():
        assert np.array_equal(np.sort(to[nodes]), np.sort(expected.shared_nodes[r]))
    e = np.arange(mesh.n_elements)
    assert [mesh.model.get_model_vp_on_element(int(i)) for i in e] == \
        [whole.model.get_model_vp_on_element(int(i)) for i in mesh.partition.elements]
    assert np.allclose(mesh.lower, whole.lower) and np.allclose(mesh.upper, whole.upper)
    # Elements computed before the exchange: all those, and only those, that hold a shared node
    shared = np.unique(np.concatenate(list(mesh.shared_nodes.values())))
    assert np.array_equal(mesh.interface_elements, np.flatnonzero(np.isin(a, shared).any(axis=1)))
    # Same order of the shared nodes on both ranks
    requests = [comm.isend(here[nodes], dest=r) for r, nodes in mesh.shared_nodes.items()]
    for r, nodes in mesh.shared_nodes.items():
        assert np.abs(comm.recv(source=r) - here[nodes]).max() < 1e-3
    MPI.Request.waitall(requests)
    corrected = comm.allreduce(int(sum(len(n) for n in mesh.shared_nodes.values())))
    if comm.Get_rank() == 0:
        print(f"{comm.Get_size()} ranks, order {order}: same local meshes, {corrected} copies of shared nodes")


if __name__ == "__main__":
    main(*sys.argv[1:])
    kokkos.finalize()

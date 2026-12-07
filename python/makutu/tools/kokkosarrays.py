"""Kokkos arrays in the format expected by the FUnTiDES Python bindings.

The bindings take views in the memory space and layout of the default Kokkos execution space:
device memory (CudaSpace) + LayoutLeft on a GPU build, HostSpace + LayoutRight on a CPU build.
The host cannot read device memory (``numpy.asarray`` on a device view crashes the process), so
every host <-> device transfer is an explicit copy through a host mirror:

- ``funtides_array`` allocates a zero-filled view;
- ``to_numpy`` copies a view into a new numpy array;
- ``copy_to_device`` copies a numpy array (or a scalar) into a view;
- ``from_numpy`` allocates a view and fills it.

On a CPU build the mirror is the view itself and the copies reduce to one numpy copy.
"""

import numpy as np

import kokkos

_NUMPY_TO_KOKKOS = {
    np.dtype(np.float32): kokkos.float32,
    np.dtype(np.float64): kokkos.float64,
    np.dtype(np.int32): kokkos.int32,
    np.dtype(np.int64): kokkos.int64,
}


def funtides_array(shape, dtype=kokkos.float32):
    """
    Allocate a zero-filled Kokkos array that can be passed to ``pyfuntides``.

    Parameters
    ----------
        shape : list of int
        dtype : kokkos dtype, default kokkos.float32

    Returns
    -------
        kokkos array (Kokkos must be initialized), zero-initialized by Kokkos
    """
    space = kokkos.DefaultMemorySpace
    layout = (kokkos.LayoutRight if space == kokkos.HostSpace
              else kokkos.LayoutLeft)
    return kokkos.array([int(n) for n in shape], dtype=dtype, space=space, layout=layout)


def to_numpy(view):
    """Copy a view into a new numpy array (device -> host); the array does not alias the view."""
    host = kokkos.create_mirror_view(view)
    kokkos.deep_copy(host, view)
    return np.array(np.asarray(host), copy=True)


def copy_to_device(view, array):
    """Copy a numpy array (broadcast to the view shape) or a scalar into a view (host -> device)."""
    host = kokkos.create_mirror_view(view)
    np.asarray(host)[...] = array
    kokkos.deep_copy(view, host)


def from_numpy(array, dtype=None):
    """Allocate a view of the shape of a numpy array and fill it (host -> device)."""
    array = np.asarray(array)
    if dtype is None:
        dtype = _NUMPY_TO_KOKKOS[array.dtype]
    view = funtides_array(array.shape if array.ndim else [1], dtype)
    copy_to_device(view, array)
    return view

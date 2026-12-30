"""
One GPU per MPI rank: choose ``CUDA_VISIBLE_DEVICES`` from the rank of the process on its
node, before Kokkos is initialised.

    from makutu.tools.gpu import select_gpu
    select_gpu()          # before kokkos.initialize()
    import kokkos
    kokkos.initialize()
"""

import os

# Rank of the process on its node, by launcher
_LOCAL_RANK_VARIABLES = ("OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "MV2_COMM_WORLD_LOCAL_RANK",
                         "PMI_LOCAL_RANK", "SLURM_LOCALID")


def local_rank(environ=None):
    """Rank of this process on its node (0 without a known MPI launcher)."""
    environ = os.environ if environ is None else environ
    for name in _LOCAL_RANK_VARIABLES:
        if environ.get(name, "").isdigit():
            return int(environ[name])
    return 0


def gpu_count(driver_dir="/proc/driver/nvidia/gpus"):
    """Number of NVIDIA GPUs of the node (directories of the driver; 1 if unknown)."""
    try:
        return max(1, len(os.listdir(driver_dir)))
    except OSError:
        return 1


def select_gpu(environ=None, ngpus=None):
    """
    Set ``CUDA_VISIBLE_DEVICES`` to one GPU for this process: the GPU ``local_rank % n`` among
    the devices already listed in ``CUDA_VISIBLE_DEVICES`` (e.g. by the job scheduler), or
    among the ``ngpus`` GPUs of the node (default: :func:`gpu_count`). A single device
    already set is kept. Call it before ``kokkos.initialize()``.

    Returns
    -------
        str : the device set
    """
    environ = os.environ if environ is None else environ
    visible = [d for d in environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    if len(visible) == 1:
        return visible[0]
    devices = visible or [str(i) for i in range(ngpus or gpu_count())]
    device = devices[local_rank(environ) % len(devices)]
    environ["CUDA_VISIBLE_DEVICES"] = device
    return device


def _switch(name, environ):
    """Value of an environment variable set to 0 or 1; None if it is not set."""
    choice = environ.get(name, "")
    if choice not in ("", "0", "1"):
        raise ValueError(f"{name} must be 0 or 1, not {choice!r}")
    return choice == "1" if choice else None


def overlap_exchange(environ=None):
    """
    True if the elements inside a part of the mesh are computed while the ranks exchange their shared nodes.

    ``MAKUTU_OVERLAP=1`` or ``0`` decides. Default: on a GPU only; on a CPU build the cores compute or
    exchange, not both.
    """
    choice = _switch("MAKUTU_OVERLAP", os.environ if environ is None else environ)
    if choice is None:
        import kokkos
        choice = kokkos.DefaultMemorySpace != kokkos.HostSpace
    return choice


def mpi_reads_gpu(comm=None, environ=None):
    """
    True if MPI accepts device memory (CUDA-aware), on every rank of ``comm``.

    ``MAKUTU_GPU_DIRECT=1`` or ``0`` decides; otherwise the library is asked: Open MPI
    (``MPIX_Query_cuda_support``), Cray MPICH (``MPICH_GPU_SUPPORT_ENABLED=1``). False if unknown: the
    messages then go through the host, which always works.
    """
    environ = os.environ if environ is None else environ
    answer = _switch("MAKUTU_GPU_DIRECT", environ)
    if answer is None and environ.get("MPICH_GPU_SUPPORT_ENABLED"):
        answer = environ["MPICH_GPU_SUPPORT_ENABLED"] == "1"
    if answer is None:
        import ctypes
        from mpi4py import MPI
        try:
            answer = bool(ctypes.CDLL(MPI.__file__).MPIX_Query_cuda_support())
        except (AttributeError, OSError):            # not Open MPI
            answer = False
    if comm is not None:
        answer = all(comm.allgather(answer))
    return answer

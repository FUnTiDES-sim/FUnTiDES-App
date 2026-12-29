"""A Gmsh mesh partitioned by METIS gives the single-process result, in 2-D and in 3-D."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("gmsh")
FTModel = pytest.importorskip("pyfuntides.model")

from makutu.mesh import generateHexBox, generateQuadRectangle, metisPartition  # noqa: E402

SCRIPT = os.path.join(os.path.dirname(__file__), "mpi_gmsh_shot.py")

pytestmark = [
    pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun not found"),
    pytest.mark.skipif(not hasattr(FTModel, "extract_partition"), reason="FUnTiDES without extract_partition")]


def grid_corners(nx, nz):
    i, k = np.meshgrid(np.arange(nx), np.arange(nz))
    a = (i + (nx + 1) * k).ravel()
    return np.stack([a, a + 1, a + nx + 2, a + nx + 1], axis=1)


@pytest.mark.parametrize("nparts", [1, 2, 4, 7])
def test_metis_parts_are_balanced(nparts):
    part = metisPartition(grid_corners(40, 30), nparts)
    count = np.bincount(part, minlength=nparts)
    assert part.shape == (1200,) and count.max() <= 1.1 * 1200 / nparts


def vertices(mesh, dim):
    """A few interior vertices of the mesh, makutu coordinates (candidates to lie on an interface)."""
    import gmsh
    gmsh.initialize(["gmsh", "-nopopup"], interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(mesh))
        xyz = gmsh.model.mesh.getNodes()[1].reshape(-1, 3)
    finally:
        gmsh.finalize()
    inside = np.all((xyz > 50.0) & (xyz < 950.0) | (np.arange(3) == 1) & (dim == 2), axis=1)
    xyz = xyz[inside][:: max(1, inside.sum() // 40)]
    xyz[:, 2] = 1000.0 - xyz[:, 2]
    return xyz


def run_shot(nranks, mesh, output):
    # -m mpi4py: an exception on one rank stops the others instead of leaving them waiting
    cmd = ["mpirun", "-np", str(nranks), "--oversubscribe", sys.executable, "-m", "mpi4py", SCRIPT, str(mesh), str(output)]
    # Kokkos takes every core on each rank by default: share them
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, os.cpu_count() // (2 * nranks))), OMP_PROC_BIND="false")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]
    return dict(np.load(output))


@pytest.mark.parametrize("dim", [2, 3])
def test_partition_matches_single_process(tmp_path, dim, figure_path):
    mesh = tmp_path / "mesh.msh"
    if dim == 2:
        generateQuadRectangle(mesh, 1000.0, 1000.0, 20.0, structured=False)
    else:
        generateHexBox(mesh, (1000.0,) * 3, 20, structured=False)
    ranks = [1, 2, 4, 7]
    runs = {}
    for n in ranks:
        out = tmp_path / f"np{n}.npz"
        np.save(str(out) + ".nodes.npy", vertices(mesh, dim))
        runs[n] = run_shot(n, mesh, out)
    ref = runs[1]["traces"].astype(np.float64)
    assert np.isfinite(ref).all() and np.abs(ref).max() > 0
    errors = {}
    for n in ranks[1:]:
        d = runs[n]["traces"] - ref
        errors[n] = np.linalg.norm(d) / np.linalg.norm(ref)
        print(f"[ METIS {dim}-D ] {n} ranks: relative difference {errors[n]:.1e}, "
              f"elements per rank {np.bincount(runs[n]['rank']).tolist()}, "
              f"up to {int(runs[n]['max_neighbours'])} neighbours")
    if figure_path():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        last = runs[7]
        c = last["centres"]
        cut = np.ones(len(c), bool) if dim == 2 else np.abs(c[:, 1] - 500.0) < 30.0
        ax[0].scatter(c[cut, 0], c[cut, -1], c=last["rank"][cut], cmap="tab10", vmin=0, vmax=9, s=14, marker="s")
        ax[0].set(title=f"METIS, 7 rangs{'' if dim == 2 else ' (coupe y = 500 m)'}", xlabel="x (m)",
                  ylabel="hauteur (m)", aspect="equal")
        time = np.arange(len(ref)) * 5e-4
        scale = np.abs(ref).max()
        for j in range(5):
            ax[1].plot(time, ref[:, j] / scale + j, "k", lw=2, label="1 rang" if j == 0 else None)
            ax[1].plot(time, last["traces"][:, j] / scale + j, "r--", lw=1, label="7 rangs" if j == 0 else None)
        ax[1].set(title="pression, 5 récepteurs", xlabel="t (s)")
        ax[1].legend()
        for n in ranks[1:]:
            ax[2].semilogy(time, np.abs(runs[n]["traces"] - ref).max(axis=1) / scale + 1e-12, label=f"{n} rangs")
        ax[2].set(title="écart max / amplitude max", xlabel="t (s)")
        ax[2].legend()
        fig.tight_layout()
        figure_path().parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path())
        plt.close(fig)
    # Same discretization, only the order of the float32 sums differs
    assert max(errors.values()) < 1e-4

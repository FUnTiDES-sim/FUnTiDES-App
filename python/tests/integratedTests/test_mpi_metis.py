"""A Gmsh mesh partitioned by METIS gives the single-process result, in 2-D and in 3-D."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("gmsh")
FTSolver = pytest.importorskip("pyfuntides.solver")

from makutu.mesh import (LocalTimeStepWeights, generateHexBox, generateQuadRectangle, metisPartition,  # noqa: E402
                         writePartition)
from makutu.mesh.partfiles import isPartitioned  # noqa: E402
from makutu.mesh.partition import _libmetis  # noqa: E402

pytestmark = [
    pytest.mark.skipif(shutil.which("mpirun") is None, reason="mpirun not found"),
    pytest.mark.skipif(not hasattr(FTSolver, "sum_shared_nodes"), reason="FUnTiDES without sum_shared_nodes")]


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


def run_mpi(nranks, script, *args, **variables):
    # -m mpi4py: an exception on one rank stops the others instead of leaving them waiting
    cmd = ["mpirun", "-np", str(nranks), "--oversubscribe", sys.executable, "-m", "mpi4py",
           os.path.join(os.path.dirname(__file__), script), *map(str, args)]
    # Kokkos takes every core on each rank by default: share them
    env = dict(os.environ, OMP_NUM_THREADS=str(max(1, os.cpu_count() // (2 * nranks))), OMP_PROC_BIND="false", **variables)
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-4000:]


def run_shot(nranks, mesh, output, *args, **variables):
    run_mpi(nranks, "mpi_gmsh_shot.py", mesh, output, *args, **variables)
    return dict(np.load(output))


@pytest.mark.parametrize("nranks", [2, 7])
@pytest.mark.parametrize("dim", [2, 3])
def test_each_rank_reads_its_part(tmp_path, dim, nranks):
    """Each rank reads its own file: same local mesh as the partition of the whole mesh in memory."""
    mesh = tmp_path / "mesh.msh"
    if dim == 2:
        generateQuadRectangle(mesh, 1000.0, 1000.0, 50.0, structured=False)
    else:
        generateHexBox(mesh, (1000.0,) * 3, 8, structured=False, msh_version=4.1)
    run_mpi(nranks, "mpi_part_files.py", mesh, 3)
    run_mpi(nranks, "mpi_part_files.py", mesh, 2, "random")     # parts touching by an edge or a vertex only


@pytest.mark.parametrize("nranks", [2, 4])
def test_exchange_is_exact(nranks):
    """Sums of the shared nodes: same bits with numpy, through the host and, with a CUDA-aware MPI, on the GPU."""
    run_mpi(nranks, "../../apps/mpi/bench_exchange.py", "--nodes", 1000, "--repeat", 3)


def test_choice_of_the_gpu_direct_exchange():
    from makutu.tools.gpu import mpi_reads_gpu
    assert mpi_reads_gpu(environ={"MAKUTU_GPU_DIRECT": "1"}) is True
    assert mpi_reads_gpu(environ={"MAKUTU_GPU_DIRECT": "0", "MPICH_GPU_SUPPORT_ENABLED": "1"}) is False
    assert mpi_reads_gpu(environ={"MPICH_GPU_SUPPORT_ENABLED": "1"}) is True
    with pytest.raises(ValueError):
        mpi_reads_gpu(environ={"MAKUTU_GPU_DIRECT": "yes"})


def test_part_files_follow_the_mesh(tmp_path):
    mesh = tmp_path / "mesh.msh"
    generateQuadRectangle(mesh, 1000.0, 1000.0, 100.0)
    directory = writePartition(mesh, 3)
    assert directory == tmp_path / "mesh_np3" and isPartitioned(mesh, 3) and not isPartitioned(mesh, 2)
    owner = np.load(directory / "element_rank.npy")
    assert not isPartitioned(mesh, 3, element_rank=owner[::-1])
    parts = [np.load(directory / f"part_{r:05d}.npz")["elements"] for r in range(3)]
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(owner)))
    generateQuadRectangle(mesh, 1000.0, 1000.0, 80.0)
    assert not isPartitioned(mesh, 3)
    with pytest.raises(ValueError):
        writePartition(mesh, 3, element_rank=np.zeros(5, int))


def test_part_files_of_a_copied_mesh(tmp_path):
    mesh = tmp_path / "mesh.msh"
    generateQuadRectangle(mesh, 1000.0, 1000.0, 100.0)
    second = 1_796_310_085 * 10**9
    date = second + 455_784_845
    os.utime(mesh, ns=(date, date))
    writePartition(mesh, 2)
    for copied in (date, second + 455_784_000, second + 455_000_000, second):        # cut by the copy
        os.utime(mesh, ns=(copied, copied))
        assert isPartitioned(mesh, 2)
    for changed in (date + 1, second + 1, second + 10**9, second - 10**9):  # another version of the mesh
        os.utime(mesh, ns=(changed, changed))
        assert not isPartitioned(mesh, 2)
    with open(mesh, "a") as f:
        f.write("\n")
    os.utime(mesh, ns=(second, second))
    assert not isPartitioned(mesh, 2)                                                 # same date, another size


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


@pytest.mark.parametrize("dim", [2, 3])
def test_computing_during_the_exchange(tmp_path, dim, figure_path):
    """Same shot when the elements away from the interfaces are computed during the exchange."""
    mesh = tmp_path / "mesh.msh"
    if dim == 2:
        generateQuadRectangle(mesh, 1000.0, 1000.0, 20.0, structured=False)
    else:
        generateHexBox(mesh, (1000.0,) * 3, 20, structured=False)
    runs = {}
    for overlap in "01":
        out = tmp_path / f"overlap{overlap}.npz"
        np.save(str(out) + ".nodes.npy", vertices(mesh, dim))
        runs[overlap] = run_shot(4, mesh, out, 250.0, MAKUTU_OVERLAP=overlap)
    ref, traces = (runs[o]["traces"].astype(np.float64) for o in "01")
    error = np.linalg.norm(traces - ref) / np.linalg.norm(ref)
    count = np.bincount(runs["1"]["rank"])
    interface = runs["1"]["interface"]
    print(f"[ METIS overlap {dim}-D ] 4 ranks: relative difference {error:.1e}, "
          f"elements computed before the exchange {interface.tolist()} of {count.tolist()}")
    if figure_path():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        time, scale = np.arange(len(ref)) * 5e-4, np.abs(ref).max()
        for j in range(5):
            ax[0].plot(time, ref[:, j] / scale + j, "k", lw=2, label="échange après le calcul" if j == 0 else None)
            ax[0].plot(time, traces[:, j] / scale + j, "r--", lw=1, label="intérieur pendant l'échange" if j == 0 else None)
        ax[0].set(title="pression, 5 récepteurs, 4 rangs", xlabel="t (s)", ylim=(-0.8, 6.2))
        ax[0].legend()
        ax[1].semilogy(time, np.abs(traces - ref).max(axis=1) / scale + 1e-12)
        ax[1].set(title=f"écart max / amplitude max (L2 : {error:.1e})", xlabel="t (s)")
        ax[2].bar(range(4), interface, label="avant l'échange (bord)")
        ax[2].bar(range(4), count - interface, bottom=interface, label="pendant l'échange (intérieur)")
        ax[2].set(title="éléments par rang", xlabel="rang", xticks=range(4), ylim=(0, 1.25 * count.max()))
        ax[2].legend()
        fig.tight_layout()
        figure_path().parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path())
        plt.close(fig)
    assert np.all((interface > 0) & (interface < count))
    assert error < 1e-4


def test_elastic_on_a_partition(tmp_path, figure_path):
    """Elastic shot (two media, sponge layers, free surface): same displacements with 1 to 7 ranks, and
    with or without computation during the exchange of the three components. With a CUDA-aware MPI (HPC-X),
    the messages go from GPU to GPU; the same shot is then done through the host too."""
    mesh = tmp_path / "mesh.msh"
    generateHexBox(mesh, (1000.0,) * 3, 20, structured=False)
    add_fast_layer(mesh, 3, 400.0)
    runs = {}

    def shot(n, overlap, **variables):
        out = tmp_path / f"np{n}_{overlap}{len(variables)}.npz"
        np.save(str(out) + ".nodes.npy", vertices(mesh, 3))
        return run_shot(n, mesh, out, 250.0, "elastic", MAKUTU_OVERLAP=overlap, **variables)

    for n, overlap in ((1, "1"), (2, "1"), (4, "0"), (4, "1"), (7, "1")):
        run = shot(n, overlap)
        direct = bool(run["gpu_direct"].all())
        runs[n, overlap, "GPU" if direct else "host"] = run
        if direct and overlap == "1":
            runs[n, overlap, "host"] = shot(n, overlap, MAKUTU_GPU_DIRECT="0")
            assert not runs[n, overlap, "host"]["gpu_direct"].any()
    single = next(iter(runs))
    split = lambda run: np.split(run["traces"].astype(np.float64), 3, axis=1)          # noqa: E731
    ref = split(runs[single])
    assert all(np.isfinite(u).all() and np.abs(u).max() > 0 for u in ref)
    errors = {k: [np.linalg.norm(u - r) / np.linalg.norm(r) for u, r in zip(split(run), ref)]
              for k, run in runs.items() if k != single}
    where = "GPU" if runs[single]["on_gpu"] else "CPU"
    for (n, overlap, path), e in errors.items():
        print(f"[ METIS elastic 3-D, {where} ] {n} ranks, during the exchange: {'yes' if overlap == '1' else 'no'}, "
              f"messages through the {path} (up to {runs[n, overlap, path]['message_bytes'].max() / 1e3:.1f} kB): "
              f"relative difference ux {e[0]:.1e}, uy {e[1]:.1e}, uz {e[2]:.1e}")
    if figure_path():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
        last = next(run for k, run in runs.items() if k[0] == 7)
        c = last["centres"]
        cut = np.abs(c[:, 1] - 500.0) < 30.0
        ax[0, 0].scatter(c[cut, 0], c[cut, 2], c=last["rank"][cut], cmap="tab10", vmin=0, vmax=9, s=40, marker="s")
        ax[0, 0].axhline(400.0, color="k", ls="--")
        ax[0, 0].set(title="METIS, 7 rangs (coupe y = 500 m), deux milieux", xlabel="x (m)", ylabel="hauteur (m)",
                     aspect="equal")
        f = last["field"]
        f = f[np.abs(f[:, 1] - 500.0) < 20.0]
        for a, col, name in ((ax[0, 1], 3, "ux"), (ax[0, 2], 5, "uz (vers le haut)")):
            peak = 0.5 * np.abs(f[:, col]).max()
            im = a.scatter(f[:, 0], f[:, 2], c=f[:, col], s=6, cmap="seismic", vmin=-peak, vmax=peak)
            a.set(title=f"{name} à 0,7 s, 7 rangs", xlabel="x (m)", ylabel="hauteur (m)", aspect="equal")
            fig.colorbar(im, ax=a, shrink=0.8)
        time = np.arange(len(ref[0])) * 5e-4
        for a, i, name in ((ax[1, 0], 0, "ux"), (ax[1, 1], 2, "uz")):
            scale, u = np.abs(ref[i][:, :6]).max(), split(last)[i]
            for j in range(6):
                a.plot(time, ref[i][:, j] / scale + j, "k", lw=2, label="1 rang" if j == 0 else None)
                a.plot(time, u[:, j] / scale + j, "r--", lw=1, label="7 rangs" if j == 0 else None)
            a.set(title=f"{name}, 6 récepteurs", xlabel="t (s)", ylim=(-1.2, 7.6))
            a.legend(loc="upper left", ncol=2)
        peak = max(np.abs(r).max() for r in ref)
        for (n, overlap, path), run in runs.items():
            if n > 1:
                d = np.max([np.abs(u - r).max(axis=1) for u, r in zip(split(run), ref)], axis=0) / peak
                ax[1, 2].semilogy(time, d + 1e-12, label=f"{n} rangs, par le {'GPU' if path == 'GPU' else 'CPU'}"
                                  + ("" if overlap == "1" else ", échange après"))
        ax[1, 2].set(title="écart max avec 1 rang / amplitude max", xlabel="t (s)")
        ax[1, 2].legend()
        fig.tight_layout()
        figure_path().parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path())
        plt.close(fig)
    assert max(max(e) for e in errors.values()) < 1e-4


def metis_library():
    try:
        return bool(_libmetis())
    except RuntimeError:
        return False


needs_metis = pytest.mark.skipif(not metis_library(), reason="no METIS library")


@needs_metis
@pytest.mark.parametrize("nparts", [2, 4, 7])
def test_weights_are_balanced(nparts):
    corners = grid_corners(60, 40)
    marked = np.arange(len(corners)) % 60 < 15                       # the elements of the left quarter
    part = metisPartition(corners, nparts, np.column_stack([np.ones(len(corners), int), marked]))
    assert part.dtype == np.int32 and part.shape == (len(corners),)
    for count in (np.bincount(part, minlength=nparts), np.bincount(part, marked, nparts)):
        assert count.max() < 1.1 * count.mean() and count.min() > 0.85 * count.mean()
    # One weight per element: the sums are balanced, not the numbers of elements
    weights = 1 + 9 * marked
    sums = np.bincount(metisPartition(corners, nparts, weights), weights, nparts)
    assert sums.max() < 1.1 * sums.mean()
    for wrong in (weights[:-1], 0.5 * weights, -weights, 0 * weights):
        with pytest.raises(ValueError):
            metisPartition(corners, nparts, wrong)


def test_metis_library_of_the_user(monkeypatch):
    monkeypatch.setenv("MAKUTU_METIS_LIBRARY", "/nowhere/libmetis.so")
    with pytest.raises(RuntimeError, match="nowhere"):
        metisPartition(grid_corners(4, 4), 2, np.ones(16, int))


@needs_metis
def test_part_files_follow_the_weights(tmp_path):
    mesh = tmp_path / "mesh.msh"
    generateQuadRectangle(mesh, 1000.0, 1000.0, 100.0, structured=False)
    add_fast_layer(mesh, 2, 400.0)
    materials = {10: (1500.0, 1000.0), 11: 2500.0}
    weights = LocalTimeStepWeights(3, materials, 5e-3, 0.44)
    plain, directory = writePartition(mesh, 3), writePartition(mesh, 3, weights=weights)
    assert directory != plain and isPartitioned(mesh, 3) and isPartitioned(mesh, 3, weights=weights)
    assert isPartitioned(mesh, 3, weights=LocalTimeStepWeights(3, materials, 5e-3, 0.44))
    assert not isPartitioned(mesh, 3, weights=LocalTimeStepWeights(3, materials, 4e-3, 0.44))
    assert not isPartitioned(mesh, 3, plain, weights=weights)
    with pytest.raises(ValueError):
        writePartition(mesh, 3, weights=LocalTimeStepWeights(3, {10: 1500.0}, 5e-3, 0.44))      # no velocity for 11
    with pytest.raises(ValueError):
        writePartition(mesh, 3, element_rank=np.load(plain / "element_rank.npy"), weights=weights)
    box = tmp_path / "box.msh"
    generateHexBox(box, (1000.0,) * 3, 4)
    with pytest.raises(ValueError):
        writePartition(box, 2, weights=weights)


@needs_metis
def test_local_time_step_with_balanced_parts(tmp_path, figure_path):
    """METIS with the weights of the local time stepping: every rank has its share of the elements at dt / 2, and
    the traces do not change. The elements at dt / 2 are those of FUnTiDES."""
    if not hasattr(getattr(FTSolver, "SEMsolver2DLocalTimeStep_Q3_onelements", None), "compute_fine_correction"):
        pytest.skip("FUnTiDES without local time stepping on a distributed mesh")
    mesh, steps = tmp_path / "mesh.msh", tmp_path / "steps.npz"
    generateQuadRectangle(mesh, 1000.0, 1000.0, 20.0, structured=False)
    add_fast_layer(mesh, 2, 400.0)

    def shot(n, mode):
        out = tmp_path / f"{mode}{n}.npz"
        run_mpi(n, "mpi_lts_shot.py", mesh, out, mode, steps)
        return dict(np.load(out))

    single = shot(1, "lts")
    ref = single["traces"].astype(np.float64)
    runs = {(n, mode): shot(n, mode) for n, mode in ((7, "lts"), (2, "weighted"), (4, "weighted"), (7, "weighted"))}
    counts = {}
    for (n, mode), run in runs.items():
        error = np.linalg.norm(run["traces"] - ref) / np.linalg.norm(ref)
        counts[n, mode] = [np.bincount(run["rank"], minlength=n), np.bincount(run["rank"], run["fine"], n).astype(int),
                           run["support"]]
        print(f"[ METIS local time step, {mode} ] {n} ranks: relative difference {error:.1e}; per rank: elements "
              f"{counts[n, mode][0].tolist()}, at dt / 2 {counts[n, mode][1].tolist()}, corrected "
              f"{counts[n, mode][2].tolist()}")
        assert error < 1e-4 and run["fine"].sum() == single["fine"].sum()
        if mode == "weighted":
            for count in (counts[n, mode][0], counts[n, mode][2]):
                assert count.max() < 1.1 * count.mean()
    if figure_path():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(17, 10))
        time, scale = np.arange(len(ref)) * float(single["dt"]), np.abs(ref).max(axis=0)
        for a, mode, title in ((ax[0], "lts", "sans poids"), (ax[1], "weighted", "avec poids")):
            run, (elements, fine, _) = runs[7, mode], counts[7, mode]
            c, on = run["centres"], run["fine"]
            a[0].scatter(c[:, 0], c[:, 1], c=run["rank"], cmap="tab10", vmin=0, vmax=9, s=14, marker="s")
            a[0].scatter(c[on, 0], c[on, 1], c="k", s=1.5)
            a[0].set(title=f"METIS {title}, 7 rangs (points : éléments à dt / 2)", xlabel="x (m)",
                     ylabel="hauteur (m)", aspect="equal")
            a[1].bar(np.arange(7) - 0.2, elements, 0.4, color="0.7", label="tous les éléments")
            a[1].bar(np.arange(7) + 0.2, fine, 0.4, color="tab:red", label="éléments à dt / 2")
            a[1].set(title=f"éléments par rang, {title}", xlabel="rang", ylim=(0, 560))
            a[1].legend(loc="upper right", ncol=2)
            for j in range(ref.shape[1]):
                a[2].plot(time, ref[:, j] / scale[j] + 2 * j, "k", lw=2, label="1 rang" if j == 0 else None)
                a[2].plot(time, run["traces"][:, j] / scale[j] + 2 * j, "r--", lw=1, label="7 rangs" if j == 0 else None)
            a[2].set(title=f"pression aux récepteurs, {title}", xlabel="t (s)", ylabel="récepteur (décalage 2)")
            a[2].legend(loc="upper left")
        fig.tight_layout()
        figure_path().parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path())
        plt.close(fig)


def test_local_time_step_on_a_partition(tmp_path, figure_path):
    """Local time stepping (dt in the slow layer, dt / 2 in most of the fast one): the parts cut the fine region,
    same traces with 1 to 7 ranks. dt is not stable on the whole mesh; dt / 2 everywhere gives the reference."""
    if not hasattr(getattr(FTSolver, "SEMsolver2DLocalTimeStep_Q3_onelements", None), "compute_fine_correction"):
        pytest.skip("FUnTiDES without local time stepping on a distributed mesh")
    mesh, steps = tmp_path / "mesh.msh", tmp_path / "steps.npz"
    generateQuadRectangle(mesh, 1000.0, 1000.0, 20.0, structured=False)
    add_fast_layer(mesh, 2, 400.0)

    def shot(n, mode="lts"):
        out = tmp_path / f"{mode}{n}.npz"
        run_mpi(n, "mpi_lts_shot.py", mesh, out, mode, steps)
        return dict(np.load(out))

    runs = {n: shot(n) for n in (1, 2, 4, 7)}
    half, unstable = shot(4, "half"), shot(1, "global")
    ref = runs[1]["traces"].astype(np.float64)
    size = np.linalg.norm(ref)
    assert np.isfinite(ref).all() and size > 0
    limits = [float(runs[n]["limit"]) for n in (1, 2, 4, 7)]                  # stability limit / dt
    assert min(limits) > 1 and max(limits) - min(limits) < 1e-3
    with np.errstate(all="ignore"):
        assert not np.abs(unstable["traces"]).max() < 100 * np.abs(ref).max()           # dt needs the local steps
    k = min(len(ref), len(half["traces"]))
    to_half = np.linalg.norm(ref[:k] - half["traces"][:k]) / size
    where = "GPU" if runs[1]["on_gpu"] else "CPU"
    print(f"[ METIS local time step, {where} ] {runs[1]['fine'].sum()} elements of {runs[1]['fine'].size} at dt / 2; "
          f"relative difference with dt / 2 everywhere {to_half:.1e}")
    errors = {}
    for n in (2, 4, 7):
        run = runs[n]
        errors[n] = np.linalg.norm(run["traces"] - ref) / size
        fine = np.bincount(run["rank"], run["fine"]).astype(int)
        print(f"[ METIS local time step, {where} ] {n} ranks: relative difference {errors[n]:.1e}, "
              f"messages through the {'GPU' if run['gpu_direct'] else 'host'}, elements per rank "
              f"{np.bincount(run['rank']).tolist()}, at dt / 2 {fine.tolist()}, "
              f"nodes fine because of a neighbour {run['extra'].tolist()}")
        assert run["fine"].sum() == runs[1]["fine"].sum()
        assert np.unique(run["rank"][run["fine"]]).size > 1 and run["extra"].sum() > 0  # the fine region is cut
    if figure_path():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(17, 10))
        last = runs[7]
        c, f = last["centres"], last["field"]
        kwargs = dict(xlabel="x (m)", ylabel="hauteur (m)", aspect="equal")
        ax[0, 0].scatter(c[:, 0], c[:, 1], c=last["rank"], cmap="tab10", vmin=0, vmax=9, s=14, marker="s")
        ax[0, 0].set(title="METIS, 7 rangs", **kwargs)
        for mask, color, name in ((~last["fine"], "0.8", "pas dt"), (last["fine"], "tab:red", "pas dt / 2")):
            ax[0, 1].scatter(c[mask, 0], c[mask, 1], c=color, s=14, marker="s", label=name)
        ax[0, 1].legend(loc="upper right")
        ax[0, 1].set(title="pas de temps des éléments (couche rapide sous 400 m)", **kwargs)
        peak = 0.5 * np.abs(f[:, 2]).max()
        im = ax[0, 2].scatter(f[:, 0], f[:, 1], c=f[:, 2], s=3, cmap="seismic", vmin=-peak, vmax=peak)
        ax[0, 2].set(title="pression à 0,7 s, 7 rangs", **kwargs)
        fig.colorbar(im, ax=ax[0, 2], shrink=0.8)
        time, scale = np.arange(len(ref)) * float(runs[1]["dt"]), np.abs(ref).max(axis=0)
        for a, other, name, title in ((ax[1, 0], last["traces"], "7 rangs", "pas de temps local, 1 et 7 rangs"),
                                      (ax[1, 1], half["traces"], "dt / 2 partout", "pas de temps local et référence")):
            for j in range(ref.shape[1]):
                a.plot(time, ref[:, j] / scale[j] + 2 * j, "k", lw=2, label="1 rang" if j == 0 else None)
                a.plot(time[:k], other[:k, j] / scale[j] + 2 * j, "r--", lw=1, label=name if j == 0 else None)
            a.set(title=title, xlabel="t (s)", ylabel="récepteur (décalage 2)")
            a.legend(loc="upper left")
        for n in (2, 4, 7):
            ax[1, 2].semilogy(time, np.abs(runs[n]["traces"] - ref).max(axis=1) / scale.max() + 1e-12,
                              label=f"{n} rangs")
        with np.errstate(all="ignore"):
            grown = np.abs(unstable["traces"].astype(np.float64)).max(axis=1) / scale.max()
        ax[1, 2].semilogy(time, np.where(grown < 1e3, grown, np.nan), "k:", label="amplitude avec dt partout (instable)")
        ax[1, 2].set(title="écart max avec 1 rang / amplitude max", xlabel="t (s)", ylim=(1e-12, 1e3))
        ax[1, 2].legend()
        fig.tight_layout()
        figure_path().parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path())
        plt.close(fig)
    assert max(errors.values()) < 1e-4
    assert to_half < 2e-2


def add_fast_layer(mesh, dim, height):
    """Physical tag 11 instead of 10 for the elements below ``height`` (MSH 2.2 ASCII file)."""
    lines = mesh.read_text().splitlines()
    start = lines.index("$Nodes") + 2
    z = {}
    for line in lines[start:lines.index("$EndNodes")]:
        n, *xyz = line.split()
        z[n] = float(xyz[2])
    changed = 0
    for i in range(lines.index("$Elements") + 2, lines.index("$EndElements")):
        w = lines[i].split()
        corners = w[3 + int(w[2]):]
        if w[1] == {2: "3", 3: "5"}[dim] and np.mean([z[n] for n in corners]) < height:
            w[3] = "11"
            lines[i] = " ".join(w)
            changed += 1
    assert changed > 0
    mesh.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("dim", [2, 3])
def test_sponge_on_a_partition(tmp_path, dim, figure_path):
    """The sponge layers lie on the sides of the whole mesh, with the damping of its largest velocity."""
    mesh = tmp_path / "mesh.msh"
    if dim == 2:
        generateQuadRectangle(mesh, 1000.0, 1000.0, 20.0, structured=False)
    else:
        generateHexBox(mesh, (1000.0,) * 3, 20, structured=False)
    add_fast_layer(mesh, dim, 400.0)               # largest velocity on some of the ranks only
    width = 250.0
    runs = {}
    for n, sponge in ((1, 0.0), (1, width), (2, width), (7, width)):
        out = tmp_path / f"np{n}_{sponge:.0f}.npz"
        np.save(str(out) + ".nodes.npy", vertices(mesh, dim))
        runs[n, sponge] = run_shot(n, mesh, out, sponge)
    ref = runs[1, width]["traces"].astype(np.float64)
    errors = {n: np.linalg.norm(runs[n, width]["traces"] - ref) / np.linalg.norm(ref) for n in (2, 7)}
    effect = np.linalg.norm(runs[1, 0.0]["traces"] - ref) / np.linalg.norm(ref)
    print(f"[ METIS sponge {dim}-D ] relative difference with one process: "
          + ", ".join(f"{n} ranks {e:.1e}" for n, e in errors.items()) + f"; with / without sponge: {effect:.1e}")
    if figure_path():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
        peak = None
        for a, key, title in ((ax[0], (1, 0.0), "sans couche, 1 rang"), (ax[1], (1, width), "couches 250 m, 1 rang"),
                              (ax[2], (7, width), "couches 250 m, 7 rangs")):
            f = runs[key]["field"]
            f = f[np.abs(f[:, 1] - 500.0) < 30.0] if dim == 3 else f
            peak = peak or 0.5 * np.abs(f[:, 3]).max()
            im = a.scatter(f[:, 0], f[:, 2], c=f[:, 3], s=4, cmap="seismic", vmin=-peak, vmax=peak)
            a.set(title=f"pression à 0,7 s : {title}", xlabel="x (m)", ylabel="hauteur (m)", aspect="equal")
            fig.colorbar(im, ax=a, shrink=0.8)
        time = np.arange(len(ref)) * 5e-4
        for n, e in errors.items():
            d = np.abs(runs[n, width]["traces"] - ref).max(axis=1) / np.abs(ref).max()
            ax[3].semilogy(time, d + 1e-12, label=f"{n} rangs, écart relatif {e:.1e}")
        ax[3].set(title="écart max avec 1 rang / amplitude max", xlabel="t (s)")
        ax[3].legend()
        fig.tight_layout()
        figure_path().parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path())
        plt.close(fig)
    assert effect > 1e-2
    assert max(errors.values()) < 1e-4

# FUnTiDES-App

Example programs built on top of the FUnTiDES library, one per numerical method.
Each example is a single file that reads top to bottom: mesh, solver, source and
receiver, time loop, outputs. Copy the one closest to your use case as a starting
point.

| Executable              | Source                                          | Method                                         | Physics                            |
|-------------------------|-------------------------------------------------|------------------------------------------------|------------------------------------|
| `funtides-sem`          | `examples/sem/sem_example.cc`                   | spectral elements                              | acoustic, elastic, acousto-elastic |
| `funtides-dg`           | `examples/dg/dg_example.cc`                     | discontinuous Galerkin                         | acoustic                           |
| `funtides-dg-sem`       | `examples/dg_sem/dg_sem_example.cc`             | DG below a horizontal plane, SEM above         | acoustic                           |
| `funtides-dg-padaptive` | `examples/dg_padaptive/dg_padaptive_example.cc` | DG, low order below a plane, high order above  | acoustic                           |

Only `funtides-sem` supports MPI (`-DUSE_MPI=ON`, domain split along x), except for
acousto-elastic runs; the other examples are single-process.

`examples/common/` holds what the examples share and is not specific to a method:
command-line options, cartesian mesh construction, source and receiver location,
text outputs and timing.

## Requirements

- An installed FUnTiDES (`cmake --install` of the FUnTiDES repository). An example
  is built only if FUnTiDES was built with its method (`COMPILE_SEM`, `COMPILE_DG`,
  `COMPILE_DG_SEM`, `COMPILE_DG_PADAPTIVE`).
- MPI, only with `-DUSE_MPI=ON`.

Kokkos is found through the FUnTiDES package configuration. Use the same C++
compiler as the one FUnTiDES was built with.

## Build

```bash
cmake -S . -B build \
  -DCMAKE_CXX_COMPILER=<compiler used for FUnTiDES> \
  -Dfuntides_DIR=<funtides install>/lib/cmake/funtides
cmake --build build -j4
```

The executables are written to `build/bin/`.

## Run

```bash
./build/bin/funtides-sem --help
./build/bin/funtides-sem --ex 100 --ey 100 --ez 100 --mesh=cartesian -o 2 --dt 0.001 --timemax 1.5
./build/bin/funtides-dg-sem --dg-sem-boundary-z 1000 --rcvz 690
```

Each example folder has a YAML file listing its options. `python/run_funtides.py`
runs the executable named by the `method` key of such a file:

```bash
python python/run_funtides.py examples/dg/dg_acoustic.yaml
```

## Outputs

All outputs are plain text, written to the working directory.

- `receiver_trace.txt`: one line per time step, `time value...`. The values are the
  pressure, or `ux uy uz` for an elastic receiver; line n holds the field at time n * dt.
- `das_trace.txt`: DAS signal (`funtides-sem --is-elastic --das-type dipole|strain`).
- With `--snapshots`, `slice_*_<step>.dat` every `--snap-interval` steps: a plane of
  the field, one line per row of nodes (gnuplot: `plot 'file' matrix with image`).

## Python examples

`examples/python/` holds small scripts calling the FUnTiDES Python bindings
(`pyfuntides`) directly, without the `funtides-sem` executable:

| Script                           | Content                                         |
|----------------------------------|-------------------------------------------------|
| `solver_cartesian.py`            | acoustic SEM, cartesian mesh                    |
| `solver_cartesian_bilayer.py`    | acoustic SEM, two-layer cartesian model         |
| `solver_cartesian_dg.py`         | acoustic DG, cartesian mesh                     |
| `solver_cartesian_mpi.py`        | acoustic SEM split across MPI ranks             |
| `solver_multigpu.py`             | acoustic SEM, one GPU per MPI rank              |
| `solver_multigpu_multinode.py`   | same on several nodes, strong/weak scaling      |
| `qualitative_gradient_test.py`   | one FWI gradient on an unstructured model       |

Requirements:

- FUnTiDES configured with `-DENABLE_PYWRAP=ON` and installed; its `python`
  directory provides `pyfuntides`.
- `pykokkos` (the `kokkos` module), built on the same Kokkos as FUnTiDES.
- The packages of `examples/python/requirements.txt`, and `mpi4py` for the MPI
  scripts.
- For now, GPU runs need a Kokkos built with CUDA UVM
  (`Kokkos_ENABLE_CUDA_UVM=ON`): the scripts allocate their views in
  `CudaUVMSpace`.

```bash
export PYTHONPATH=<funtides install>/python:$PYTHONPATH
python3 examples/python/solver_cartesian.py --ex 100 --ey 100 --ez 100 --order 2
mpirun -n 4 python3 examples/python/solver_cartesian_mpi.py --ex 200 --snap_interval 20
```

`scripts/environments/plafrim_{strong,weak}_scaling.sbatch` run the scaling
studies of `solver_multigpu_multinode.py` on PlaFRIM:

```bash
FUNTIDES_INSTALL=<funtides install> \
FUNTIDES_APP_PATH=<this repository> \
FUNTIDES_VENV=<Python env providing pykokkos> \
sbatch scripts/environments/plafrim_strong_scaling.sbatch
```

## Validation

The validation compares the receiver traces of `funtides-sem` with analytical
solutions for the acoustic and elastic cases, on cartesian and unstructured cartesian
meshes, orders 1 to 3.

```bash
cmake --build build --target validate
```

`validate_methods` runs the acoustic case of every built example (SEM, DG, DG-SEM,
p-adaptive DG) against the exact solution of the homogeneous medium,
p = rho f(t - r/c) / (4 pi r), without normalization. The coupled solvers have their
source below the interface and their receiver above it, so the wave crosses it.

```bash
cmake --build build --target validate_methods
cd build && ctest -L analytical_dg-sem --output-on-failure   # one method
```

"""Run the released gprMax solver and export its numerical state sizes and field samples."""

import argparse
import csv
import logging
import math
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import gprMax
import gprMax.config as config
import h5py
import numpy as np
import psutil
from gprMax.solvers import Solver


def environment(device):
    gpu = driver = pycuda = "none"
    if device == "cuda":
        import pycuda.driver as drv
        drv.init()
        gpu = drv.Device(0).name()
        driver = str(drv.get_driver_version())
        pycuda = version("pycuda")
    return (platform.platform(), platform.python_version(), gpu, driver, pycuda)


def peak_rss():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def numerical_bytes(updates, device):
    grid = updates.grid
    def payload(obj, keys):
        return sum(getattr(obj, k).nbytes for k in keys if isinstance(getattr(obj, k, None), np.ndarray))

    state = payload(grid, ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "Tx", "Ty", "Tz"))
    coeff = payload(grid, ("ID", "updatecoeffsE", "updatecoeffsH", "updatecoeffsdispersive"))
    for slab in grid.pmls["slabs"]:
        state += payload(slab, ("EPhi1", "EPhi2", "HPhi1", "HPhi2"))
        coeff += payload(slab, ("ERA", "ERB", "ERE", "ERF", "HRA", "HRB", "HRE", "HRF"))
    if device == "cuda":
        receiver = updates.rxs_dev.nbytes + updates.rxcoords_dev.nbytes
    else:
        receiver = sum(data.nbytes for rx in grid.rxs for data in rx.outputs.values())
    return state, coeff, receiver


def input_file(args):
    h = 0.008
    nx, ny, nz = args.cells
    source = (nx // 3, ny // 2 - 3, nz // 2 - 1)
    receivers = [tuple(a + b for a, b in zip(source, offset)) for offset in ((7, 5, 6), (-4, 4, -5))]
    def xyz(nodes):
        return " ".join(f"{h * i:.12f}" for i in nodes)
    p = 0 if args.case == "ohmic_pec" else 6
    lines = [
        "#title: Matched vector Yee forward propagation",
        f"#domain: {xyz(args.cells)}",
        f"#dx_dy_dz: {h} {h} {h}",
        "#time_step_stability_factor: 0.95",
        f"#omp_threads: {args.threads}",
        f"#time_window: {args.steps}",
        "#pml_cells: " + " ".join([str(p)] * 6),
        "#material: 3.24 0.004 1 0 host",
    ]
    if p:
        eta0 = math.sqrt(4.0 * math.pi * 1e-7 / 8.854187817e-12)
        sigma_max = -4.0 * math.log(1e-6) / (2.0 * eta0 * p * h)
        lines += [
            f"#pml_cfs: constant forward 0 0 constant forward 1 1 cubic forward 0 {sigma_max:.17g}",
            "#add_dispersion_debye: 1 1.8 3e-10 host",
        ]
    lines.append(f"#box: 0 0 0 {xyz(args.cells)} host n")
    if args.case == "layered_debye_cpml":
        # The upper-x dielectric starts between the dipole and first receiver.
        interface = source[0] + 3
        lines += ["#material: 5.00 0.011 1 0 layer", "#add_dispersion_debye: 1 1.2 4.5e-10 layer",
                  f"#box: {xyz((interface, 0, 0))} {xyz(args.cells)} layer n"]
    lines += [
        "#waveform: ricker 1 9e8 pulse",
        f"#hertzian_dipole: z {xyz(source)} pulse",
        *(f"#rx: {xyz(r)}" for r in receivers),
    ]
    path = args.folder / "scene.in"
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def run(args):
    if version("gprMax") != "4.0.2":
        raise RuntimeError("This comparison targets gprMax 4.0.2")
    args.folder.mkdir(parents=True, exist_ok=True)
    path = input_file(args)
    samples = []
    original = Solver._solve

    def observe(solver, iterator):
        grid = solver.updates.grid
        precision = np.dtype(grid.Ex.dtype).itemsize * 8
        if precision != args.precision or grid.Ex.shape != tuple(v + 1 for v in args.cells):
            raise RuntimeError("gprMax did not use the specified grid or precision")
        if config.get_model_config().ompthreads != args.threads or len(iterator) != args.steps:
            raise RuntimeError("gprMax did not use the specified threads or step count")
        state, coeff, receiver = numerical_bytes(solver.updates, args.device)
        # Original production time loop and its output finalisation. Setup,
        # CUDA module compilation, context release, and HDF5 I/O are outside.
        start = time.perf_counter()
        result = original(solver, iterator)
        elapsed = time.perf_counter() - start
        samples.append((elapsed, state, coeff, receiver, solver.solvetime))
        return result

    Solver._solve = observe
    try:
        gprMax.run(inputfile=str(path), n=args.repeats + 1, geometry_fixed=True,
                   gpu=[0] if args.device == "cuda" else None,
                   cpu_precision={32: "single", 64: "double"}[args.precision],
                   gpu_precision={32: "single", 64: "double"}[args.precision],
                   hide_progress_bars=True, log_level=logging.WARNING)
    finally:
        Solver._solve = original
    if len(samples) != args.repeats + 1:
        raise RuntimeError("gprMax repetition count differs from the request")
    peak = peak_rss()
    # Every repetition is a new zero-field shot with the same geometry.
    results = sorted(args.folder.glob("scene*.h5"), key=lambda f: int(f.stem.removeprefix("scene") or 0))
    if len(results) != len(samples):
        raise RuntimeError(f"expected {len(samples)} HDF5 gathers in {args.folder}")
    labels = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    with h5py.File(results[0]) as warm, h5py.File(results[-1]) as data:
        dt = float(data.attrs["dt"])
        excitation = data["srcs/src1/excitation"]
        if excitation.attrs["TimeSampleOffset"] != dt / 2 or excitation.attrs["Units"] != "A":
            raise RuntimeError("unexpected dipole time or current convention")
        moment = excitation["samples"][:] * excitation.attrs["SpatialScale"]
        channels = []
        for receiver in (1, 2):
            for component in labels:
                key = f"rxs/rx{receiver}/{component}"
                values = data[key][:]
                offset = 0.0 if component.startswith("E") else -dt / 2
                if data[key].attrs["TimeSampleOffset"] != offset or not np.array_equal(values, warm[key][:]):
                    raise RuntimeError(f"clock or zero-state replay mismatch for {key}")
                channels.append(values)
        # gprMax samples immediately BEFORE the update. Retain all nt impulse
        # samples and receiver rows so both codes execute precisely nt steps.
        np.savetxt(args.folder / "reference.csv", np.column_stack((moment, *channels)), delimiter=",", fmt="%.17g")
    with (args.folder / "gprmax.csv").open("w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["seconds", "state_bytes", "coefficient_id_bytes", "process_peak_rss_bytes", "dt_s",
                       "receiver_bytes", "solver_reported_seconds"])
        for elapsed, state, coeff, receiver, reported in samples[1:]:
            rows.writerow([elapsed, state, coeff, peak, dt, receiver, reported])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--environment":
        print("|".join(environment(sys.argv[2])))
        sys.exit(0)
    # Some NVCC toolchains echo just the source filename on success.
    warnings.filterwarnings("ignore", message=r"^The CUDA compiler succeeded, but said the following:\s*kernel\.cu\s*$",
                            category=UserWarning)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("case", choices=["ohmic_pec", "debye_cpml", "layered_debye_cpml"])
    p.add_argument("device", choices=["cpu", "cuda"])
    p.add_argument("precision", type=int, choices=[32, 64])
    p.add_argument("threads", type=int)
    p.add_argument("repeats", type=int)
    p.add_argument("steps", type=int)
    p.add_argument("cells", type=int, nargs=3)
    run(p.parse_args())

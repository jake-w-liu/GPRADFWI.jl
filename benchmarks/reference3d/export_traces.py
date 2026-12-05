"""Export gprMax 4.0.2's sampled currents and six native Yee components to CSV.

Run in the directory containing dipole.in with h5py and gprMax 4.0.2 installed:

    python -m gprMax dipole.in -cpu_precision double -o dipole.h5 --hide-progress-bars
    python export_traces.py dipole.h5 dipole.csv
    python export_traces.py --material-gradients material_gradients.csv
"""

import csv
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np


def export(h5_path, csv_path):
    components = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    with h5py.File(h5_path) as data:
        dt = float(data.attrs["dt"])
        steps = int(data.attrs["Iterations"])
        moments = []
        channels = []
        names = ["electric_time_s", "z_current_moment_Am", "x_current_moment_Am"]
        for index, polarisation in enumerate(("z", "x"), 1):
            source = data[f"srcs/src{index}/excitation"]
            if (source.attrs["Polarisation"] != polarisation or
                    source.attrs["TimeSampleOffset"] != dt / 2 or source.attrs["Units"] != "A"):
                raise ValueError(f"Unexpected orientation, clock or units for source {index}")
            moments.append(source["samples"][:] * source.attrs["SpatialScale"])
        for index in (1, 2):
            for component in components:
                channel = data[f"rxs/rx{index}/{component}"]
                expected_offset = 0.0 if component.startswith("E") else -dt / 2
                if channel.attrs["TimeSampleOffset"] != expected_offset:
                    raise ValueError(f"Unexpected clock for receiver {index} {component}")
                names.append(f"rx{index}_{component}")
                channels.append(channel[:])
        with open(csv_path, "w", newline="", encoding="ascii") as output:
            rows = csv.writer(output, lineterminator="\n")
            rows.writerow(names)
            # gprMax records before each update, starting with the initial state.
            for n in range(1, steps):
                rows.writerow([n * dt, *(m[n - 1] for m in moments), *(v[n] for v in channels)])


def material_gradients(output):
    """Central differences of channel-normalized electric and magnetic energies."""
    if version("gprMax") != "4.0.2":
        raise ValueError("The material reference requires gprMax 4.0.2")
    root = Path(__file__).resolve().parent
    scene = (root / "dipole.in").read_text(encoding="ascii")
    original = "#material: 3.24 0.004 1 0 dielectric"
    if scene.count(original) != 1:
        raise ValueError("Unexpected material in the reference scene")
    base = np.loadtxt(root / "dipole.csv", delimiter=",", skiprows=1)[:, 3:]
    normalization = (base * base).sum(axis=0)
    groups = ([0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11])

    def energies(eps_inf, sigma, work):
        model = work / "perturbed.in"
        hdf5 = work / "perturbed.h5"
        material = f"#material: {eps_inf:.17g} {sigma:.17g} 1 0 dielectric"
        model.write_text(scene.replace(original, material) + "\n#omp_threads: 1\n", encoding="ascii")
        subprocess.run([sys.executable, "-m", "gprMax", str(model), "-cpu_precision", "double",
                        "-o", str(hdf5), "--hide-progress-bars"], check=True, stdout=subprocess.DEVNULL)
        export(hdf5, work / "perturbed.csv")
        fields = np.loadtxt(work / "perturbed.csv", delimiter=",", skiprows=1)[:, 3:]
        channels = 0.5 * (fields * fields).sum(axis=0) / normalization
        return np.array([channels[g].mean() for g in groups])

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for param, step in (("eps_inf", 8e-4), ("sigma", 4e-6)):
            for h in (step, step / 2):
                de, ds = (h, 0.0) if param == "eps_inf" else (0.0, h)
                vals = []
                for side in (-1, 1):
                    with tempfile.TemporaryDirectory(dir=tmp) as work:
                        vals.append(energies(3.24 + side * de, 0.004 + side * ds, Path(work)))
                for group, minus, plus in zip(("electric", "magnetic"), *vals):
                    rows.append((group, param, h, minus, plus, (plus - minus) / (2 * h)))
    with open(output, "w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("channels", "parameter", "step", "loss_minus", "loss_plus", "derivative"))
        writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--material-gradients":
        material_gradients(sys.argv[2])
    else:
        export(*sys.argv[1:])

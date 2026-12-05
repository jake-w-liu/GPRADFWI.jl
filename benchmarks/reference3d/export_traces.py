"""Export gprMax 4.0.2's sampled currents and six native Yee components to CSV."""

import csv
import sys

import h5py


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
            assert source.attrs["Polarisation"] == polarisation
            assert source.attrs["TimeSampleOffset"] == dt / 2
            assert source.attrs["Units"] == "A"
            moments.append(source["samples"][:] * source.attrs["SpatialScale"])
        for index in (1, 2):
            for component in components:
                channel = data[f"rxs/rx{index}/{component}"]
                expected_offset = 0.0 if component.startswith("E") else -dt / 2
                assert channel.attrs["TimeSampleOffset"] == expected_offset
                names.append(f"rx{index}_{component}")
                channels.append(channel[:])
        with open(csv_path, "w", newline="", encoding="ascii") as output:
            rows = csv.writer(output, lineterminator="\n")
            rows.writerow(names)
            # gprMax records before each update, starting with the initial state.
            for n in range(1, steps):
                rows.writerow([n * dt, *(m[n - 1] for m in moments), *(v[n] for v in channels)])


if __name__ == "__main__":
    export(*sys.argv[1:])

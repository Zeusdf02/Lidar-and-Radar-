"""
Task 1: Influence of Fog on the Sensors
========================================

Folder structure on your disk:
  D:/RWUDataset/RWUDataset/CBuilding/csv/c_building_pedestrian_clear_anon/
      velodyne/   000000.csv  000001.csv  ...
      blickfeld/  000000.csv  000001.csv  ...
      radar/      000000.csv  000001.csv  ...

  D:/RWUDataset/RWUDataset/CBuilding/csv/c_building_pedestrian_fog_anon/
      velodyne/   000000.csv  000001.csv  ...
      blickfeld/  000000.csv  000001.csv  ...
      radar/      000000.csv  000001.csv  ...
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ==============================================================================
#  PATHS  -  point directly at the two scenario folders
# ==============================================================================
SCENARIO_CLEAR = r"D:\RWUDataset\RWUDataset\CBuilding\csv\c_building_pedestrian_clear_anon"
SCENARIO_FOG   = r"D:\RWUDataset\RWUDataset\CBuilding\csv\c_building_pedestrian_fog_anon"

# Sub-folder names exactly as they appear inside each scenario folder
SENSORS = {
    "Velodyne Puck":  "velodyne",
    "Blickfeld Cube": "blickfeld",
    "Radar (TI)":     "radar",
}

# Histogram settings
BINS       = 30
DIST_RANGE = (0, 25)   # metres
ALPHA      = 0.65
# ==============================================================================


def verify_paths():
    """
    Print which folders exist on disk so path problems are obvious immediately.
    """
    print("\n-- Path verification ----------------------------------------")
    for name, path in [("CLEAR", SCENARIO_CLEAR), ("FOG  ", SCENARIO_FOG)]:
        exists = os.path.isdir(path)
        print(f"  {name} {'OK' if exists else 'NOT FOUND'}: {path}")
        if exists:
            for label, sub in SENSORS.items():
                full  = os.path.join(path, sub)
                files = glob.glob(os.path.join(full, "*.csv"))
                if os.path.isdir(full):
                    print(f"    {label:20s} ({sub}) -> {len(files)} csv files")
                else:
                    print(f"    {label:20s} ({sub}) -> NOT FOUND")
    print("-------------------------------------------------------------\n")


def load_all_frames(scenario_root, sensor_folder):
    """
    Load every *.csv inside <scenario_root>/<sensor_folder>/ and stack
    all points into one NumPy array of shape (N, cols).
    Returns empty (0,3) array when folder or files are missing.
    Uses np.loadtxt - same as HowTORWUDataset.py.
    """
    folder = os.path.join(scenario_root, sensor_folder)

    if not os.path.isdir(folder):
        print(f"  [WARN] folder not found: {folder}")
        return np.empty((0, 3))

    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        print(f"  [WARN] no CSV files in: {folder}")
        return np.empty((0, 3))

    print(f"  Loading {len(files)} frames from: ...{os.sep}{sensor_folder}{os.sep}")
    frames = []
    for f in files:
        try:
            data = np.loadtxt(f)
            if data.ndim == 1:               # only one point in this frame
                data = data[np.newaxis, :]
            if data.shape[0] > 0:
                frames.append(data)
        except Exception as e:
            print(f"    [WARN] skipping {os.path.basename(f)}: {e}")

    if not frames:
        return np.empty((0, 3))

    return np.vstack(frames)                 # shape (TotalPoints, cols)


def euclidean_distance(points):
    """
    Row-wise Euclidean distance from the origin.
    Same formula as Object3d.__init__ in HowTORWUDataset.py:
        self.distance = np.sqrt(np.sum(np.square(self.t)))
    """
    return np.sqrt(np.sum(points[:, :3] ** 2, axis=1))


def print_summary(label, points):
    """Print key statistics to the console."""
    if points.shape[0] == 0:
        print(f"    {label}: NO DATA")
        return
    dist = euclidean_distance(points)
    print(f"    {label}:")
    print(f"      Total points    : {points.shape[0]:>10,}")
    print(f"      Mean distance   : {dist.mean():>10.3f} m")
    print(f"      Median distance : {np.median(dist):>10.3f} m")
    print(f"      Max distance    : {dist.max():>10.3f} m")
    if points.shape[1] >= 4:
        intens = points[:, 3]
        print(f"      Mean intensity  : {intens.mean():>10.3f}")
        print(f"      Median intensity: {np.median(intens):>10.3f}")


# ==============================================================================
#  ANALYSIS 1 - Distance + Intensity histograms for every sensor
# ==============================================================================

def analyse_fog_influence():
    """
    For each sensor produces two panels:
      Left  - distance histogram  (clear vs fog)
      Right - intensity histogram (clear vs fog), if 4th column present
    """
    n = len(SENSORS)
    fig = plt.figure(figsize=(16, 5 * n))
    gs  = gridspec.GridSpec(n, 2, figure=fig, hspace=0.50, wspace=0.35)

    for row, (sensor_label, sensor_dir) in enumerate(SENSORS.items()):

        print(f"\n{'='*60}")
        print(f"  Sensor : {sensor_label}   (sub-folder: '{sensor_dir}')")
        print(f"{'='*60}")

        pts_clear = load_all_frames(SCENARIO_CLEAR, sensor_dir)
        pts_fog   = load_all_frames(SCENARIO_FOG,   sensor_dir)

        print("\n  Statistics across all frames:")
        print_summary("CLEAR", pts_clear)
        print_summary("FOG  ", pts_fog)

        # ----------------------------------------------------------------
        # Left panel: Distance histogram
        # ----------------------------------------------------------------
        ax_d = fig.add_subplot(gs[row, 0])
        any_plotted = False

        for pts, color, lbl in [
            (pts_clear, "royalblue", "Clear"),
            (pts_fog,   "tomato",    "Fog"),
        ]:
            if pts.shape[0] > 0:
                ax_d.hist(
                    euclidean_distance(pts),
                    bins=BINS, range=DIST_RANGE,
                    color=color, alpha=ALPHA, label=lbl,
                    edgecolor="white", linewidth=0.4,
                )
                any_plotted = True

        ax_d.set_title(
            f"{sensor_label}\nDistance distribution (all frames)",
            fontsize=11, fontweight="bold",
        )
        ax_d.set_xlabel("Distance from sensor [m]")
        ax_d.set_ylabel("Number of points")
        if any_plotted:
            ax_d.legend(fontsize=10)
        ax_d.grid(axis="y", alpha=0.3)

        # ----------------------------------------------------------------
        # Right panel: Intensity histogram (only if 4th column exists)
        # ----------------------------------------------------------------
        ax_i = fig.add_subplot(gs[row, 1])

        has_intens = (
            (pts_clear.shape[0] > 0 and pts_clear.shape[1] >= 4) or
            (pts_fog.shape[0]   > 0 and pts_fog.shape[1]   >= 4)
        )

        if has_intens:
            any_plotted_i = False
            for pts, color, lbl in [
                (pts_clear, "royalblue", "Clear"),
                (pts_fog,   "tomato",    "Fog"),
            ]:
                if pts.shape[0] > 0 and pts.shape[1] >= 4:
                    ax_i.hist(
                        pts[:, 3],
                        bins=BINS,
                        color=color, alpha=ALPHA, label=lbl,
                        edgecolor="white", linewidth=0.4,
                    )
                    any_plotted_i = True

            ax_i.set_title(
                f"{sensor_label}\nReflection intensity (all frames)",
                fontsize=11, fontweight="bold",
            )
            ax_i.set_xlabel("Intensity (reflection strength)")
            ax_i.set_ylabel("Number of points")
            if any_plotted_i:
                ax_i.legend(fontsize=10)
            ax_i.grid(axis="y", alpha=0.3)

        else:
            ax_i.text(
                0.5, 0.5,
                "No intensity column\nin this sensor's CSV",
                ha="center", va="center", fontsize=12,
                transform=ax_i.transAxes, color="grey",
            )
            ax_i.set_title(
                f"{sensor_label}\nReflection intensity",
                fontsize=11, fontweight="bold",
            )
            ax_i.axis("off")

    fig.suptitle(
        "Task 1 - Influence of Fog on LiDAR & Radar Sensors\n"
        "RWU Dataset  |  clear_anon  vs  fog_anon",
        fontsize=13, fontweight="bold", y=1.01,
    )

    out = "task1_fog_influence.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n  Histogram plot saved -> {out}")
    plt.show()


# ==============================================================================
#  ANALYSIS 2 - Bird's Eye View scatter for one frame (sanity check)
# ==============================================================================

def plot_bev_comparison(frame_idx=0):
    """
    Scatter plot of x-y plane for one frame, clear vs fog, for every sensor.
    Point colour = intensity where the 4th column is present.
    """
    sensor_items = list(SENSORS.items())
    n = len(sensor_items)
    fig, axes = plt.subplots(n, 2, figsize=(13, 4.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, (sensor_label, sensor_dir) in enumerate(sensor_items):
        for col, (scenario, title_sfx) in enumerate([
            (SCENARIO_CLEAR, "Clear"),
            (SCENARIO_FOG,   "Fog"),
        ]):
            ax     = axes[row, col]
            folder = os.path.join(scenario, sensor_dir)
            files  = sorted(glob.glob(os.path.join(folder, "*.csv")))

            if not files or frame_idx >= len(files):
                ax.text(0.5, 0.5, "No data",
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=12, color="grey")
                ax.set_title(f"{sensor_label} - {title_sfx}")
                continue

            try:
                pts = np.loadtxt(files[frame_idx])
                if pts.ndim == 1:
                    pts = pts[np.newaxis, :]

                if pts.shape[1] >= 4:
                    sc = ax.scatter(pts[:, 0], pts[:, 1],
                                    c=pts[:, 3], s=2,
                                    cmap="rainbow", vmin=0, vmax=255)
                    plt.colorbar(sc, ax=ax, label="Intensity", shrink=0.8)
                else:
                    ax.scatter(pts[:, 0], pts[:, 1],
                               c="steelblue", s=2, alpha=0.6)

            except Exception as e:
                ax.text(0.5, 0.5, str(e),
                        ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)

            ax.set_xlim(-20, 20)
            ax.set_ylim(-20, 20)
            ax.set_aspect("equal")
            ax.set_title(
                f"{sensor_label}  [{title_sfx}]  - frame {frame_idx}",
                fontsize=10, fontweight="bold",
            )
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.grid(alpha=0.25)

    fig.suptitle(
        "Bird's Eye View - Clear vs Fog (single frame per sensor)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    out = "task1_bev_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  BEV plot saved -> {out}")
    plt.show()


# ==============================================================================
#  ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Task 1 - Fog Influence Analysis")
    print("=" * 60)

    # Step 0: verify the paths exist before doing anything else
    verify_paths()

    # Step 1: histogram analysis across all frames
    analyse_fog_influence()

    # Step 2: Bird's Eye View of frame 0 for visual check
    plot_bev_comparison(frame_idx=0)

    print("""
=============================================================
 INTERPRETATION - why fog affects each sensor differently
=============================================================

 Velodyne Puck  (rotating LiDAR, 905 nm laser)
 -----------------------------------------------
 Fog droplets are 5-100 um in diameter, comparable to the
 905 nm wavelength => strong MIE SCATTERING.
 - Photons deflected before reaching real targets
   => fewer long-range points, entire scan lines disappear.
 - Some photons backscatter from fog close to the sensor
   => spurious near-range returns appear.
 - Intensity drops significantly.
 - Distance histogram shifts toward shorter distances in fog.

 Blickfeld Cube 1  (solid-state LiDAR, 905 nm laser)
 -----------------------------------------------------
 Same wavelength => same Mie scattering mechanism.
 - Near-range fog returns appear as a cluster at 0-2 m.
 - Intensity (4th column) drops drastically.
 - Long-range detections disappear or become unreliable.

 Radar MMWCAS-RF-EVM  (Texas Instruments, 76-81 GHz)
 -----------------------------------------------------
 Radar wavelength ~3.9 mm >> fog droplet size (<0.1 mm).
 Rayleigh scattering loss is proportional to (size/lambda)^4
 => NEGLIGIBLE attenuation at 77 GHz from fog droplets.
 - Point count and range distribution remain virtually
   UNCHANGED between clear and foggy conditions.
 - This fog-robustness is the KEY ADVANTAGE of radar over
   optical sensors in adverse weather.

=============================================================
""")

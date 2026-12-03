"""
Task 1: Influence of Fog on the Sensors
========================================
LiDAR and Radar Systems – Prof. Dr. Stefan Elser
Ravensburg-Weingarten University (RWU)

Compares sensor data between clear and foggy scenes:
  - c_building_pedestrian_clear_anon
  - c_building_pedestrian_fog_anon

For each sensor (Velodyne, Blickfeld, Radar):
  1. Load all CSV frames from the recording
  2. Compute Euclidean distance of each point from origin
  3. Plot overlaid histograms (clear vs. fog) to visualise the effect
  4. Print summary statistics (point count, mean/median distance,
     mean intensity where available)

Dataset layout expected (same structure as in the slides):
  <root>/
    c_building_pedestrian_clear_anon/csv/<scenario>/
        blickfeld/   000000.csv …
        velodyne/    000000.csv …
        radar/       000000.csv …
    c_building_pedestrian_fog_anon/csv/<scenario>/
        blickfeld/   …
        velodyne/    …
        radar/       …

CSV format (first three columns = x, y, z; optional 4th = intensity).
Adjust ROOT below to point at the root of your downloaded dataset.
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ──────────────────────────────────────────────
# USER CONFIGURATION  ← change this path
# ──────────────────────────────────────────────
ROOT = "../"   # root of the RWU dataset

SCENARIO_CLEAR = os.path.join(ROOT,
    "c_building_pedestrian_clear_anon", "csv",
    "RecordingCBuilding")          # inner folder name may differ; adjust if needed

SCENARIO_FOG   = os.path.join(ROOT,
    "c_building_pedestrian_fog_anon", "csv",
    "RecordingCBuilding")

SENSORS = {
    "Velodyne Puck":  "velodyne",
    "Blickfeld Cube": "blickfeld",
    "Radar (TI)":     "radar",
}

# Histogram parameters
BINS        = 30
DIST_RANGE  = (0, 25)   # metres – matches the plot axis range in the slides
ALPHA       = 0.65
# ──────────────────────────────────────────────


# ── helpers ───────────────────────────────────

def load_all_frames(scenario_root: str, sensor_folder: str) -> np.ndarray:
    """
    Load every CSV file in <scenario_root>/<sensor_folder>/ and stack the
    points into a single (N, ≥3) array.  Returns an empty array if the
    directory does not exist.
    """
    folder = os.path.join(scenario_root, sensor_folder)
    if not os.path.isdir(folder):
        print(f"  [WARN] folder not found: {folder}")
        return np.empty((0, 3))

    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        print(f"  [WARN] no CSV files in: {folder}")
        return np.empty((0, 3))

    frames = []
    for f in files:
        try:
            data = np.loadtxt(f)
            if data.ndim == 1:          # single-point frame (edge case)
                data = data[np.newaxis, :]
            if data.shape[0] > 0:
                frames.append(data)
        except Exception as e:
            print(f"  [WARN] could not load {f}: {e}")

    if not frames:
        return np.empty((0, 3))

    return np.vstack(frames)


def euclidean_distance(points: np.ndarray) -> np.ndarray:
    """Compute ||[x,y,z]|| for every row in points."""
    return np.sqrt(np.sum(points[:, :3] ** 2, axis=1))


def summary_stats(label: str, points: np.ndarray):
    """Print a short statistical summary to the console."""
    if points.shape[0] == 0:
        print(f"  {label}: NO DATA")
        return
    dist = euclidean_distance(points)
    print(f"  {label}:")
    print(f"    # points   : {points.shape[0]:>10,}")
    print(f"    dist mean  : {dist.mean():>10.3f} m")
    print(f"    dist median: {np.median(dist):>10.3f} m")
    print(f"    dist max   : {dist.max():>10.3f} m")
    if points.shape[1] >= 4:
        intensity = points[:, 3]
        print(f"    intens mean: {intensity.mean():>10.3f}")
        print(f"    intens med : {np.median(intensity):>10.3f}")


# ── main analysis ─────────────────────────────

def analyse_fog_influence():
    fig = plt.figure(figsize=(16, 5 * len(SENSORS)))
    gs  = gridspec.GridSpec(len(SENSORS), 2, figure=fig,
                            hspace=0.45, wspace=0.35)

    for row_idx, (sensor_label, sensor_dir) in enumerate(SENSORS.items()):

        print(f"\n{'='*60}")
        print(f"Sensor: {sensor_label}  (folder: {sensor_dir})")
        print(f"{'='*60}")

        pts_clear = load_all_frames(SCENARIO_CLEAR, sensor_dir)
        pts_fog   = load_all_frames(SCENARIO_FOG,   sensor_dir)

        print("\nSummary statistics:")
        summary_stats("CLEAR", pts_clear)
        summary_stats("FOG  ", pts_fog)

        # ── distance histograms ────────────────
        ax_hist = fig.add_subplot(gs[row_idx, 0])

        for pts, color, lbl in [
            (pts_clear, "royalblue", "Clear"),
            (pts_fog,   "tomato",    "Fog"),
        ]:
            if pts.shape[0] > 0:
                dist = euclidean_distance(pts)
                ax_hist.hist(dist, bins=BINS, range=DIST_RANGE,
                             color=color, alpha=ALPHA, label=lbl,
                             edgecolor="white", linewidth=0.4)

        ax_hist.set_title(f"{sensor_label}\nDistance distribution",
                          fontsize=11, fontweight="bold")
        ax_hist.set_xlabel("Distance from sensor [m]")
        ax_hist.set_ylabel("Number of points")
        ax_hist.legend()
        ax_hist.grid(axis="y", alpha=0.3)

        # ── intensity histograms (if available) ──
        ax_int = fig.add_subplot(gs[row_idx, 1])
        has_intensity = (pts_clear.shape[1] >= 4 or
                         pts_fog.shape[1]   >= 4)

        if has_intensity:
            for pts, color, lbl in [
                (pts_clear, "royalblue", "Clear"),
                (pts_fog,   "tomato",    "Fog"),
            ]:
                if pts.shape[0] > 0 and pts.shape[1] >= 4:
                    ax_int.hist(pts[:, 3], bins=BINS,
                                color=color, alpha=ALPHA, label=lbl,
                                edgecolor="white", linewidth=0.4)

            ax_int.set_title(f"{sensor_label}\nReflection intensity distribution",
                             fontsize=11, fontweight="bold")
            ax_int.set_xlabel("Intensity (reflection strength)")
            ax_int.set_ylabel("Number of points")
            ax_int.legend()
            ax_int.grid(axis="y", alpha=0.3)
        else:
            ax_int.text(0.5, 0.5, "No intensity column\nin this sensor's CSV",
                        ha="center", va="center", fontsize=12,
                        transform=ax_int.transAxes)
            ax_int.set_title(f"{sensor_label}\nReflection intensity",
                             fontsize=11, fontweight="bold")
            ax_int.axis("off")

    fig.suptitle(
        "Task 1 – Influence of Fog on LiDAR & Radar Sensors\n"
        "RWU Dataset  |  c_building_pedestrian_clear vs _fog",
        fontsize=13, fontweight="bold", y=1.01
    )

    out_path = "task1_fog_influence.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved to: {out_path}")
    plt.show()


# ── Bird's Eye View scatter for one frame ─────

def plot_bev_comparison(frame_idx: int = 0):
    """
    Quick visual sanity-check: plot the BEV (x-y plane) of a single
    frame side-by-side for clear and foggy conditions per sensor.
    """
    sensor_items = list(SENSORS.items())
    n = len(sensor_items)
    fig, axes = plt.subplots(n, 2, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for row, (sensor_label, sensor_dir) in enumerate(sensor_items):
        for col, (scenario, title_sfx) in enumerate([
            (SCENARIO_CLEAR, "Clear"),
            (SCENARIO_FOG,   "Fog"),
        ]):
            folder = os.path.join(scenario, sensor_dir)
            files  = sorted(glob.glob(os.path.join(folder, "*.csv")))
            ax = axes[row, col]

            if not files or frame_idx >= len(files):
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes)
                ax.set_title(f"{sensor_label} – {title_sfx}")
                continue

            try:
                pts = np.loadtxt(files[frame_idx])
                if pts.ndim == 1:
                    pts = pts[np.newaxis, :]
                color_val = pts[:, 3] if pts.shape[1] >= 4 else "steelblue"
                sc = ax.scatter(pts[:, 0], pts[:, 1],
                                c=color_val, s=1.5, cmap="rainbow",
                                vmin=0 if pts.shape[1] >= 4 else None,
                                vmax=255 if pts.shape[1] >= 4 else None)
                if pts.shape[1] >= 4:
                    plt.colorbar(sc, ax=ax, label="Intensity")
            except Exception as e:
                ax.text(0.5, 0.5, str(e), ha="center", va="center",
                        transform=ax.transAxes, fontsize=7)

            ax.set_xlim(-20, 20)
            ax.set_ylim(-20, 20)
            ax.set_aspect("equal")
            ax.set_title(f"{sensor_label} – {title_sfx}  (frame {frame_idx})",
                         fontsize=10, fontweight="bold")
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.grid(alpha=0.3)

    fig.suptitle("Bird's Eye View – Clear vs Fog (single frame)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    bev_path = "task1_bev_comparison.png"
    plt.savefig(bev_path, dpi=150, bbox_inches="tight")
    print(f"BEV plot saved to: {bev_path}")
    plt.show()


# ── entry point ───────────────────────────────

if __name__ == "__main__":
    print("Task 1 – Fog Influence Analysis")
    print("Lidar and Radar Systems | Prof. Dr. Stefan Elser | RWU\n")

    # ── Main histogram / statistics analysis
    analyse_fog_influence()

    # ── Optional: Bird's Eye View of frame 0
    plot_bev_comparison(frame_idx=0)

    # ──────────────────────────────────────────
    # INTERPRETATION (to be discussed in the test)
    # ──────────────────────────────────────────
    print("""
    ─────────────────────────────────────────────────────────
    EXPECTED FINDINGS & PHYSICAL EXPLANATION
    ─────────────────────────────────────────────────────────
    Velodyne Puck (rotating LiDAR, 905 nm):
      • Fog water-droplets scatter near-infrared laser pulses
        → energy is attenuated before reaching distant objects
        → fewer long-range points (missing scan lines)
        → spurious close-range returns from fog droplets themselves
        → mean distance DECREASES; total point count may change

    Blickfeld Cube 1 (solid-state LiDAR, 905 nm):
      • Same scattering mechanism as Velodyne
      • Point count at close range INCREASES (fog returns)
      • Intensity (4th column) drops significantly because most
        photons are scattered before completing the round-trip
      • Long-range detections disappear or become unreliable

    Radar MMWCAS-RF-EVM (76–81 GHz mmWave):
      • Radar wavelength (≈4 mm) >> fog droplet diameter (5–100 µm)
      • Mie / geometric scattering is negligible at 77 GHz
      • Point count and range distribution remain virtually UNCHANGED
      • This is the key advantage of radar in adverse weather!
    ─────────────────────────────────────────────────────────
    """)
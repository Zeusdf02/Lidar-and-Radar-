"""
Task 2: Sensor Fusion
======================


Goal:
  Fuse the three sensors (Velodyne, Blickfeld, Radar) into one unified
  point cloud and visualise the result alongside ground-truth bounding
  boxes (labels).  This demonstrates LOW-LEVEL FUSION - the simplest
  fusion strategy where raw point clouds are merged directly in the
  shared coordinate system before any further processing.

What this script does:
  1. Load one frame of data from all three sensors + labels
  2. Visualise each sensor separately in 3D (Plotly, interactive)
  3. Visualise all three sensors FUSED together in 3D with bounding boxes
  4. Show a Bird's Eye View (BEV) 2D comparison: each sensor + fused
  5. Print statistics: how many points each sensor contributes to the
     fused cloud, and the distance of each labelled object

Dataset folder structure expected:
  D:/RWUDataset/RWUDataset/ParkingSlot/csv/RecordingParkingSlot/
      velodyne/   000000.csv  000001.csv  ...   (x, y, z, intensity)
      blickfeld/  000000.csv  000001.csv  ...   (x, y, z, intensity)
      radar/      000000.csv  000001.csv  ...   (x, y, z, ...)
      labels/     000000.csv  000001.csv  ...   (x, y, z, l, w, h, angle)
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation as R

# ==============================================================================
#  PATH  -  folder that contains velodyne/, blickfeld/, radar/, labels/
# ==============================================================================
ROOT_PARKING = r"D:\RWUDataset\RWUDataset\ParkingSlot\csv\RecordingParkingSlot"

# Frame index to visualise (0 to 999)
FRAME_IDX = 0

# Sensor sub-folders
DIR_VELODYNE  = os.path.join(ROOT_PARKING, "velodyne")
DIR_BLICKFELD = os.path.join(ROOT_PARKING, "blickfeld")
DIR_RADAR     = os.path.join(ROOT_PARKING, "radar")
DIR_LABELS    = os.path.join(ROOT_PARKING, "labels")

# Colours used consistently throughout all plots
COLOR_VELODYNE  = "royalblue"
COLOR_BLICKFELD = "limegreen"
COLOR_RADAR     = "orange"
COLOR_BBOX      = "red"

# Plotly 3-D axis range in metres
AXIS_RANGE = [-25, 25]
# ==============================================================================


# ==============================================================================
#  CLASS: Object3d   (taken directly from HowTORWUDataset.py)
# ==============================================================================
class Object3d:
    """
    Represents one labelled 3-D object.

    A label CSV row contains 7 values:
        [x, y, z, length, width, height, angle]
    where (x, y, z) is the box centre, and angle is the yaw in radians.

    The get_bbox() method computes the 8 corners of the rotated box.
    """

    def __init__(self, label):
        self.w     = label[3]                        # width
        self.l     = label[4]                        # length
        self.h     = label[5]                        # height
        self.t     = (label[0], label[1], label[2]) # centre (x, y, z)
        self.angle = label[6]                        # yaw angle (radians)

        # Euclidean distance from sensor origin to box centre
        self.distance = np.sqrt(np.sum(np.square(self.t)))

        # Compute and store the 8 corner points of the bounding box
        self.bbox = self.get_bbox()

    def get_bbox(self):
        """
        Compute the 8 corners of the 3-D bounding box in world coordinates.
        Steps:
          1. Define 8 corners in the LOCAL frame (box at origin, no rotation)
          2. Apply yaw rotation matrix
          3. Translate to world centre self.t
        Returns array of shape (8, 3).
        """
        center    = np.array(self.t)
        dimension = np.array([self.l, self.w, self.h])

        # Slightly enlarge to avoid visual overlap issues
        w = dimension[0] + 0.1
        l = dimension[1] + 0.1
        h = dimension[2]

        # 8 corners in local frame (no rotation yet)
        x_corners = [-w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2,  w/2]
        y_corners = [ l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2,  l/2]
        z_corners = [ h/2,  h/2,  h/2,  h/2, -h/2, -h/2, -h/2, -h/2]

        # Rotation matrix for yaw angle around z-axis
        rotation_matrix = R.from_euler("xyz", [0, 0, self.angle]).as_matrix()

        # Stack into (3, 8), rotate, then translate
        bbox = np.vstack([x_corners, y_corners, z_corners])  # (3, 8)
        bbox = np.dot(rotation_matrix, bbox)                  # (3, 8) rotated
        bbox = bbox + center[:, np.newaxis]                   # (3, 8) translated

        return np.transpose(bbox)                             # (8, 3)


def make_objects(label_data):
    """
    Convert a 2-D label array (one row per object) into a list of Object3d.
    Handles both single-object frames (1-D array) and multi-object frames.
    """
    if label_data.ndim == 1:
        label_data = label_data[np.newaxis, :]
    return [Object3d(row) for row in label_data]


# ==============================================================================
#  DATA LOADING
# ==============================================================================

def load_frame(directory, frame_idx):
    """
    Load one CSV frame from a sensor directory.
    Returns NumPy array of shape (N, cols).
    Returns empty (0, 3) array if the file does not exist.
    """
    filepath = os.path.join(directory, f"{frame_idx:06d}.csv")

    if not os.path.isfile(filepath):
        print(f"  [WARN] file not found: {filepath}")
        return np.empty((0, 3))

    try:
        data = np.loadtxt(filepath)
        if data.ndim == 1:
            data = data[np.newaxis, :]
        return data
    except Exception as e:
        print(f"  [WARN] could not load {filepath}: {e}")
        return np.empty((0, 3))


def verify_paths():
    """Check all required directories exist before running analysis."""
    print("\n-- Path verification ----------------------------------------")
    for name, path in [
        ("Velodyne  dir", DIR_VELODYNE),
        ("Blickfeld dir", DIR_BLICKFELD),
        ("Radar     dir", DIR_RADAR),
        ("Labels    dir", DIR_LABELS),
    ]:
        exists = os.path.isdir(path)
        count  = len(glob.glob(os.path.join(path, "*.csv"))) if exists else 0
        status = f"OK  ({count} files)" if exists else "NOT FOUND"
        print(f"  {name}: {status}")
        print(f"           {path}")
    print("-------------------------------------------------------------\n")


# ==============================================================================
#  SENSOR FUSION  -  Low-level (early) fusion
# ==============================================================================

def fuse_point_clouds(velodyne, blickfeld, radar):
    """
    LOW-LEVEL FUSION: stack the three point clouds vertically.

    All sensors share the same coordinate system (pre-calibrated in the
    RWU dataset), so we directly concatenate the (x, y, z) columns.

    Returns:
        fused         - (N_total, 3) array of all xyz points combined
        sensor_labels - (N_total,)   integer sensor ID per point
                        0 = Velodyne, 1 = Blickfeld, 2 = Radar
    """
    # Keep only x, y, z columns
    v = velodyne[:, :3]  if velodyne.shape[0]  > 0 else np.empty((0, 3))
    b = blickfeld[:, :3] if blickfeld.shape[0] > 0 else np.empty((0, 3))
    r = radar[:, :3]     if radar.shape[0]     > 0 else np.empty((0, 3))

    # Stack all points into one array
    fused = np.vstack([v, b, r])

    # Integer label for each point: which sensor did it come from?
    sensor_labels = np.concatenate([
        np.zeros(v.shape[0],  dtype=int),   # 0 = Velodyne
        np.ones(b.shape[0],   dtype=int),   # 1 = Blickfeld
        np.full(r.shape[0], 2, dtype=int),  # 2 = Radar
    ])

    return fused, sensor_labels


def print_fusion_stats(velodyne, blickfeld, radar, fused, objects):
    """Print a summary table of the fusion result to the console."""
    total = fused.shape[0]
    print("\n" + "=" * 55)
    print("  SENSOR FUSION STATISTICS")
    print("=" * 55)
    print(f"  Velodyne  points : {velodyne.shape[0]:>6,}  "
          f"({100 * velodyne.shape[0]  / max(total, 1):.1f}%)")
    print(f"  Blickfeld points : {blickfeld.shape[0]:>6,}  "
          f"({100 * blickfeld.shape[0] / max(total, 1):.1f}%)")
    print(f"  Radar     points : {radar.shape[0]:>6,}  "
          f"({100 * radar.shape[0]     / max(total, 1):.1f}%)")
    print(f"  {'─' * 40}")
    print(f"  FUSED total      : {total:>6,}  (100%)")
    print()
    print(f"  Labelled objects in this frame: {len(objects)}")
    for idx, obj in enumerate(objects):
        print(f"    Object {idx + 1}: "
              f"centre=({obj.t[0]:.2f}, {obj.t[1]:.2f}, {obj.t[2]:.2f})  "
              f"dist={obj.distance:.2f} m  "
              f"size=({obj.l:.2f} x {obj.w:.2f} x {obj.h:.2f} m)")
    print("=" * 55 + "\n")


# ==============================================================================
#  PLOTLY 3-D VISUALISATION  (interactive, opens in browser)
# ==============================================================================

def make_plotly_layout(title):
    """Return a standard Plotly 3-D layout with equal cubic axes."""
    return go.Layout(
        title=dict(text=title, font=dict(size=14)),
        scene=dict(
            xaxis=dict(range=AXIS_RANGE, title="x [m]"),
            yaxis=dict(range=AXIS_RANGE, title="y [m]"),
            zaxis=dict(range=AXIS_RANGE, title="z [m]"),
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )


def bbox_to_plotly_lines(bbox, color="red"):
    """
    Convert the 8 corners of a bounding box (shape 8x3) into a Plotly
    Scatter3d trace that draws all 12 edges of the box.
    None values create line breaks so separate edges are not connected.
    """
    edge_pairs = [
        [4, 5], [5, 6], [6, 7], [7, 4],   # bottom face
        [0, 1], [1, 2], [2, 3], [3, 0],   # top face
        [0, 4], [1, 5], [2, 6], [3, 7],   # vertical edges
    ]

    x_lines, y_lines, z_lines = [], [], []
    for i, j in edge_pairs:
        x_lines += [bbox[i, 0], bbox[j, 0], None]
        y_lines += [bbox[i, 1], bbox[j, 1], None]
        z_lines += [bbox[i, 2], bbox[j, 2], None]

    return go.Scatter3d(
        x=x_lines, y=y_lines, z=z_lines,
        mode="lines",
        line=dict(color=color, width=3),
        name="Bounding Box",
        showlegend=False,
    )


def plot_3d_individual(velodyne, blickfeld, radar, objects):
    """
    Show each sensor separately in its own Plotly 3-D figure.
    Bounding boxes are drawn on every figure for reference.
    """
    datasets = [
        (velodyne,  COLOR_VELODYNE,  "Velodyne Puck"),
        (blickfeld, COLOR_BLICKFELD, "Blickfeld Cube"),
        (radar,     COLOR_RADAR,     "Radar (TI)"),
    ]

    for pts, color, name in datasets:
        traces = []

        if pts.shape[0] > 0:
            # Colour by intensity if 4th column exists, else flat colour
            if pts.shape[1] >= 4:
                point_color = pts[:, 3]
                colorscale  = "rainbow"
                showscale   = True
            else:
                point_color = color
                colorscale  = None
                showscale   = False

            traces.append(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="markers",
                marker=dict(
                    size=2,
                    color=point_color,
                    colorscale=colorscale,
                    showscale=showscale,
                    colorbar=dict(title="Intensity") if showscale else None,
                ),
                name=name,
            ))

        # Bounding boxes from label file
        for obj in objects:
            traces.append(bbox_to_plotly_lines(obj.bbox, color=COLOR_BBOX))

        fig = go.Figure(
            data=traces,
            layout=make_plotly_layout(
                f"Task 2 - Sensor Fusion | {name} only "
                f"(frame {FRAME_IDX}) | {pts.shape[0]} points"
            ),
        )
        fig.show()


def plot_3d_fused(velodyne, blickfeld, radar, fused, sensor_labels, objects):
    """
    Show all three sensors fused in one Plotly 3-D figure.
    Each sensor keeps its own colour so contributions are still visible.
    Bounding boxes are drawn in red.
    """
    traces = []

    for pts, color, name, sid in [
        (velodyne,  COLOR_VELODYNE,  "Velodyne",  0),
        (blickfeld, COLOR_BLICKFELD, "Blickfeld", 1),
        (radar,     COLOR_RADAR,     "Radar",     2),
    ]:
        mask = sensor_labels == sid
        if mask.sum() > 0:
            p = fused[mask]
            traces.append(go.Scatter3d(
                x=p[:, 0], y=p[:, 1], z=p[:, 2],
                mode="markers",
                marker=dict(size=2, color=color, opacity=0.7),
                name=name,
            ))

    # Bounding boxes
    for obj in objects:
        traces.append(bbox_to_plotly_lines(obj.bbox, color=COLOR_BBOX))

    fig = go.Figure(
        data=traces,
        layout=make_plotly_layout(
            f"Task 2 - Sensor Fusion | ALL SENSORS FUSED "
            f"(frame {FRAME_IDX}) | {fused.shape[0]} total points"
        ),
    )
    fig.show()


# ==============================================================================
#  MATPLOTLIB 2-D BIRD'S EYE VIEW  (BEV)
# ==============================================================================

def draw_bbox_bev(ax, obj, color="red"):
    """
    Draw the 2-D footprint of a bounding box (top-down / BEV projection)
    onto a Matplotlib axes.
    Uses the bottom 4 corners (indices 4-7) projected to x-y plane.
    """
    bottom   = obj.bbox[4:8, :2]            # (4, 2) - x and y of bottom face
    polygon  = np.vstack([bottom, bottom[0]])  # close the polygon
    ax.plot(polygon[:, 0], polygon[:, 1],
            color=color, linewidth=2, zorder=5)
    ax.plot(obj.t[0], obj.t[1], "x",
            color=color, markersize=6, markeredgewidth=2, zorder=6)


def plot_bev(velodyne, blickfeld, radar, fused, sensor_labels, objects):
    """
    2-D Bird's Eye View layout (2 rows x 3 cols):
      Row 0: Velodyne only | Blickfeld only | Radar only
      Row 1: All fused     | Fused + boxes  | Point count bar chart
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # ── Row 0: Individual sensors ─────────────────────────────────────────
    for pts, color, name, ax in [
        (velodyne,  COLOR_VELODYNE,  "Velodyne Puck",  axes[0, 0]),
        (blickfeld, COLOR_BLICKFELD, "Blickfeld Cube", axes[0, 1]),
        (radar,     COLOR_RADAR,     "Radar (TI)",     axes[0, 2]),
    ]:
        if pts.shape[0] > 0:
            if pts.shape[1] >= 4:
                sc = ax.scatter(pts[:, 0], pts[:, 1],
                                c=pts[:, 3], s=1.5,
                                cmap="rainbow", vmin=0, vmax=255, alpha=0.7)
                plt.colorbar(sc, ax=ax, label="Intensity", shrink=0.8)
            else:
                ax.scatter(pts[:, 0], pts[:, 1], c=color, s=3, alpha=0.7)
        else:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, color="grey", fontsize=12)

        ax.set_xlim(-20, 20)
        ax.set_ylim(-20, 20)
        ax.set_aspect("equal")
        ax.set_title(f"{name}\n{pts.shape[0]} points",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.grid(alpha=0.25)

    # ── Row 1, Col 0: Fused cloud ─────────────────────────────────────────
    ax_fused = axes[1, 0]
    for sid, color, name in [
        (0, COLOR_VELODYNE,  "Velodyne"),
        (1, COLOR_BLICKFELD, "Blickfeld"),
        (2, COLOR_RADAR,     "Radar"),
    ]:
        mask = sensor_labels == sid
        if mask.sum() > 0:
            p = fused[mask]
            ax_fused.scatter(p[:, 0], p[:, 1],
                             c=color, s=1.5, alpha=0.6, label=name)

    ax_fused.set_xlim(-20, 20)
    ax_fused.set_ylim(-20, 20)
    ax_fused.set_aspect("equal")
    ax_fused.set_title(f"All Sensors FUSED\n{fused.shape[0]} total points",
                       fontsize=11, fontweight="bold")
    ax_fused.set_xlabel("x [m]")
    ax_fused.set_ylabel("y [m]")
    ax_fused.legend(fontsize=9, loc="upper right")
    ax_fused.grid(alpha=0.25)

    # ── Row 1, Col 1: Fused + bounding boxes ─────────────────────────────
    ax_bb = axes[1, 1]
    for sid, color, name in [
        (0, COLOR_VELODYNE,  "Velodyne"),
        (1, COLOR_BLICKFELD, "Blickfeld"),
        (2, COLOR_RADAR,     "Radar"),
    ]:
        mask = sensor_labels == sid
        if mask.sum() > 0:
            p = fused[mask]
            ax_bb.scatter(p[:, 0], p[:, 1],
                          c=color, s=1.5, alpha=0.6, label=name)

    for obj in objects:
        draw_bbox_bev(ax_bb, obj, color=COLOR_BBOX)

    ax_bb.set_xlim(-20, 20)
    ax_bb.set_ylim(-20, 20)
    ax_bb.set_aspect("equal")
    ax_bb.set_title(f"Fused + Bounding Boxes\n{len(objects)} labelled objects",
                    fontsize=11, fontweight="bold")
    ax_bb.set_xlabel("x [m]")
    ax_bb.set_ylabel("y [m]")
    handles = [
        mpatches.Patch(color=COLOR_VELODYNE,  label="Velodyne"),
        mpatches.Patch(color=COLOR_BLICKFELD, label="Blickfeld"),
        mpatches.Patch(color=COLOR_RADAR,     label="Radar"),
        mpatches.Patch(color=COLOR_BBOX,      label="Bounding Box"),
    ]
    ax_bb.legend(handles=handles, fontsize=9, loc="upper right")
    ax_bb.grid(alpha=0.25)

    # ── Row 1, Col 2: Point count bar chart ──────────────────────────────
    ax_bar = axes[1, 2]
    names  = ["Velodyne", "Blickfeld", "Radar"]
    counts = [velodyne.shape[0], blickfeld.shape[0], radar.shape[0]]
    colors = [COLOR_VELODYNE, COLOR_BLICKFELD, COLOR_RADAR]

    bars = ax_bar.bar(names, counts, color=colors,
                      edgecolor="white", linewidth=0.8, width=0.5)

    for bar, count in zip(bars, counts):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            f"{count:,}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax_bar.set_title("Point Count per Sensor\n(contribution to fused cloud)",
                     fontsize=11, fontweight="bold")
    ax_bar.set_ylabel("Number of points")
    ax_bar.set_ylim(0, max(counts) * 1.15 if max(counts) > 0 else 1)
    ax_bar.grid(axis="y", alpha=0.3)

    fig.suptitle(
        f"Task 2 - Sensor Fusion | RWU Dataset | "
        f"ParkingSlot | Frame {FRAME_IDX}",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    out = "task2_sensor_fusion_bev.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  BEV plot saved -> {out}")
    plt.show()


# ==============================================================================
#  ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Task 2 - Sensor Fusion")
    print("  Lidar and Radar Systems | Prof. Dr. Stefan Elser | RWU")
    print("=" * 60)

    # Step 0: verify all paths exist
    verify_paths()

    # Step 1: load one frame from all sensors and labels
    print(f"Loading frame {FRAME_IDX:06d} ...")
    velodyne  = load_frame(DIR_VELODYNE,  FRAME_IDX)
    blickfeld = load_frame(DIR_BLICKFELD, FRAME_IDX)
    radar     = load_frame(DIR_RADAR,     FRAME_IDX)
    label_raw = load_frame(DIR_LABELS,    FRAME_IDX)

    print(f"  Velodyne  : {velodyne.shape[0]:>5} points, "
          f"{velodyne.shape[1]} columns")
    print(f"  Blickfeld : {blickfeld.shape[0]:>5} points, "
          f"{blickfeld.shape[1]} columns")
    print(f"  Radar     : {radar.shape[0]:>5} points, "
          f"{radar.shape[1]} columns")
    print(f"  Labels    : {label_raw.shape[0]:>5} objects")

    # Step 2: build Object3d bounding boxes from label data
    objects = make_objects(label_raw) if label_raw.shape[0] > 0 else []
    if not objects:
        print("  [WARN] No label data found for this frame.")

    # Step 3: fuse all three point clouds into one (low-level fusion)
    fused, sensor_labels = fuse_point_clouds(velodyne, blickfeld, radar)

    # Step 4: print statistics
    print_fusion_stats(velodyne, blickfeld, radar, fused, objects)

    # Step 5: interactive 3-D plots per sensor (opens in browser)
    print("Opening 3-D individual sensor plots (Plotly) ...")
    plot_3d_individual(velodyne, blickfeld, radar, objects)

    # Step 6: interactive 3-D fused plot (opens in browser)
    print("Opening 3-D fused plot (Plotly) ...")
    plot_3d_fused(velodyne, blickfeld, radar, fused, sensor_labels, objects)

    # Step 7: 2-D Bird's Eye View saved as PNG
    print("Generating Bird's Eye View comparison plot ...")
    plot_bev(velodyne, blickfeld, radar, fused, sensor_labels, objects)

    print("""
=============================================================
 INTERPRETATION - Sensor Fusion (Task 2)
=============================================================

 What is Sensor Fusion?
 -----------------------
 Sensor fusion combines data from multiple sensors into one
 unified representation, exploiting the strengths of each
 sensor while compensating for its individual weaknesses.

 Fusion levels (from the slides):
   LOW-LEVEL   (early)  - raw point clouds merged directly
   FEATURE-LEVEL (mid)  - features extracted first, then fused
   HIGH-LEVEL  (late)   - each sensor detects objects first,
                          then the detections are merged

 This script implements LOW-LEVEL FUSION: all three point
 clouds are stacked in the shared coordinate system.

 Why fuse these three sensors?
 ------------------------------
 Velodyne Puck  (rotating LiDAR, 16 scan lines):
   + 360 degree FOV, dense horizontal ring scans
   + Accurate x, y, z range measurements
   - Only 16 vertical scan lines (low vertical resolution)
   - Strongly degraded by fog (Task 1 result)

 Blickfeld Cube (solid-state LiDAR, 70x30 deg FOV):
   + High spatial resolution within its forward FOV
   + Dense point cloud in front of the robot
   - Limited field of view (not 360 degrees)
   - Also degraded by fog

 Radar MMWCAS-RF-EVM (77 GHz mmWave):
   + Works in fog, rain, dust (Task 1 result)
   + Measures radial velocity via Doppler effect
   - Very sparse point cloud per frame
   - Lower spatial resolution than LiDAR

 Fusion benefit:
   The fused cloud is denser and more complete than any single
   sensor alone.  Radar adds weather-robust points that LiDAR
   loses in fog.  Bounding box labels allow evaluation of how
   many fused points fall inside each annotated object.
=============================================================
""")
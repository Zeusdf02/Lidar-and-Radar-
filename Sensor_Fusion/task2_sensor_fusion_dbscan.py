"""
Task 2: Sensor Fusion - LiDAR + Camera 3D Object Detector
==========================================================

Goals:
1. Calculate sub-pointclouds of each car detection via YOLO instance segmentation + LiDAR projection
2. Evaluate and improve the 3D object detector using ground-truth 3D bounding boxes
3. Calculate distance for each detected car and compare to ground-truth

CHANGE: Bleed-out filter replaced with DBSCAN clustering to isolate the
        dominant foreground cluster in each YOLO sub-cloud.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────────────────────────────────────
import os
import glob
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")           # headless – change to "TkAgg" for live windows
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from sklearn.cluster import DBSCAN               # ← NEW

# ── YOLO (ultralytics) ──────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics not installed.  Install with:  pip install ultralytics")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
DATASET_ROOT  = r"D:\KITTI-Selection_incl_LiDAR_2026"
CALIB_DIR     = os.path.join(DATASET_ROOT, "data_object_calib",  "training", "calib")
IMAGE_DIR     = os.path.join(DATASET_ROOT, "data_object_image_2", "training", "image_2")
LABEL_DIR     = os.path.join(DATASET_ROOT, "data_object_label_2", "training", "label_2")
VELODYNE_DIR  = os.path.join(DATASET_ROOT, "data_object_velodyne", "training", "velodyne")

OUTPUT_DIR    = r"D:\KITTI_Task2_Results2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

YOLO_MODEL    = "yolov8n-seg.pt"   # nano-seg; swap for yolov8m-seg.pt for better accuracy
COCO_CAR_ID   = 2                  # COCO class id for 'car'
MIN_CONF      = 0.25               # YOLO confidence threshold
INSIDE_RATIO_THRESH = 0.30         # ≥ 30 % inside GT BB → count as correct detection

# ── DBSCAN hyperparameters ───────────────────────────────────────────────────
# eps   : neighbourhood radius in metres (camera frame).
#         Cars are compact objects; 0.5 m works well for typical KITTI scenes.
#         Increase to 0.8–1.0 m if you miss sparse far-away cars.
# min_samples : minimum points to form a core point.
#         Set low (3–5) because sub-clouds can be sparse after masking.
DBSCAN_EPS         = 0.5   # metres
DBSCAN_MIN_SAMPLES = 3     # minimum points per core point
# Strategy for choosing the "car cluster" from multiple DBSCAN clusters:
#   "largest"  → pick the cluster with the most points
#   "closest"  → pick the cluster whose centroid is closest to the camera
DBSCAN_SELECT      = "largest"

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

def load_calib(scene_id: str) -> dict:
    """Parse a KITTI calibration file and return projection / rotation matrices."""
    path = os.path.join(CALIB_DIR, f"{scene_id}.txt")
    data = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            data[key.strip()] = np.array([float(x) for x in val.split()])

    P2    = data["P2"].reshape(3, 4)
    R0_raw = data["R0_rect"]
    if R0_raw.size == 9:
        R0 = R0_raw.reshape(3, 3)
    else:
        R0 = R0_raw.reshape(4, 4)[:3, :3]
    Tr_raw = data.get("Tr_velo_to_cam", data.get("Tr_velo_cam"))
    Tr = Tr_raw.reshape(3, 4)

    return {"P2": P2, "R0": R0, "Tr": Tr}


def velo_to_cam(points_xyz: np.ndarray, calib: dict) -> np.ndarray:
    """Transform N×3 velodyne points to camera (rectified) frame  →  N×3."""
    Tr = calib["Tr"]
    R0 = calib["R0"]
    N  = points_xyz.shape[0]
    ones = np.ones((N, 1))
    pts_hom  = np.hstack([points_xyz, ones])
    cam_raw  = (Tr @ pts_hom.T).T
    cam_rect = (R0 @ cam_raw.T).T
    return cam_rect


def cam_to_image(points_cam: np.ndarray, calib: dict):
    """Project N×3 camera-frame points to image pixels  →  (u, v) N×2, depth N."""
    P2   = calib["P2"]
    N    = points_cam.shape[0]
    ones = np.ones((N, 1))
    pts_hom = np.hstack([points_cam, ones])
    uvw   = (P2 @ pts_hom.T).T
    depth = uvw[:, 2]
    u = uvw[:, 0] / (depth + 1e-9)
    v = uvw[:, 1] / (depth + 1e-9)
    return np.stack([u, v], axis=1), depth


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: VELODYNE
# ─────────────────────────────────────────────────────────────────────────────

def load_velodyne(scene_id: str) -> np.ndarray:
    """Load a KITTI .bin file and return N×4 array  [x, y, z, intensity]."""
    path = os.path.join(VELODYNE_DIR, f"{scene_id}.bin")
    pts  = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    return pts


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: LABELS / GROUND TRUTH
# ─────────────────────────────────────────────────────────────────────────────

def load_labels(scene_id: str) -> list:
    """
    Parse a KITTI label file.

    KITTI label format (space-separated):
      type  truncated  occluded  alpha  x1 y1 x2 y2  h w l  x y z  ry  [score]

    3-D bounding box is given in camera coordinates:
      (x, y, z)  = location of the *bottom centre* of the box
      (h, w, l)  = height, width, length
      ry         = rotation around Y-axis (yaw)
    """
    path = os.path.join(LABEL_DIR, f"{scene_id}.txt")
    objects = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            obj = {
                "type":      parts[0],
                "truncated": float(parts[1]),
                "occluded":  int(parts[2]),
                "alpha":     float(parts[3]),
                "bbox2d":    np.array([float(x) for x in parts[4:8]]),
                "h":         float(parts[8]),
                "w":         float(parts[9]),
                "l":         float(parts[10]),
                "loc":       np.array([float(x) for x in parts[11:14]]),
                "ry":        float(parts[14]),
            }
            objects.append(obj)
    return objects


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: 3-D BOUNDING BOX CORNERS
# ─────────────────────────────────────────────────────────────────────────────

def get_3d_box_corners(obj: dict) -> np.ndarray:
    """Return the 8 corners of the 3-D bounding box in camera coordinates."""
    h, w, l = obj["h"], obj["w"], obj["l"]
    ry       = obj["ry"]
    cx, cy_bottom, cz = obj["loc"]

    cos_ry, sin_ry = np.cos(ry), np.sin(ry)
    R = np.array([[ cos_ry, 0, sin_ry],
                  [ 0,      1, 0     ],
                  [-sin_ry, 0, cos_ry]])

    x_c = [ l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2]
    y_c = [-h/2, -h/2, -h/2, -h/2,  h/2,  h/2,  h/2,  h/2]
    z_c = [ w/2, -w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2]
    corners_local = np.vstack([x_c, y_c, z_c])

    corners_cam = (R @ corners_local).T
    corners_cam += np.array([cx, cy_bottom - h/2, cz])
    return corners_cam


def point_in_3d_box(pts_cam: np.ndarray, obj: dict) -> np.ndarray:
    """Boolean mask: which camera-frame points fall inside the 3-D BB."""
    h, w, l = obj["h"], obj["w"], obj["l"]
    ry       = obj["ry"]
    cx, cy_bottom, cz = obj["loc"]
    cy_centre = cy_bottom - h / 2

    cos_ry, sin_ry = np.cos(ry), np.sin(ry)
    R = np.array([[ cos_ry, 0, sin_ry],
                  [ 0,      1, 0     ],
                  [-sin_ry, 0, cos_ry]])

    shifted = pts_cam - np.array([cx, cy_centre, cz])
    local   = (R.T @ shifted.T).T

    mask = (
        (np.abs(local[:, 0]) <= l / 2) &
        (np.abs(local[:, 1]) <= h / 2) &
        (np.abs(local[:, 2]) <= w / 2)
    )
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# NEW: DBSCAN BLEED-OUT FILTER
# ─────────────────────────────────────────────────────────────────────────────

def dbscan_filter(sub_cam: np.ndarray, sub_velo: np.ndarray,
                  eps: float = DBSCAN_EPS,
                  min_samples: int = DBSCAN_MIN_SAMPLES,
                  select: str = DBSCAN_SELECT):
    """
    Remove bleed-out noise from a YOLO sub-cloud using DBSCAN clustering.

    Strategy
    --------
    1. Run DBSCAN on the 3-D camera-frame sub-cloud.
    2. Discard label == -1 (noise points).
    3. From the remaining clusters pick ONE "car cluster":
         - "largest"  → the cluster with the most points
         - "closest"  → the cluster whose centroid is nearest to the camera

    Parameters
    ----------
    sub_cam   : N×3 array of camera-frame points belonging to one YOLO detection
    sub_velo  : N×3 array of corresponding velodyne points (kept in sync)
    eps       : DBSCAN neighbourhood radius [m]
    min_samples: minimum points to form a core point
    select    : cluster selection strategy ("largest" | "closest")

    Returns
    -------
    filtered_cam  : M×3 camera-frame points of the selected cluster
    filtered_velo : M×3 velodyne-frame points of the selected cluster
    labels        : full N-length DBSCAN label array (useful for diagnostics)
    n_clusters    : number of clusters found (excluding noise)
    """
    if sub_cam.shape[0] < min_samples:
        # Too few points to cluster – return as-is
        return sub_cam, sub_velo, np.full(sub_cam.shape[0], -1), 0

    db = DBSCAN(eps=eps, min_samples=min_samples, algorithm="ball_tree",
                metric="euclidean", n_jobs=-1)
    labels = db.fit_predict(sub_cam)

    unique_labels = set(labels) - {-1}
    n_clusters    = len(unique_labels)

    if n_clusters == 0:
        # All points classified as noise – return empty
        return (np.empty((0, 3)), np.empty((0, 3)), labels, 0)

    if n_clusters == 1:
        # Only one cluster – keep it (minus noise)
        sel = unique_labels.pop()
        mask = labels == sel
        return sub_cam[mask], sub_velo[mask], labels, 1

    # Multiple clusters: pick the best one
    if select == "largest":
        best_label = max(unique_labels, key=lambda lb: (labels == lb).sum())
    else:  # "closest"
        best_label = min(
            unique_labels,
            key=lambda lb: float(np.linalg.norm(sub_cam[labels == lb].mean(axis=0)))
        )

    mask = labels == best_label
    return sub_cam[mask], sub_velo[mask], labels, n_clusters


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: DISTANCE
# ─────────────────────────────────────────────────────────────────────────────

def distance_from_subcloud(pts_cam: np.ndarray) -> float:
    """Estimated distance = median distance of the sub-cloud from the camera origin."""
    if pts_cam.shape[0] == 0:
        return float("nan")
    dists = np.linalg.norm(pts_cam, axis=1)
    return float(np.median(dists))


def distance_from_gt(obj: dict) -> float:
    """Ground-truth distance = distance of GT box centre from camera origin."""
    return float(np.linalg.norm(obj["loc"]))


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

def draw_3d_box_on_image(img_bgr, corners_cam, calib,
                          color=(0, 255, 0), thickness=2):
    """Project 3-D bounding box corners onto the image and draw lines."""
    P2 = calib["P2"]
    N  = corners_cam.shape[0]
    ones = np.ones((N, 1))
    pts_hom = np.hstack([corners_cam, ones])
    uvw   = (P2 @ pts_hom.T).T
    depth = uvw[:, 2]
    u = (uvw[:, 0] / (depth + 1e-9)).astype(int)
    v = (uvw[:, 1] / (depth + 1e-9)).astype(int)

    face_bottom = [0, 1, 2, 3, 0]
    face_top    = [4, 5, 6, 7, 4]
    verticals   = [(0,4),(1,5),(2,6),(3,7)]
    for seg in [face_bottom, face_top]:
        for i in range(len(seg)-1):
            cv2.line(img_bgr,
                     (u[seg[i]], v[seg[i]]),
                     (u[seg[i+1]], v[seg[i+1]]),
                     color, thickness)
    for a, b in verticals:
        cv2.line(img_bgr, (u[a], v[a]), (u[b], v[b]), color, thickness)
    return img_bgr


def save_visualisation(scene_id, img_bgr, pts_velo, pts_cam, uv, depth,
                        detections, calib, gt_cars, results, out_dir):
    """
    Save a figure with four panels:
      1. Camera image + YOLO masks + GT 3-D BB projections
      2. BEV point cloud (all points + sub-clouds per detection)
      3. Sub-pointclouds in 3-D (camera frame) with DBSCAN clusters
      4. Distance comparison bar chart
    """
    fig = plt.figure(figsize=(22, 16))
    fig.suptitle(f"Scene {scene_id}  –  Task 2: Sensor Fusion  (DBSCAN filter)",
                 fontsize=14, fontweight="bold")

    colours = plt.cm.tab10.colors

    # ── Panel 1: image ────────────────────────────────────────────────────
    ax1 = fig.add_subplot(2, 2, 1)
    img_rgb = cv2.cvtColor(img_bgr.copy(), cv2.COLOR_BGR2RGB)

    for gt in gt_cars:
        corners = get_3d_box_corners(gt)
        img_bgr_copy = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        img_bgr_copy = draw_3d_box_on_image(img_bgr_copy, corners, calib,
                                             color=(255, 255, 0), thickness=2)
        img_rgb = cv2.cvtColor(img_bgr_copy, cv2.COLOR_BGR2RGB)

    valid  = depth > 0
    h_img, w_img = img_rgb.shape[:2]
    pu = uv[valid, 0].astype(int)
    pv = uv[valid, 1].astype(int)
    in_frame = (pu >= 0) & (pu < w_img) & (pv >= 0) & (pv < h_img)
    pu, pv = pu[in_frame], pv[in_frame]
    d_norm = depth[valid][in_frame]
    d_norm = np.clip((d_norm - d_norm.min()) /
                     (d_norm.max() - d_norm.min() + 1e-9), 0, 1)
    for i in range(len(pu)):
        c = plt.cm.plasma(d_norm[i])
        cv2.circle(img_rgb, (pu[i], pv[i]), 1,
                   (int(c[0]*255), int(c[1]*255), int(c[2]*255)), -1)

    for k, det in enumerate(detections):
        col_rgb = tuple(int(x*255) for x in colours[k % 10][:3])
        mask = det["mask"]
        overlay = img_rgb.copy()
        overlay[mask > 0] = (overlay[mask > 0] * 0.5 +
                              np.array(col_rgb) * 0.5).astype(np.uint8)
        img_rgb = overlay
        x1,y1,x2,y2 = det["bbox"]
        cv2.rectangle(img_rgb, (x1,y1), (x2,y2), col_rgb, 2)
        cv2.putText(img_rgb, f"Car {k+1}", (x1, max(y1-5,10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_rgb, 2)

    ax1.imshow(img_rgb)
    ax1.set_title("Camera image  (YOLO masks + GT 3D-BB in yellow)")
    ax1.axis("off")

    # ── Panel 2: BEV point cloud ──────────────────────────────────────────
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.scatter(pts_velo[:, 1], pts_velo[:, 0],
                s=0.2, c="lightgrey", alpha=0.4, rasterized=True)

    for k, det in enumerate(detections):
        col = colours[k % 10]
        sub = det["subcloud_velo_filtered"]
        if sub.shape[0] > 0:
            ax2.scatter(sub[:, 1], sub[:, 0],
                        s=3, color=col, label=f"Det {k+1}")

    for gt in gt_cars:
        loc = gt["loc"]
        ax2.plot(loc[0], loc[2], "y*", markersize=10)

    ax2.set_xlim(-20, 20); ax2.set_ylim(0, 60)
    ax2.set_xlabel("Y (left/right)  [m]")
    ax2.set_ylabel("X (forward)  [m]")
    ax2.set_title("BEV  (grey=all LiDAR, colour=DBSCAN-filtered, ★=GT centres)")
    handles, labels_legend = ax2.get_legend_handles_labels()
    if handles:
        ax2.legend(handles, labels_legend, loc="upper right", fontsize=7)

    # ── Panel 3: 3-D sub-pointclouds ─────────────────────────────────────
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    ax3.scatter(pts_cam[:, 0], pts_cam[:, 2], -pts_cam[:, 1],
                s=0.3, c="lightgrey", alpha=0.2, rasterized=True)
    for k, det in enumerate(detections):
        col = colours[k % 10]
        # Show raw sub-cloud (faint) and filtered cluster (solid)
        raw = det["subcloud_cam"]
        filt = det["subcloud_cam_filtered"]
        if raw.shape[0] > 0:
            ax3.scatter(raw[:, 0], raw[:, 2], -raw[:, 1],
                        s=2, color=col, alpha=0.2)
        if filt.shape[0] > 0:
            ax3.scatter(filt[:, 0], filt[:, 2], -filt[:, 1],
                        s=6, color=col, alpha=0.9,
                        label=f"Det {k+1} (DBSCAN cluster)")

    for gt in gt_cars:
        corners = get_3d_box_corners(gt)
        edges = [(0,1),(1,2),(2,3),(3,0),
                 (4,5),(5,6),(6,7),(7,4),
                 (0,4),(1,5),(2,6),(3,7)]
        for a, b in edges:
            ax3.plot([corners[a,0],corners[b,0]],
                     [corners[a,2],corners[b,2]],
                     [-corners[a,1],-corners[b,1]],
                     "y-", linewidth=1)

    ax3.set_xlabel("X"); ax3.set_ylabel("Z"); ax3.set_zlabel("-Y")
    ax3.set_title("3-D view  (faint=raw, solid=DBSCAN cluster, yellow=GT BB)")
    handles3, labels3 = ax3.get_legend_handles_labels()
    if handles3:
        ax3.legend(handles3, labels3, loc="upper right", fontsize=6)

    # ── Panel 4: distance comparison ─────────────────────────────────────
    ax4 = fig.add_subplot(2, 2, 4)
    if results:
        xlabels   = [f"Det {r['det_id']+1}" for r in results]
        est_dists = [r["dist_estimated"] for r in results]
        gt_dists  = [r["dist_gt"] if r["dist_gt"] is not None else 0.0
                     for r in results]
        x     = np.arange(len(results))
        width = 0.35
        ax4.bar(x - width/2, est_dists, width,
                label="Estimated (DBSCAN cluster)", color="steelblue")
        ax4.bar(x + width/2, gt_dists, width,
                label="Ground Truth", color="orange")
        ax4.set_xticks(x); ax4.set_xticklabels(xlabels)
        ax4.set_ylabel("Distance [m]")
        ax4.legend()
        for i, r in enumerate(results):
            if r["dist_gt"] is not None:
                err = abs(r["dist_estimated"] - r["dist_gt"])
                ax4.text(i, max(r["dist_estimated"], r["dist_gt"]) + 0.5,
                         f"Δ{err:.1f}m", ha="center", fontsize=8, color="red")
    else:
        ax4.text(0.5, 0.5, "No matched detections", ha="center", va="center",
                 transform=ax4.transAxes)
    ax4.set_title("Distance Estimation vs Ground-Truth  (DBSCAN filtered)")

    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{scene_id}_fusion.png")
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Saved visualisation → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PROCESSING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def process_scene(scene_id: str, yolo_model, summary: list):
    print(f"\n{'='*60}")
    print(f"  Processing scene: {scene_id}")
    print(f"{'='*60}")

    # ── Load data ─────────────────────────────────────────────────────────
    calib    = load_calib(scene_id)
    pts4d    = load_velodyne(scene_id)
    pts_velo = pts4d[:, :3]

    img_path = os.path.join(IMAGE_DIR, f"{scene_id}.png")
    if not os.path.exists(img_path):
        img_path = os.path.join(IMAGE_DIR, f"{scene_id}.jpg")
    img_bgr  = cv2.imread(img_path)
    h_img, w_img = img_bgr.shape[:2]

    labels  = load_labels(scene_id)
    gt_cars = [o for o in labels if o["type"].lower() == "car"]
    print(f"  GT cars: {len(gt_cars)}")

    # ── Project LiDAR into camera ──────────────────────────────────────────
    pts_cam   = velo_to_cam(pts_velo, calib)
    uv, depth = cam_to_image(pts_cam, calib)

    front    = depth > 0.1
    pu       = uv[:, 0]
    pv       = uv[:, 1]
    in_frame = front & (pu >= 0) & (pu < w_img) & (pv >= 0) & (pv < h_img)

    pts_velo_valid = pts_velo[in_frame]
    pts_cam_valid  = pts_cam[in_frame]
    uv_valid       = uv[in_frame].astype(int)
    depth_valid    = depth[in_frame]

    print(f"  LiDAR: {pts_velo.shape[0]} total pts "
          f"→ {pts_velo_valid.shape[0]} projected into image")

    # ── YOLO instance segmentation ────────────────────────────────────────
    detections = []
    if yolo_model is not None:
        results_yolo = yolo_model.predict(img_bgr, conf=MIN_CONF,
                                          verbose=False)[0]
        if results_yolo.masks is not None:
            masks_data  = results_yolo.masks.data.cpu().numpy()
            boxes_data  = results_yolo.boxes
            classes     = boxes_data.cls.cpu().numpy().astype(int)
            confidences = boxes_data.conf.cpu().numpy()
            bboxes_xyxy = boxes_data.xyxy.cpu().numpy().astype(int)

            for k in range(len(classes)):
                if classes[k] != COCO_CAR_ID:
                    continue
                mask_k = cv2.resize(masks_data[k], (w_img, h_img),
                                    interpolation=cv2.INTER_NEAREST)
                mask_k = (mask_k > 0.5).astype(np.uint8)

                pu_v = uv_valid[:, 0].clip(0, w_img-1)
                pv_v = uv_valid[:, 1].clip(0, h_img-1)
                in_mask = mask_k[pv_v, pu_v] > 0

                detections.append({
                    "yolo_idx":      k,
                    "conf":          float(confidences[k]),
                    "bbox":          bboxes_xyxy[k],
                    "mask":          mask_k,
                    "subcloud_velo": pts_velo_valid[in_mask],
                    "subcloud_cam":  pts_cam_valid[in_mask],
                })
        print(f"  YOLO: {len(detections)} car detections")
    else:
        print("  [WARN] YOLO unavailable – skipping detection step")

    # ── DBSCAN BLEED-OUT FILTER ───────────────────────────────────────────
    # Replaces the GT-box containment filter.
    # For each YOLO detection, we cluster the raw sub-cloud and keep only
    # the dominant (largest or closest) cluster, discarding noise and
    # background bleed points.
    print(f"\n  Applying DBSCAN filter  "
          f"(eps={DBSCAN_EPS}m, min_samples={DBSCAN_MIN_SAMPLES}, "
          f"select='{DBSCAN_SELECT}')")
    for det in detections:
        raw_cam  = det["subcloud_cam"]
        raw_velo = det["subcloud_velo"]

        filt_cam, filt_velo, db_labels, n_clusters = dbscan_filter(
            raw_cam, raw_velo)

        det["subcloud_cam_filtered"]  = filt_cam
        det["subcloud_velo_filtered"] = filt_velo
        det["dbscan_labels"]          = db_labels
        det["dbscan_n_clusters"]      = n_clusters

        noise_pts = int((db_labels == -1).sum()) if len(db_labels) else 0
        print(f"    Det {det['yolo_idx']+1}: {raw_cam.shape[0]} raw pts  "
              f"→ {n_clusters} cluster(s)  "
              f"({noise_pts} noise pts removed)  "
              f"→ {filt_cam.shape[0]} pts kept")

    # ── EVALUATION: match detections to GT 3-D BBs ────────────────────────
    #
    # KEY QUESTION (PDF Goal 2):
    #   "Is the absolute amount of points important or the relative amount?"
    #
    # ANSWER (demonstrated explicitly below for every detection):
    #   The RELATIVE amount (ratio = n_inside / n_total) is the correct metric.
    #
    #   WHY absolute count fails:
    #     - A nearby car fills a large image mask → many LiDAR points projected
    #       in → even a poor detection gets a high absolute inside count.
    #     - A far / partially occluded car has very few LiDAR returns → even a
    #       perfect detection shows a low absolute inside count.
    #   → Absolute count is biased by distance and occlusion; it cannot
    #     reliably separate "good detection" from "bad detection".
    #
    #   WHY relative ratio works:
    #     - It asks: "Of all points in this detection, what fraction actually
    #       belongs to the car?"  This is distance-independent.
    #     - A high ratio (≥ INSIDE_RATIO_THRESH = 0.30) means most points
    #       are on the car → correct detection, regardless of how many there are.
    #     - A low ratio means most points are bleed-out / background → wrong.
    #
    results = []
    print("\n  ── Evaluation ──────────────────────────────────────────────")
    print(f"  {'Det':>4} {'n_total':>8} {'n_inside':>9} "
          f"{'abs_OK?':>8} {'ratio':>7} {'rel_OK?':>8}   "
          f"← absolute vs relative comparison")
    print(f"  {'-'*60}")

    # Collect all absolute counts first so we can show why they mislead
    abs_counts = []
    for det in detections:
        n_total = det["subcloud_cam"].shape[0]
        best_inside_pre = 0
        for gt in gt_cars:
            if n_total == 0:
                continue
            inside_mask = point_in_3d_box(det["subcloud_cam"], gt)
            n_in = int(inside_mask.sum())
            if n_in > best_inside_pre:
                best_inside_pre = n_in
        abs_counts.append(best_inside_pre)

    # Use the median absolute count as a naive "absolute threshold"
    abs_threshold = int(np.median(abs_counts)) if abs_counts else 1

    for k, det in enumerate(detections):
        sub_cam = det["subcloud_cam_filtered"]
        n_total = det["subcloud_cam"].shape[0]

        dist_est_raw      = distance_from_subcloud(det["subcloud_cam"])
        dist_est_filtered = distance_from_subcloud(sub_cam)

        best_gt     = None
        best_inside = 0
        best_ratio  = 0.0
        for gt in gt_cars:
            if n_total == 0:
                continue
            inside_mask = point_in_3d_box(det["subcloud_cam"], gt)
            n_inside    = int(inside_mask.sum())
            ratio       = n_inside / max(n_total, 1)
            if n_inside > best_inside:
                best_inside = n_inside
                best_ratio  = ratio
                best_gt     = gt

        dist_gt = distance_from_gt(best_gt) if best_gt is not None else None

        # Absolute-count decision (naive): correct if n_inside > median count
        abs_correct = best_inside >= abs_threshold
        # Relative-ratio decision (correct approach)
        rel_correct = best_ratio >= INSIDE_RATIO_THRESH

        print(f"  {k+1:>4} {n_total:>8} {best_inside:>9} "
              f"{'✔' if abs_correct else '✘':>8} "
              f"{best_ratio:>7.2f} "
              f"{'✔' if rel_correct else '✘':>8}")

        # Highlight disagreements so they are obvious in the log
        if abs_correct != rel_correct:
            print(f"         ↑ ABS and REL disagree! "
                  f"n_total={n_total} makes absolute count misleading.")

        correct = rel_correct   # official decision uses relative ratio
        status  = "✔ CORRECT" if correct else "✘ WRONG"

        print(f"    Det {k+1}  conf={det['conf']:.2f}  "
              f"raw_pts={n_total}  inside_best_GT={best_inside}  "
              f"ratio={best_ratio:.2f}  → {status}")
        if dist_gt is not None:
            print(f"           dist_raw={dist_est_raw:.2f}m  "
                  f"dist_DBSCAN={dist_est_filtered:.2f}m  "
                  f"dist_GT={dist_gt:.2f}m  "
                  f"error={abs(dist_est_filtered - dist_gt):.2f}m")
        else:
            print(f"           dist_raw={dist_est_raw:.2f}m  "
                  f"dist_DBSCAN={dist_est_filtered:.2f}m  "
                  f"dist_GT=N/A")

        results.append({
            "scene_id":           scene_id,
            "det_id":             k,
            "conf":               det["conf"],
            "n_pts_raw":          n_total,
            "n_pts_filtered":     sub_cam.shape[0],
            "n_clusters":         det["dbscan_n_clusters"],
            "n_inside_gt":        best_inside,
            "inside_ratio":       best_ratio,
            "abs_threshold_used": abs_threshold,
            "correct_absolute":   abs_correct,   # naive absolute decision
            "correct_relative":   rel_correct,   # proper relative decision
            "correct":            correct,        # official = relative
            "dist_estimated":     dist_est_filtered,
            "dist_gt":            dist_gt,
            "dist_error_m":       abs(dist_est_filtered - dist_gt) if dist_gt else None,
        })
        summary.append(results[-1])

    # ── Save visualisation ─────────────────────────────────────────────────
    save_visualisation(scene_id, img_bgr, pts_velo_valid, pts_cam_valid,
                       uv_valid, depth_valid, detections, calib,
                       gt_cars, results, OUTPUT_DIR)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(summary: list):
    print("\n" + "="*70)
    print("  OVERALL SUMMARY  (DBSCAN bleed-out filter)")
    print("="*70)

    total   = len(summary)
    correct = sum(1 for r in summary if r["correct"])
    errors  = [r["dist_error_m"] for r in summary if r["dist_error_m"] is not None]

    print(f"  Total detections     : {total}")
    print(f"  Correct detections   : {correct}  ({100*correct/max(total,1):.1f}%)")
    print(f"  Wrong  detections    : {total-correct}  ({100*(total-correct)/max(total,1):.1f}%)")
    if errors:
        print(f"  Mean dist error      : {np.mean(errors):.2f} m")
        print(f"  Median dist error    : {np.median(errors):.2f} m")
        print(f"  Max dist error       : {np.max(errors):.2f} m")

    # ── Absolute vs Relative comparison ──────────────────────────────────
    print("\n" + "─"*70)
    print("  ABSOLUTE vs RELATIVE POINT COUNT — Why relative is correct")
    print("─"*70)
    print(
        "\n  The PDF asks: 'Is the absolute amount of points important or"
        "\n  the relative amount?'  The answer is: the RELATIVE amount.\n"
        "\n  Reason: LiDAR point density depends on distance and occlusion."
        "\n  A nearby car produces many projected points, a far car produces few."
        "\n  An absolute threshold therefore systematically mis-classifies"
        "\n  far / occluded cars as wrong and near cars as correct, regardless"
        "\n  of detection quality."
        "\n  The ratio (n_inside / n_total) normalises for this — it asks"
        "\n  'what fraction of the detection is actually on the car?',"
        "\n  which is distance-independent.\n"
    )

    # Count agreements and disagreements across all detections
    agree    = sum(1 for r in summary
                   if r.get("correct_absolute") == r.get("correct_relative"))
    disagree = total - agree
    if disagree > 0:
        print(f"  Across {total} detection(s), absolute and relative thresholds"
              f" DISAGREE on {disagree} case(s) — shown below:\n")
        print(f"  {'Scene':<12} {'Det':>4} {'n_total':>8} {'n_inside':>9} "
              f"{'abs_OK?':>8} {'ratio':>7} {'rel_OK?':>8}")
        print(f"  {'-'*62}")
        for r in summary:
            if r.get("correct_absolute") != r.get("correct_relative"):
                print(f"  {r['scene_id']:<12} {r['det_id']+1:>4} "
                      f"{r['n_pts_raw']:>8} {r['n_inside_gt']:>9} "
                      f"{'✔' if r['correct_absolute'] else '✘':>8} "
                      f"{r['inside_ratio']:>7.2f} "
                      f"{'✔' if r['correct_relative'] else '✘':>8}  ← DIFFERENT")
    else:
        print(f"  Both metrics agree on all {total} detections in this dataset.")
        print("  (Try a dataset with very near + very far cars to see divergence.)")

    # ── Scene-by-scene distance table ─────────────────────────────────────
    print("\n  Scene-by-scene distance errors (matched detections):")
    print(f"  {'Scene':<12} {'Det':>4} {'#Clust':>7} {'Est[m]':>10} "
          f"{'GT[m]':>8} {'Err[m]':>8} {'OK?':>5}")
    print(f"  {'-'*62}")
    for r in summary:
        gt_str  = f"{r['dist_gt']:.2f}"      if r['dist_gt']      else "  N/A"
        err_str = f"{r['dist_error_m']:.2f}" if r['dist_error_m'] else " N/A"
        ok_str  = "✔" if r["correct"] else "✘"
        print(f"  {r['scene_id']:<12} {r['det_id']+1:>4} "
              f"{r['n_clusters']:>7} "
              f"{r['dist_estimated']:>10.2f} {gt_str:>8} {err_str:>8} {ok_str:>5}")

    # ── Save CSV ──────────────────────────────────────────────────────────
    csv_path = os.path.join(OUTPUT_DIR, "summary.csv")
    with open(csv_path, "w") as f:
        f.write("scene_id,det_id,conf,n_pts_raw,n_pts_filtered,n_clusters,"
                "n_inside_gt,inside_ratio,abs_threshold,correct_absolute,"
                "correct_relative,correct,dist_estimated,dist_gt,dist_error_m\n")
        for r in summary:
            f.write(",".join([
                str(r["scene_id"]),
                str(r["det_id"]+1),
                f"{r['conf']:.3f}",
                str(r["n_pts_raw"]),
                str(r["n_pts_filtered"]),
                str(r["n_clusters"]),
                str(r["n_inside_gt"]),
                f"{r['inside_ratio']:.3f}",
                str(r.get("abs_threshold_used", "")),
                str(r.get("correct_absolute", "")),
                str(r.get("correct_relative", "")),
                str(r["correct"]),
                f"{r['dist_estimated']:.3f}",
                f"{r['dist_gt']:.3f}"      if r["dist_gt"]      else "nan",
                f"{r['dist_error_m']:.3f}" if r["dist_error_m"] else "nan",
            ]) + "\n")
    print(f"\n  Summary CSV saved → {csv_path}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    bin_files = sorted(glob.glob(os.path.join(VELODYNE_DIR, "*.bin")))
    scene_ids = [os.path.splitext(os.path.basename(p))[0] for p in bin_files]
    print(f"Found {len(scene_ids)} scenes: {scene_ids}")

    yolo_model = None
    if YOLO_AVAILABLE:
        print(f"\nLoading YOLO model: {YOLO_MODEL} ...")
        yolo_model = YOLO(YOLO_MODEL)
    else:
        print("\n[ERROR] Please install ultralytics:  pip install ultralytics")

    summary = []
    for sid in scene_ids:
        try:
            process_scene(sid, yolo_model, summary)
        except Exception as e:
            print(f"  [ERROR] Scene {sid}: {e}")
            import traceback; traceback.print_exc()

    print_summary(summary)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

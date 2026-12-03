"""DALES point-cloud semantic segmentation and terrain decision-support application."""

from __future__ import annotations

import html
import io
from pathlib import Path

import joblib
import laspy
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plyfile import PlyData
from scipy.spatial import cKDTree
from sklearn.metrics import accuracy_score, f1_score

st.set_page_config(page_title="DALES LiDAR Decision Support", layout="wide")
st.title("3D Semantic Segmentation on DALES Airborne LiDAR Data")
st.subheader("Geometric Terrain Decision Support System")
st.caption("Upload LAS/LAZ, PLY, or TXT + .labels files for AI classification, elevation and slope analysis, and a decision-support report.")

LABELS = {
    1: "Ground", 2: "Vegetation", 3: "Car", 4: "Truck",
    5: "Power line", 6: "Fence", 7: "Pole", 8: "Building",
}
COLORS = {
    "Ground": "#b8a77a", "Vegetation": "#20a34a", "Car": "#2176d2",
    "Truck": "#8844bb", "Power line": "#f28e2b", "Fence": "#8c564b",
    "Pole": "#e377c2", "Building": "#e3342f",
}
MODEL_PATH = Path("outputs/model/dales_random_forest.joblib")
VIEW_LIMIT = 250_000
HEIGHT_VIEW_LIMIT = 500_000
INFERENCE_BATCH = 100_000
NEIGHBOR_COUNT = 16
RASTER_RESOLUTION = 700
ANALYSIS_VERSION = 3


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)


def read_pointcloud(data: bytes, filename: str, labels_data: bytes | None = None):
    suffix = Path(filename).suffix.lower()
    truth = None
    if suffix in (".las", ".laz"):
        cloud = laspy.read(io.BytesIO(data))
        x, y, z = (np.asarray(getattr(cloud, axis), dtype=np.float32) for axis in ("x", "y", "z"))
        intensity = np.asarray(cloud.intensity, dtype=np.float32)
        returns = np.asarray(cloud.return_number, dtype=np.float32)
        return_count = np.asarray(cloud.number_of_returns, dtype=np.float32)
        truth = np.asarray(cloud.classification, dtype=np.uint8)
    elif suffix == ".ply":
        ply = PlyData.read(io.BytesIO(data))
        element = next((item for item in ply.elements if {"x", "y", "z"}.issubset(item.data.dtype.names or ())), None)
        if element is None:
            raise ValueError("The PLY file does not contain x, y, and z fields.")
        records = element.data
        names = records.dtype.names or ()
        x, y, z = (np.asarray(records[axis], dtype=np.float32) for axis in ("x", "y", "z"))
        intensity = np.asarray(records["intensity"], dtype=np.float32) if "intensity" in names else np.zeros(len(x), np.float32)
        returns = np.zeros(len(x), np.float32)
        return_count = np.zeros(len(x), np.float32)
        label_field = next((name for name in ("sem_class", "classification", "class", "label") if name in names), None)
        if label_field:
            truth = np.asarray(records[label_field], dtype=np.uint8)
    elif suffix == ".txt":
        coordinates = np.loadtxt(io.BytesIO(data), dtype=np.float32, ndmin=2)
        if coordinates.shape[1] < 3:
            raise ValueError("The TXT file must contain at least three columns: X Y Z.")
        if labels_data is None:
            raise ValueError("Upload the matching .labels file along with the TXT point file.")
        truth = np.asarray(np.loadtxt(io.BytesIO(labels_data), dtype=np.uint8, ndmin=1)).reshape(-1)
        if len(truth) != len(coordinates):
            raise ValueError(f"Point and label counts do not match: {len(coordinates):,} points / {len(truth):,} labels.")
        x, y, z = (coordinates[:, i] for i in range(3))
        intensity = np.zeros(len(x), np.float32)
        returns = np.zeros(len(x), np.float32)
        return_count = np.zeros(len(x), np.float32)
    else:
        raise ValueError("Supported files: LAS, LAZ, PLY, or TXT + .labels.")
    return x, y, z, intensity, returns, return_count, truth


def analyze_pointcloud(data: bytes, filename: str, labels_data: bytes | None = None, progress=None) -> dict:
    x, y, z, intensity_all, returns_all, return_count_all, truth = read_pointcloud(data, filename, labels_data)
    valid_ids = np.flatnonzero(np.isfinite(x) & np.isfinite(y) & np.isfinite(z))
    if len(valid_ids) < 20:
        raise ValueError("The file does not contain enough valid LiDAR points for analysis.")

    xyz = np.column_stack((x[valid_ids], y[valid_ids], z[valid_ids])).astype(np.float32, copy=False)
    k = min(NEIGHBOR_COUNT, len(xyz))
    tree = cKDTree(xyz[:, :2])
    model = load_model(str(MODEL_PATH))
    point_count = len(valid_ids)
    predicted_all = np.empty(point_count, dtype=np.uint8)
    slope_all = np.empty(point_count, dtype=np.float32)
    roughness_all = np.empty(point_count, dtype=np.float32)
    x_mean, y_mean, z_median = float(xyz[:, 0].mean()), float(xyz[:, 1].mean()), float(np.median(xyz[:, 2]))

    # Classify every valid return in manageable batches.
    for start in range(0, point_count, INFERENCE_BATCH):
        stop = min(start + INFERENCE_BATCH, point_count)
        ids = valid_ids[start:stop]
        batch_xyz = xyz[start:stop]
        distances, neighbor_ids = tree.query(batch_xyz[:, :2], k=k, workers=-1)
        if neighbor_ids.ndim == 1:
            neighbor_ids, distances = neighbor_ids[:, None], distances[:, None]
        neighborhoods = xyz[neighbor_ids]
        z_near = neighborhoods[:, :, 2]
        centered = neighborhoods - neighborhoods.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", centered, centered) / max(k, 1)
        eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 1e-10)
        local_z_std = z_near.std(axis=1)
        features = np.column_stack((
            batch_xyz[:, 0] - x_mean, batch_xyz[:, 1] - y_mean,
            batch_xyz[:, 2] - z_median,
            intensity_all[ids], returns_all[ids], return_count_all[ids],
            batch_xyz[:, 2] - np.median(z_near, axis=1), local_z_std,
            (eigenvalues[:, 2] - eigenvalues[:, 1]) / eigenvalues[:, 2],
            (eigenvalues[:, 1] - eigenvalues[:, 0]) / eigenvalues[:, 2],
        )).astype(np.float32)
        predicted_all[start:stop] = model.predict(features).astype(np.uint8)

        delta = neighborhoods - batch_xyz[:, None, :]
        dx, dy, dz = delta[:, :, 0], delta[:, :, 1], delta[:, :, 2]
        dx -= dx.mean(axis=1, keepdims=True)
        dy -= dy.mean(axis=1, keepdims=True)
        dz -= dz.mean(axis=1, keepdims=True)
        cxx, cyy, cxy = (dx * dx).mean(axis=1), (dy * dy).mean(axis=1), (dx * dy).mean(axis=1)
        cxz, cyz = (dx * dz).mean(axis=1), (dy * dz).mean(axis=1)
        determinant = np.maximum(cxx * cyy - cxy * cxy, 1e-10)
        grad_x = (cxz * cyy - cyz * cxy) / determinant
        grad_y = (cyz * cxx - cxz * cxy) / determinant
        slope_all[start:stop] = np.degrees(np.arctan(np.sqrt(grad_x * grad_x + grad_y * grad_y)))
        roughness_all[start:stop] = local_z_std
        if progress is not None:
            progress.progress(stop / point_count, text=f"Classified: {stop:,} / {point_count:,} points")

    xmin, xmax = float(x[valid_ids].min()), float(x[valid_ids].max())
    ymin, ymax = float(y[valid_ids].min()), float(y[valid_ids].max())
    zmin, zmax = float(z[valid_ids].min()), float(z[valid_ids].max())

    rng = np.random.default_rng(42)
    view_local = rng.choice(point_count, size=min(VIEW_LIMIT, point_count), replace=False)
    view_ids = valid_ids[view_local]
    sample_xyz = xyz[view_local]
    predicted = predicted_all[view_local]
    slope = slope_all[view_local]
    local_z_std = roughness_all[view_local]
    height_ids = rng.choice(valid_ids, size=min(HEIGHT_VIEW_LIMIT, len(valid_ids)), replace=False)
    height_view = pd.DataFrame({
        "x": x[height_ids] - xmin, "y": y[height_ids] - ymin, "z": z[height_ids],
    })
    ix = np.floor((x[valid_ids] - xmin) / max(xmax - xmin, 1e-6) * RASTER_RESOLUTION).astype(np.int32).clip(0, RASTER_RESOLUTION - 1)
    iy = np.floor((y[valid_ids] - ymin) / max(ymax - ymin, 1e-6) * RASTER_RESOLUTION).astype(np.int32).clip(0, RASTER_RESOLUTION - 1)
    cell_ids = iy.astype(np.int64) * RASTER_RESOLUTION + ix
    elevation = np.full(RASTER_RESOLUTION * RASTER_RESOLUTION, -np.inf, dtype=np.float32)
    np.maximum.at(elevation, cell_ids, z[valid_ids])
    elevation[~np.isfinite(elevation)] = np.nan
    elevation = elevation.reshape(RASTER_RESOLUTION, RASTER_RESOLUTION)

    point_data = {
        "x": sample_xyz[:, 0] - xmin,
        "y": sample_xyz[:, 1] - ymin,
        "z": sample_xyz[:, 2],
        "predicted_class": predicted.astype(np.uint8),
        "class_name": [LABELS.get(int(label), "Unknown") for label in predicted],
        "slope_deg": np.clip(slope, 0, 90),
        "roughness_m": local_z_std,
    }
    if truth is not None:
        point_data["reference_class"] = truth[view_ids]
    points = pd.DataFrame(point_data)
    ground_mask = predicted_all == 1
    ground_slopes = slope_all[ground_mask]
    ground_roughness = roughness_all[ground_mask]
    ground_cells = cell_ids[ground_mask]
    slope_sum = np.bincount(ground_cells, weights=ground_slopes, minlength=RASTER_RESOLUTION * RASTER_RESOLUTION)
    slope_count = np.bincount(ground_cells, minlength=RASTER_RESOLUTION * RASTER_RESOLUTION)
    terrain_map = np.divide(slope_sum, slope_count, out=np.full_like(slope_sum, np.nan), where=slope_count > 0).reshape(RASTER_RESOLUTION, RASTER_RESOLUTION)
    counts = np.bincount(predicted_all, minlength=9)
    class_counts = {LABELS[i]: int(counts[i]) for i in range(1, 9) if counts[i]}
    evaluation = None
    if truth is not None:
        reference = truth[valid_ids]
        labeled = (reference >= 1) & (reference <= 8)
        if labeled.any():
            evaluation = {
                "points": int(labeled.sum()),
                "accuracy": float(accuracy_score(reference[labeled], predicted_all[labeled])),
                "macro_f1": float(f1_score(reference[labeled], predicted_all[labeled], labels=list(range(1, 9)), average="macro", zero_division=0)),
            }
    return {
        "points": points,
        "height_view": height_view,
        "elevation": elevation,
        "terrain_map": terrain_map,
        "bounds": (xmin, xmax, ymin, ymax, zmin, zmax),
        "total_points": point_count,
        "class_counts": class_counts,
        "label_evaluation": evaluation,
        "ground_count": int(ground_mask.sum()),
        "ground_median_slope": float(np.median(ground_slopes)) if len(ground_slopes) else None,
        "ground_mean_roughness": float(np.mean(ground_roughness)) if len(ground_roughness) else None,
        "slope_below_5": int((ground_slopes < 5).sum()),
        "slope_5_to_15": int(((ground_slopes >= 5) & (ground_slopes < 15)).sum()),
        "slope_15_or_more": int((ground_slopes >= 15).sum()),
    }


def make_report(filename: str, result: dict) -> str:
    xmin, xmax, ymin, ymax, zmin, zmax = result["bounds"]
    class_rows = "".join(
        f"<tr><td>{html.escape(str(name))}</td><td>{int(count):,}</td><td>{count / result['total_points']:.1%}</td></tr>"
        for name, count in sorted(result["class_counts"].items())
    )
    if result["ground_count"]:
        n_ground = result["ground_count"]
        slope_summary = (
            f"<p>Among the {n_ground:,} points classified as ground, the median slope is "
            f"<b>{result['ground_median_slope']:.1f}°</b>; {result['slope_below_5']/n_ground:.1%} are below 5°, "
            f"{result['slope_5_to_15']/n_ground:.1%} are between 5° and 15°, and {result['slope_15_or_more']/n_ground:.1%} are 15° or steeper. "
            f"Mean local roughness is {result['ground_mean_roughness']:.3f} m.</p>"
        )
    else:
        slope_summary = "<p>No slope summary is available because the model found no ground points.</p>"
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>DALES Karar Destek Raporu</title>
    <style>body{{font:16px Arial,sans-serif;max-width:900px;margin:40px auto;color:#17202a}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccd1d1;padding:9px;text-align:left}}th{{background:#eaf2f8}}.note{{color:#566573}}</style>
    <h1>DALES LiDAR Decision-Support Report</h1><p><b>Dosya:</b> {html.escape(filename)}</p>
    <h2>Analysis Summary</h2><ul><li>Valid points in file: {result['total_points']:,}</li><li>Points classified by model: {result['total_points']:,}</li>
    <li>Elevation range: {zmin:.2f}–{zmax:.2f} m</li><li>Tile dimensions: {xmax-xmin:.1f} × {ymax-ymin:.1f} m</li></ul>
    <h2>Model Classes</h2><table><tr><th>Class</th><th>Point count</th><th>Share</th></tr>{class_rows}</table>
    <h2>Terrain Slope Indicator</h2>{slope_summary}
    {f"<p>Comparison with file labels ({result['label_evaluation']['points']:,} labeled points): accuracy {result['label_evaluation']['accuracy']:.1%}, macro F1 {result['label_evaluation']['macro_f1']:.3f}.</p>" if result['label_evaluation'] else ""}
    <p class="note">The model, slope, and elevation analyses use all valid points in the file. For browser performance, the 3D semantic view displays up to 250,000 representative points and the elevation view up to 500,000. Intensity and return fields missing from PLY and TXT files are treated as zero. The 5° and 15° slope thresholds are general screening categories; validate them for your intended use before making field decisions.</p>
    </html>"""


uploads = st.file_uploader(
    "Upload DALES point-cloud files",
    type=["las", "laz", "ply", "txt", "labels"],
    accept_multiple_files=True,
    help="LAS/LAZ and PLY files can be uploaded on their own. For TXT, also select the matching .labels file with the same tile name. In PLY files, sem_class is the semantic class and ins_class is the object ID.",
)
if not uploads:
    st.info("Upload a LAS/LAZ, PLY, or TXT file with XYZ columns. For TXT files, also upload the matching .labels file with the same tile name.")
    if not MODEL_PATH.exists():
        st.error("Trained model not found. Place outputs/model/dales_random_forest.joblib in the project folder.")
    st.stop()

cloud_files = [f for f in uploads if Path(f.name).suffix.lower() in (".las", ".laz", ".ply", ".txt")]
if not cloud_files:
    st.error("No LAS, LAZ, PLY, or TXT point-cloud file was found among the uploads.")
    st.stop()
uploaded = cloud_files[0] if len(cloud_files) == 1 else st.selectbox("Select a point-cloud file to analyze", cloud_files, format_func=lambda f: f.name)
labels_upload = next((f for f in uploads if Path(f.name).suffix.lower() == ".labels" and Path(f.name).stem == Path(uploaded.name).stem), None)
if Path(uploaded.name).suffix.lower() == ".txt" and labels_upload is None:
    st.warning("Upload the TXT coordinate file together with its matching .labels file.")
    st.stop()

signature = (uploaded.name, uploaded.size, labels_upload.size if labels_upload else None, ANALYSIS_VERSION)
if st.session_state.get("source_signature") != signature:
    st.session_state.pop("analysis_result", None)
    st.session_state["source_signature"] = signature

if not MODEL_PATH.exists():
    st.error("Trained model not found: outputs/model/dales_random_forest.joblib")
    st.stop()

if st.button("Analyze LiDAR File", type="primary"):
    try:
        progress = st.progress(0, text="Reading point cloud…")
        with st.spinner("Analyzing the full point cloud…"):
            st.session_state["analysis_result"] = analyze_pointcloud(
                uploaded.getvalue(), uploaded.name,
                labels_upload.getvalue() if labels_upload else None, progress,
            )
            st.session_state["analysis_filename"] = uploaded.name
        progress.empty()
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.stop()

result = st.session_state.get("analysis_result")
if result is None:
    st.caption("Select a file, then click **Analyze LiDAR File**.")
    st.stop()

points = result["points"]
xmin, xmax, ymin, ymax, zmin, zmax = result["bounds"]

metrics = st.columns(4)
metrics[0].metric("LiDAR points", f"{result['total_points']:,}")
metrics[1].metric("Classified points", f"{result['total_points']:,}")
metrics[2].metric("Elevation range", f"{zmin:.1f}–{zmax:.1f} m")
metrics[3].metric("Median ground slope", f"{result['ground_median_slope']:.1f}°" if result["ground_median_slope"] is not None else "—")
if result["label_evaluation"]:
    evaluation = result["label_evaluation"]
    st.caption(f"Comparison with file labels · {evaluation['points']:,} points · accuracy {evaluation['accuracy']:.1%} · macro F1 {evaluation['macro_f1']:.3f}")

seg_tab, height3d_tab, elevation_tab, slope_tab, report_tab = st.tabs([
    "3D Semantic Segmentation", "3D Elevation Point Cloud", "Elevation Map", "Slope and Terrain", "Decision-Support Report",
])

with seg_tab:
    fig = px.scatter_3d(points, x="x", y="y", z="z", color="class_name",
                        color_discrete_map=COLORS, opacity=0.85,
                        labels={"x": "Tile X (m)", "y": "Tile Y (m)", "z": "Z (m)", "class_name": "Predicted class"})
    fig.update_traces(marker={"size": 1.7})
    fig.update_layout(height=700, margin={"l": 0, "r": 0, "t": 20, "b": 0}, scene={"aspectmode": "data"})
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"The model classified all {result['total_points']:,} points in the file. For browser performance, {len(points):,} representative points distributed across the tile are shown in the 3D scene.")

with height3d_tab:
    display = result["height_view"]
    fig = go.Figure(go.Scatter3d(
        x=display["x"], y=display["y"], z=display["z"], mode="markers",
        marker={
            "size": 1.5, "opacity": 0.95, "color": display["z"],
            "colorscale": "Jet", "cmin": zmin, "cmax": zmax,
            "colorbar": {"title": "Kot (m)"},
        },
        hovertemplate="X: %{x:.2f} m<br>Y: %{y:.2f} m<br>Z: %{z:.2f} m<extra></extra>",
    ))
    fig.update_layout(
        height=820, paper_bgcolor="#050706", font={"color": "#e8eee9"},
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        scene={
            "xaxis_title": "Tile X (m)", "yaxis_title": "Tile Y (m)", "zaxis_title": "Kot (m)",
            "bgcolor": "#050706", "aspectmode": "manual", "aspectratio": {"x": 1, "y": 1, "z": 0.55},
            "camera": {"projection": {"type": "perspective"}, "eye": {"x": 1.55, "y": 1.55, "z": 0.85}},
            "xaxis": {"showbackground": False, "gridcolor": "#26302a"},
            "yaxis": {"showbackground": False, "gridcolor": "#26302a"},
            "zaxis": {"showbackground": False, "gridcolor": "#26302a"},
        },
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Tile-wide view colored by elevation · {len(display):,} LiDAR points distributed across the file. Vertical exaggeration makes terrain easier to see; hover values show actual elevations.")

with elevation_tab:
    fig = go.Figure(go.Heatmap(
        z=result["elevation"], x=np.linspace(0, xmax - xmin, RASTER_RESOLUTION),
        y=np.linspace(0, ymax - ymin, RASTER_RESOLUTION), colorscale="Jet",
        zmin=np.nanpercentile(result["elevation"], 2), zmax=np.nanpercentile(result["elevation"], 98),
        colorbar={"title": "Elevation (m)"},
        hovertemplate="X: %{x:.1f} m<br>Y: %{y:.1f} m<br>Z: %{z:.2f} m<extra></extra>",
    ))
    fig.update_layout(height=700, xaxis_title="Tile X (m)", yaxis_title="Tile Y (m)", margin={"l": 0, "r": 0, "t": 20, "b": 0})
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("This top-down view is generated from all valid points in the file; the color scale runs from blue at low elevations to red at high elevations.")

with slope_tab:
    if result["ground_count"]:
        fig = go.Figure(go.Heatmap(
            z=result["terrain_map"], x=np.linspace(0, xmax - xmin, RASTER_RESOLUTION),
            y=np.linspace(0, ymax - ymin, RASTER_RESOLUTION), colorscale="RdYlGn_r",
            zmin=0, zmax=30, colorbar={"title": "Slope (°)"},
            hovertemplate="X: %{x:.1f} m<br>Y: %{y:.1f} m<br>Slope: %{z:.1f}°<extra></extra>",
        ))
        fig.update_layout(height=650, xaxis_title="Tile X (m)", yaxis_title="Tile Y (m)")
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        st.plotly_chart(fig, use_container_width=True)
        total_ground = result["ground_count"]
        st.dataframe(pd.DataFrame([
            {"Slope category": "Low slope (<5°)", "Points": result["slope_below_5"], "Share": f"{result['slope_below_5']/total_ground:.1%}"},
            {"Slope category": "Moderate slope (5–15°)", "Points": result["slope_5_to_15"], "Share": f"{result['slope_5_to_15']/total_ground:.1%}"},
            {"Slope category": "Steep slope (≥15°)", "Points": result["slope_15_or_more"], "Share": f"{result['slope_15_or_more']/total_ground:.1%}"},
        ]), hide_index=True, use_container_width=True)
    else:
        st.info("The model did not identify enough points as ground.")
    st.caption("Slope is calculated from a plane fitted to local neighborhoods of points predicted as ground.")

with report_tab:
    st.subheader("Class Distribution")
    class_table = pd.DataFrame([
        {"Class": name, "Points": count, "Share": f"{count / result['total_points']:.1%}"}
        for name, count in sorted(result["class_counts"].items())
    ])
    st.dataframe(class_table, hide_index=True, use_container_width=True)
    if result["ground_count"]:
        st.write(f"Ground points have a median slope of **{result['ground_median_slope']:.1f}°** and mean local roughness of **{result['ground_mean_roughness']:.3f} m**.")
    st.caption(f"The model classified all {result['total_points']:,} points. The 3D scene displays a sample of {len(points):,} points.")
    st.download_button(
        "Download decision-support report (HTML)",
        make_report(st.session_state.get("analysis_filename", uploaded.name), result),
        file_name="dales_karar_destek_raporu.html", mime="text/html", type="primary",
    )
    st.download_button(
        "Download visualization points (CSV)", points.to_csv(index=False).encode("utf-8-sig"),
        file_name="dales_siniflandirma_gorunum_ornegi.csv", mime="text/csv",
    )

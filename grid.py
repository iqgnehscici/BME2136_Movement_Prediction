"""P01 左侧网格图。底图是 FieldTrip Colin27 模板，不能代替被试个体解剖。

原始表面 https://github.com/fieldtrip/fieldtrip/blob/master/template/anatomy/surface_pial_left.mat
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter, zoom


BOUNDS = (-75, 113, -52, 84)  # 横轴为 −MNI y，纵轴为 MNI z，单位 mm
BACKGROUND = Path(__file__).resolve().parent / "data" / "left_surface.npz"


def _rasterize(vertices, triangles, light, width, height):
    """按三角形光栅化，只保留从左侧可见的最近表面。"""
    depth = np.full((height, width), -1000., np.float32)
    shade = np.zeros((height, width), np.float32)
    for va, vb, vc in triangles:
        x0, y0, z0 = vertices[va]
        x1, y1, z1 = vertices[vb]
        x2, y2, z2 = vertices[vc]
        den = (y1-y2)*(x0-x2) + (x2-x1)*(y0-y2)
        if abs(den) < 1.e-9:
            continue
        left = max(0, int(np.ceil(min(x0, x1, x2))))
        right = min(width-1, int(np.floor(max(x0, x1, x2))))
        bottom = max(0, int(np.ceil(min(y0, y1, y2))))
        top = min(height-1, int(np.floor(max(y0, y1, y2))))
        for j in range(bottom, top+1):
            for i in range(left, right+1):
                a = ((y1-y2)*(i-x2) + (x2-x1)*(j-y2)) / den
                b = ((y2-y0)*(i-x2) + (x0-x2)*(j-y2)) / den
                c = 1-a-b
                d = z0*a + z1*b + z2*c
                if min(a, b, c) >= -1.e-7 and d > depth[j, i]:
                    depth[j, i] = d
                    shade[j, i] = light[va]*a + light[vb]*b + light[vc]*c
    return depth, shade


def render_surface(mesh_path):
    """可选步骤，使用原始 FieldTrip 左半球表面重算无电极底图。"""
    mesh = loadmat(mesh_path, simplify_cells=True)["mesh"]
    if mesh["coordsys"] != "mni" or mesh["unit"] != "mm":
        raise ValueError("Expected MNI coordinates in millimeters.")
    pos = mesh["pos"]
    tri = (mesh["tri"] - 1).astype(np.int64)
    a, b, c = pos[tri].transpose(1, 0, 2)
    normals = np.zeros_like(pos)
    faces = np.cross(b-a, c-a)
    for ix in tri.T:
        np.add.at(normals, ix, faces)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-12)
    diffuse = (normals @ np.array([-.76, .31, .57])).clip(0, 1)
    sulcus = np.clip((mesh["sulc"] + .65) / 1.9, 0, 1)
    light = .836 + .124*diffuse - .139*sulcus

    left, right, bottom, top = BOUNDS
    px = 12
    xyz = np.column_stack(((-pos[:, 1]-left)*px-.5, (pos[:, 2]-bottom)*px-.5, -pos[:, 0]))
    try:
        from numba import njit
        rasterize = njit(_rasterize)
    except ImportError:
        rasterize = _rasterize
    depth, shade = rasterize(xyz, tri, light, (right-left)*px, (top-bottom)*px)
    mask = (depth > -999).astype("f")
    # 局部深度差只控制脑沟阴影，不改变电极坐标。
    for radius, strength in [(1.35, .078), (4., .103), (10., .062)]:
        sigma = radius*px/3
        local = gaussian_filter((depth*mask)[1::3, 1::3], sigma)
        weight = gaussian_filter(mask[1::3, 1::3], sigma)
        local = zoom(local / np.maximum(weight, 1.e-6), 3, order=1, grid_mode=True, mode="nearest")
        shade -= strength*np.clip((local-depth)/radius, 0, 1)
    shade = np.clip(shade, .40, 1)
    rgb = np.stack([np.rint(shade*k*255).astype("uint8") for k in [.968, .986, 1.]], axis=-1)
    rgb[mask == 0] = 255
    return rgb


@plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "path",
                 "svg.hashsalt": "BME2136-P01-left", "axes.unicode_minus": False})
def draw_grid(channels, mesh_path, out):
    """用电极表重画网格。mesh_path 为 None 时读取预渲染的无标记底图。"""
    grid = channels.loc[channels.Grid60].sort_values("input_index")
    if len(grid) != 60 or not grid.x.lt(0).all():
        raise ValueError("Expected 60 left-hemisphere grid electrodes.")
    if mesh_path is None:
        with np.load(BACKGROUND) as cache:
            rgb = cache["rgb"]
    else:
        rgb = render_surface(mesh_path)
    ink, slate = "#192D40", "#475C6B"
    fig = plt.figure(figsize=(9.6, 8.55), dpi=100, facecolor="white")
    ax = fig.add_axes([.015, .10, .97, .788], aspect="equal", xlim=(-78, 116), ylim=(-53, 86))
    ax.axis("off")
    ax.imshow(rgb, extent=BOUNDS, origin="lower", interpolation="bilinear", zorder=0)
    unit = 9.6*.97*72/194
    groups = [("Other49", "Other grid", "#697B8B"), ("Precentral6", "Precentral", "#C34C11"),
              ("Postcentral5", "Postcentral", "#006F78")]
    legend = []
    for column, name, color in groups:
        e = grid.loc[grid[column]]
        central = column != "Other49"
        ax.scatter(-e.y, e.z, s=(unit*(7.15 if central else 3.6))**2, facecolor=color,
                   edgecolor="white", linewidth=1.55 if central else 1.2, zorder=5)
        legend.append(Line2D([], [], marker="o", markersize=14 if central else 10, linestyle="none",
                             markerfacecolor=color, markeredgewidth=0, label=f"{name} ({len(e)})"))
    for x, label, align in [(-75, "Anterior", "left"), (113, "Posterior", "right")]:
        ax.text(x, 76, label, ha=align, va="center", fontsize=13.5, color=slate)
    ax.plot([-73, -53], [-39, -39], lw=2.35, c=slate, solid_capstyle="butt")
    ax.text(-63, -41.7, "20 mm", va="top", color=slate, ha="center", fontsize=13.5)
    fig.text(.018, .977, "Grid electrodes on the left hemisphere", color=ink,
             weight="bold", fontsize=21, va="top")
    fig.legend(handles=legend[1:]+legend[:1], ncol=3, frameon=False, loc="upper center",
               bbox_to_anchor=(.5, .924), labelcolor=slate, fontsize=16.2, handlelength=.9,
               columnspacing=1.05, handletextpad=.34, borderaxespad=0)
    fig.text(.5, .066, "P01, left lateral view of 60 grid contacts (85 channels total)",
             color=ink, ha="center", va="center", fontsize=14.3)
    fig.text(.5, .028, "AAL labels from MNI coordinates. FieldTrip Colin27 surface template.",
             color=slate, ha="center", va="center", fontsize=12)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"P01_grid.{ext}", dpi=260, facecolor="white", metadata={"Creator": "BME 2136"})
    plt.close(fig)

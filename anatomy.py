"""用 AJILE12 的 MNI 毫米坐标和 AAL 图谱定义电极分区，不使用分类结果。

图谱来源 https://github.com/fieldtrip/fieldtrip/tree/master/template/atlas/aal
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


@lru_cache(maxsize=1)
def _atlas(folder):
    # 快速复现直接读入已标注的电极表，只有重新标注才需安装 nibabel。
    import nibabel as nib

    image = nib.load(str(folder / "ROI_MNI_V4.nii"))
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("AAL coordinates must be in millimeters.")
    lines = (folder / "ROI_MNI_V4.txt").read_text(encoding="utf-8").splitlines()
    labels = {int(k): name for _, name, k in (s.split() for s in lines if s.strip())}
    atlas = image.get_fdata().astype(int)
    ijk = np.argwhere(atlas > 0)
    xyz = nib.affines.apply_affine(image.affine, ijk)
    return cKDTree(xyz), atlas[tuple(ijk.T)], labels


def _region(label):
    if label.startswith(("Parietal_", "SupraMarginal_", "Angular_")):
        return "Parietal"
    if label.startswith("Supp_Motor_Area_"):
        return "SMA"
    if label.startswith("Cerebellum_"):
        return "Unassigned"
    prefix = label.split("_")[0]
    return prefix if prefix in ("Precentral", "Postcentral", "Frontal", "Temporal") else "Other"


def _contacts(r, channels):
    # channel 是 ElectricalSeries 的列号，table_row 是电极表行号，两者均从 0 开始。
    rows = np.asarray(r.rows)[channels]
    e = r.electrodes.iloc[rows][["id", "group_name", "x", "y", "z"]].reset_index(drop=True)
    e.insert(0, "channel", channels)
    e.insert(1, "table_row", rows)
    return e


def _assign(e, atlas_dir):
    tree, ids, labels = _atlas(Path(atlas_dir))
    xyz = e[["x", "y", "z"]].to_numpy(float)
    valid = np.isfinite(xyz).all(axis=1)
    dist, index = tree.query(xyz[valid])
    e["grid"] = e.group_name.str.contains("GRID", case=False, na=False, regex=False)
    e["aal_id"] = 0
    e.loc[valid, "aal_id"] = ids[index]
    e["atlas_label"] = e.aal_id.map(labels).fillna("Unknown")
    e["distance_mm"] = np.nan
    e.loc[valid, "distance_mm"] = dist
    # 先在三维空间设置 5 mm 距离上限，再四舍五入用于输出。
    e["region"] = e.atlas_label.map(_region).where(e.distance_mm <= 5, "Unassigned")
    e["distance_mm"] = e.distance_mm.round(3)
    return e


def p01_channels(records, atlas_dir):
    """两天均为 good 的通道用于分类，只有网格电极用于分脑区分析。"""
    channels = np.intersect1d(records[3].channels, records[4].channels)
    e = _contacts(records[3], channels)
    pd.testing.assert_frame_equal(e, _contacts(records[4], channels))
    e = _assign(e, atlas_dir)
    e["input_index"] = np.arange(len(e))
    e["All85"] = True
    e["Grid60"] = e.grid
    groups = {"Precentral": 6, "Postcentral": 5, "Frontal": 15, "Parietal": 5, "Temporal": 29}
    for region, count in groups.items():
        mask = e.grid & (e.region == region)
        if mask.sum() != count:
            raise ValueError(f"Unexpected P01 {region} coverage. Check atlas and NWB files.")
        e[f"{region}{count}"] = mask
    e["Central11"] = e.Precentral6 | e.Postcentral5
    e["Other49"] = e.grid & ~e.Central11
    if len(e) != 85 or e.grid.sum() != 60:
        raise ValueError("Expected P01 to have 85 usable channels, including 60 grid contacts.")
    return e


def cross_channels(r, subject, atlas_dir):
    """对其余被试各自的网格电极独立定位，保留原始半球。"""
    e = _assign(_contacts(r, r.channels), atlas_dir)
    e.insert(0, "subject", subject)
    e["Postcentral"] = e.grid & (e.region == "Postcentral")
    return e

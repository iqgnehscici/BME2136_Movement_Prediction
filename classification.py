"""P01 的配对分类。每次比较共用同一批正样本，只替换负样本。"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from recordings import recording


# 第二维固定为正样本、原低运动负样本、双腕匹配负样本。
ENDPOINTS = ["td", "old_td", "control_td"]
BANDS = [(13, 30), (70, 110)]
FILTERS = [butter(2, band, btype="bandpass", fs=500, output="sos") for band in BANDS]


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def wrist_features(x):
    """双腕轨迹 [样本, 左右手, 15 帧, xy] → 每侧 21 项和双侧关系 6 项。"""
    v = 30 * np.diff(x, axis=2)
    speed = _norm(v)
    shift = x[:, :, -1] - x[:, :, 0]
    features = []
    for j in (0, 1):
        s, vel, d = speed[:, j], v[:, j], shift[:, j]
        early, late = s[:, :5].mean(1), s[:, 9:].mean(1)
        radius = _norm(x[:, j] - np.median(x[:, j], axis=1, keepdims=True)).max(1)
        magnitudes = [
            s.mean(1), s.std(1), s.max(1), s[:, -3:].mean(1), np.quantile(s, .95, axis=1),
            early, s[:, 5:9].mean(1), late, np.median(s, axis=1), _norm(d),
            radius, 30 * _norm(np.diff(vel, axis=1)).mean(1),
        ]
        features.extend(np.log1p(magnitudes))
        features.extend([
            _norm(d) / (s.sum(1) / 30 + 1e-8), s.argmax(1) / 13,
            np.log1p(late) - np.log1p(early),
        ])
        for axis in (0, 1):
            features.extend([
                _signed_log(d[:, axis]), _signed_log(vel[:, -3:, axis].mean(1)),
                np.log1p(vel[:, :, axis].std(1)),
            ])

    centered = speed - speed.mean(2, keepdims=True)
    features.extend([
        (centered[:, 0] * centered[:, 1]).sum(1) / (_norm(centered).prod(1) + 1e-8),
        (v[:, 0] * v[:, 1]).sum((1, 2)) / (_norm(speed).prod(1) + 1e-8),
        np.log1p(_norm(v[:, 0] + v[:, 1]).mean(1) / 2),
        np.log1p(_norm(v[:, 0] - v[:, 1]).mean(1)),
        np.log1p(_norm(shift[:, 0] - shift[:, 1])),
        np.log1p(speed[:, 0].mean(1)) - np.log1p(speed[:, 1].mean(1)),
    ])
    return np.column_stack(features)


def _extract_day(nwb, ends, channels):
    """每个窗口独立取 [end−0.5, end) 内的 15 帧轨迹、250 点 ECoG。"""
    ecog = nwb["acquisition/ElectricalSeries"]
    wrists = [nwb["processing/behavior/Position/" + side] for side in ("L_Wrist", "R_Wrist")]
    for group, rate in zip([ecog, *wrists], (500, 30, 30)):
        clock = group["starting_time"]
        if clock[()] != 0 or clock.attrs["rate"] != rate:
            raise ValueError(f"采样率或时间起点不符 {group.name}")

    starts = np.ceil((ends - .5) * 30 - 1e-7).astype(int)
    frames = starts[:, None] + np.arange(15)
    stops = np.ceil(ends * 500 - 1e-6).astype(int)
    if np.min(starts) < 0 or np.any(frames[:, -1] / 30 >= ends) or np.any((stops - 1) / 500 >= ends):
        raise ValueError("输入窗口越界")
    tracks = np.stack([g["data"][:][frames] for g in wrists], axis=1).astype(float)
    if not np.isfinite(tracks).all() or (tracks <= 0).any():
        raise ValueError("配对中含无效轨迹")

    data = ecog["data"]
    scale = float(data.attrs.get("conversion", 1)) * 1e6
    if "channel_conversion" in ecog:
        scale = ecog["channel_conversion"][:][channels] * scale
    offset = float(data.attrs.get("offset", 0)) * 1e6
    values = np.empty((len(ends), len(BANDS), len(channels)))
    init = [sosfilt_zi(sos)[:, :, None] for sos in FILTERS]
    for i in np.argsort(stops):
        stop = stops[i]
        x = data[stop - 250:stop, :][:, channels].astype(float) * scale + offset
        if len(x) != 250 or not np.isfinite(x).all() or x.std(0).min() <= 1e-6:
            raise ValueError(f"ECoG 数据无效，窗口终点 {ends[i]} s")
        # 单向滤波，以当前窗口第一帧初始化，避免使用未来信号。
        for k, sos in enumerate(FILTERS):
            y, _ = sosfilt(sos, x, axis=0, zi=init[k] * x[0])
            values[i, k] = .5 * np.log((y * y).mean(0) + 1e-12)
    return wrist_features(tracks), values


def build_features(pairs, data_dir, channel_table, output_file):
    """由 P01 的两天 NWB 重新生成一个提前量的特征文件，不保存原始波形。"""
    pairs = pairs.reset_index(drop=True)
    table = channel_table.sort_values("input_index")
    channels = table["channel"].to_numpy(int)
    if not np.array_equal(table.input_index, np.arange(85)) or len(np.unique(channels)) != 85:
        raise ValueError("需要两天共有的 85 个有效通道，按 input_index 排列")
    if pairs.h.nunique() != 1 or pairs.duplicated(["day", "event"]).any():
        raise ValueError("每个特征文件只包含一个提前量，每次伸手只出现一次")
    np.testing.assert_allclose(pairs.td, pairs.onset - pairs.h / 1000, atol=1e-8, rtol=0)
    ends = pairs[ENDPOINTS].to_numpy(float)
    motion = np.empty((len(pairs), 3, 48))
    ecog = np.empty((len(pairs), 3, 2, len(channels)))
    for day, part in pairs.groupby("day"):
        with recording(data_dir, "P01", day) as session:
            w, e = _extract_day(session.f, ends[part.index].ravel(), channels)
        motion[part.index] = w.reshape(-1, 3, 48)
        ecog[part.index] = e.reshape(-1, 3, 2, len(channels))

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_file, day=pairs.day, event=pairs.event, h=pairs.h, fold=pairs.fold,
        ends=ends, motion=motion, ecog=ecog, channels=channels,
        Precentral6=np.flatnonzero(table.Precentral6), Postcentral5=np.flatnonzero(table.Postcentral5),
    )


def _splits(fold, times):
    """保留配对和连续时间折，训练、测试窗口之间再留出至少 1 秒。"""
    np.testing.assert_array_equal(np.unique(fold), np.arange(5))
    for k in range(5):
        test = np.flatnonzero(fold == k)
        train = np.flatnonzero(fold != k)
        # 0.5 s 窗长 + 1 s 缓冲。任一成员过近则整对移出训练集。
        distance = np.abs(times[train, :, None] - times[test].ravel())
        train = train[distance.min(axis=(1, 2)) >= 1.50001]
        yield train, test


def _auc(features, splits):
    """折内标准化后拟合逻辑回归，合并所有折外分数计算一次 AUROC。"""
    labels = np.tile([1, 0], (len(features), 1))
    x = features.reshape(len(features), 2, -1)
    scores = np.full(labels.shape, np.nan)
    for train, test in splits:
        model = make_pipeline(
            StandardScaler(), LogisticRegression(C=.01, solver="lbfgs", tol=1e-6, max_iter=500)
        )
        model.fit(x[train].reshape(len(train) * 2, -1), labels[train].ravel())
        scores[test] = model.decision_function(x[test].reshape(len(test) * 2, -1)).reshape(-1, 2)
    return roc_auc_score(labels.ravel(), scores.ravel())


def classify(feature_file, pairs=None):
    """返回四组输入在两类负样本下的 AUROC。可传入配对表核对缓存。"""
    with np.load(feature_file, allow_pickle=False) as data:
        if pairs is not None:
            for column in ("day", "event", "h", "fold"):
                np.testing.assert_array_equal(data[column], pairs[column])
            np.testing.assert_allclose(data["ends"], pairs[ENDPOINTS], atol=1e-8, rtol=0)

        lead = int(data["h"][0])
        fold = data["fold"]
        times = data["day"][:, None] * 86400 + data["ends"]
        ecog = data["ecog"]
        groups = {
            "Wrist motion": data["motion"],
            "All85": ecog,
            "Precentral6": ecog[..., data["Precentral6"]],
            "Postcentral5": ecog[..., data["Postcentral5"]],
        }

    splits = {j: list(_splits(fold, times[:, [0, j]])) for j in (1, 2)}
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for label, x in groups.items():
            before, after = (_auc(x[:, [0, j]], splits[j]) for j in (1, 2))
            rows.append({
                "Lead time (ms)": lead, "Pairs": len(fold), "Input": label,
                "Features": ("48 bilateral motion features" if label == "Wrist motion"
                             else "Beta and high gamma log RMS"),
                "Low-motion controls": before, "Wrist-matched controls": after,
                "Change": after - before, "Model": "Logistic regression (C=0.01)",
            })
    return pd.DataFrame(rows)

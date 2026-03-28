"""医疗纠纷暴发预测系统 - 单指标变点检测模块

使用 ruptures 库实现时序数据的变点检测，识别结构性断点。
"""

from typing import List, Dict, Tuple, Any, Optional

import numpy as np
import pandas as pd

try:
    import ruptures as rpt

    RUPTURES_AVAILABLE = True
except ImportError:
    RUPTURES_AVAILABLE = False


def detect_changepoints_pelt(
    series: np.ndarray, penalty: float = 10.0, model: str = "rbf"
) -> List[int]:
    """
    使用 PELT (Pruned Exact Linear Time) 算法检测变点。

    PELT 算法是一种高效的变点检测算法，适合大规模数据。

    Args:
        series: 输入时序数据 (1D numpy array)
        penalty: 惩罚参数，值越大检测到的变点越少
        model: 代价函数模型，可选 'rbf', 'linear', 'normal'

    Returns:
        变点位置索引列表
    """
    if not RUPTURES_AVAILABLE:
        raise ImportError("ruptures 库未安装，请运行: pip install ruptures")

    if len(series) < 3:
        return []

    # 使用 PELT 算法
    algo = rpt.Pelt(model=model).fit(series)
    # 生成变点，min_size 确保每个分段至少有 min_size 个点
    changepoints = algo.predict(pen=penalty)

    # 移除最后一个元素（它代表序列结尾，不是变点）
    if changepoints and changepoints[-1] == len(series):
        changepoints = changepoints[:-1]

    return changepoints


def detect_changepoints_binseg(
    series: np.ndarray, n_bkps: int = 5, model: str = "rbf", min_size: int = 2
) -> List[int]:
    """
    使用 BinSeg (Binary Segmentation) 算法检测变点。

    BinSeg 算法适合小数据集，通过递归二分来检测变点。

    Args:
        series: 输入时序数据 (1D numpy array)
        n_bkps: 期望的变点数量
        model: 代价函数模型，可选 'rbf', 'linear', 'normal'
        min_size: 每个分段最小样本数

    Returns:
        变点位置索引列表
    """
    if not RUPTURES_AVAILABLE:
        raise ImportError("ruptures 库未安装，请运行: pip install ruptures")

    if len(series) < min_size * 2:
        return []

    n_bkps = min(n_bkps, len(series) // (min_size * 2))

    if n_bkps <= 0:
        return []

    # 使用 BinSeg 算法
    algo = rpt.Binseg(model=model, min_size=min_size).fit(series)
    changepoints = algo.predict(n_bkps=n_bkps)

    # 移除最后一个元素（序列结尾）
    if changepoints and changepoints[-1] == len(series):
        changepoints = changepoints[:-1]

    return changepoints


def get_changepoint_intervals(
    changepoints: List[int], start_index: int = 0, end_index: Optional[int] = None
) -> List[Tuple[int, int]]:
    """
    将变点列表转化为时间段区间。

    Args:
        changepoints: 变点位置索引列表
        start_index: 序列起始索引
        end_index: 序列结束索引（默认为最后一个变点）

    Returns:
        变点区间列表，每个元素为 (区间起始, 区间结束) 的索引
    """
    if not changepoints:
        return []

    # 确保变点已排序
    sorted_cp = sorted(changepoints)

    intervals = []
    prev = start_index

    for cp in sorted_cp:
        if cp > start_index:  # 忽略序列开始之前的变点
            intervals.append((prev, cp))
            prev = cp

    # 添加最后一个区间到 end_index
    if end_index is None:
        end_index = sorted_cp[-1]

    if prev < end_index:
        intervals.append((prev, end_index))

    return intervals


def detect_all_signals_changepoints(
    time_series_matrix: pd.DataFrame,
    method: str = "pelt",
    penalty: float = 10.0,
    n_bkps: int = 5,
    min_size: int = 3,
) -> Dict[str, Dict[str, Any]]:
    """
    对时序矩阵中的所有指标批量检测变点。

    Args:
        time_series_matrix: 统一时序矩阵 DataFrame（索引为时间）
        method: 变点检测方法，'pelt' 或 'binseg'
        penalty: PELT 算法的惩罚参数
        n_bkps: BinSeg 算法的变点数量
        min_size: 每个分段最小样本数

    Returns:
        包含每个指标变点信息的字典，格式：
        {
            'column_name': {
                'changepoints': [int],  # 变点索引列表
                'intervals': [(int, int)],  # 变点区间列表
                'n_changepoints': int
            }
        }
    """
    if time_series_matrix.empty:
        return {}

    results = {}

    # 获取数值列
    numeric_cols = time_series_matrix.select_dtypes(include=[np.number]).columns.tolist()

    for col in numeric_cols:
        series = time_series_matrix[col].values

        # 跳过太短的序列
        if len(series) < min_size * 2:
            continue

        # 选择检测方法
        if method == "pelt":
            changepoints = detect_changepoints_pelt(
                series, penalty=penalty
            )
        else:
            changepoints = detect_changepoints_binseg(
                series, n_bkps=n_bkps, min_size=min_size
            )

        # 获取变点区间
        intervals = get_changepoint_intervals(changepoints)

        results[col] = {
            "changepoints": changepoints,
            "intervals": intervals,
            "n_changepoints": len(changepoints),
        }

    return results


def visualize_changepoints(
    series: np.ndarray,
    changepoints: List[int],
    dates: Optional[pd.DatetimeIndex] = None,
) -> Dict[str, Any]:
    """
    生成带变点标注的时序图数据。

    用于在 ECharts 等可视化库中渲染带变点标记的图表。

    Args:
        series: 时序数据 (1D numpy array)
        changepoints: 变点位置索引列表
        dates: 可选的时间索引（用于 x 轴标签）

    Returns:
        包含图表配置数据的字典：
        {
            'x_axis': list,  # x 轴数据（索引或日期）
            'series': list,  # y 轴数据
            'changepoints': list,  # 变点 x 坐标
            'changepoints_y': list,  # 变点 y 坐标（使用序列值）
            'intervals': [(int, int)],  # 变点区间
        }
    """
    if len(series) == 0:
        return {
            "x_axis": [],
            "series": [],
            "changepoints": [],
            "changepoints_y": [],
            "intervals": [],
        }

    # 生成 x 轴数据
    if dates is not None and len(dates) == len(series):
        x_axis = [str(d) for d in dates]
    else:
        x_axis = list(range(len(series)))

    # 获取变点处的 y 坐标
    changepoints_y = []
    for cp in changepoints:
        if 0 <= cp < len(series):
            changepoints_y.append(float(series[cp]))
        else:
            changepoints_y.append(None)

    # 获取变点区间
    intervals = get_changepoint_intervals(changepoints)

    return {
        "x_axis": x_axis,
        "series": series.tolist(),
        "changepoints": changepoints,
        "changepoints_y": changepoints_y,
        "intervals": intervals,
    }


def get_risk_segments(
    time_series_matrix: pd.DataFrame,
    changepoint_results: Dict[str, Dict[str, Any]],
    threshold_std: float = 1.5,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    根据变点检测结果，识别高风险时段。

    分析每个变点区间内的数据波动情况，识别异常区间。

    Args:
        time_series_matrix: 统一时序矩阵 DataFrame
        changepoint_results: detect_all_signals_changepoints 的返回值
        threshold_std: 风险判定标准（高于均值 + threshold_std * 标准差为高风险）

    Returns:
        每个指标的高风险时段列表：
        {
            'column_name': [
                {'start': int, 'end': int, 'mean': float, 'std': float, 'max': float}
            ]
        }
    """
    risk_segments = {}

    for col, cp_info in changepoint_results.items():
        if col not in time_series_matrix.columns:
            continue

        series = time_series_matrix[col].values
        intervals = cp_info.get("intervals", [])

        if not intervals:
            continue

        # 计算全局统计量
        global_mean = np.mean(series)
        global_std = np.std(series)
        risk_threshold = global_mean + threshold_std * global_std

        col_risks = []

        for start, end in intervals:
            if start >= len(series) or end > len(series):
                continue

            segment = series[start:end]

            if len(segment) == 0:
                continue

            seg_mean = np.mean(segment)
            seg_max = np.max(segment)

            # 如果区间均值或最大值超过阈值，标记为高风险
            if seg_mean > risk_threshold or seg_max > risk_threshold:
                col_risks.append(
                    {
                        "start": start,
                        "end": end,
                        "mean": float(seg_mean),
                        "std": float(np.std(segment)),
                        "max": float(seg_max),
                        "is_high_risk": True,
                    }
                )

        risk_segments[col] = col_risks

    return risk_segments


__all__ = [
    "detect_changepoints_pelt",
    "detect_changepoints_binseg",
    "get_changepoint_intervals",
    "detect_all_signals_changepoints",
    "visualize_changepoints",
    "get_risk_segments",
]

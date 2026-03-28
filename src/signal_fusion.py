"""
多源信号融合模块

将投诉、舆情、质控指标、满意度等多个数据源的异常信号进行加权融合，
计算综合风险评分。
"""

from typing import Dict, List

import numpy as np
import pandas as pd

__all__ = [
    "SIGNAL_WEIGHTS",
    "compute_anomaly_score_per_signal",
    "fuse_multi_signal_anomaly",
    "compute_department_risk",
    "compute_time_window_risk",
]

# 信号权重配置
SIGNAL_WEIGHTS = {
    "complaint": 0.35,      # 投诉权重（最重要，直接反映患者不满）
    "sentiment": 0.25,      # 舆情权重（社交媒体和公开渠道）
    "qc": 0.25,            # 质控指标权重（内部质量控制）
    "satisfaction": 0.15,  # 满意度权重（调查反馈）
}


def compute_anomaly_score_per_signal(
    series: pd.Series, changepoints: List[int]
) -> float:
    """
    计算某指标在变点区间的异常强度。

    异常强度 = 变点后均值 / (变点前均值 + epsilon) * 持续时间权重

    Args:
        series: 时间序列数据
        changepoints: 变点索引列表

    Returns:
        异常强度评分（0-10，越高越异常）
    """
    if series.empty or len(series) < 2:
        return 0.0

    if not changepoints or len(changepoints) == 0:
        # 无变点，返回基础波动评分
        return float(np.std(series) / (np.mean(series) + 1e-6) * 2)

    epsilon = 1e-6
    max_score = 0.0

    for cp in changepoints:
        if cp <= 0 or cp >= len(series):
            continue

        before = series.iloc[:cp]
        after = series.iloc[cp:]

        if len(before) == 0 or len(after) == 0:
            continue

        before_mean = before.mean()
        after_mean = after.mean()

        # 计算增幅比例
        ratio = after_mean / (before_mean + epsilon)

        # 计算持续时间权重（持续越长，权重越高）
        duration = len(after)
        duration_weight = min(1.0 + np.log1p(duration) * 0.2, 2.0)

        # 计算波动性
        after_std = after.std()
        volatility = after_std / (after_mean + epsilon)

        # 综合异常评分
        score = (ratio - 1.0) * 5 + volatility * 3 + (duration_weight - 1.0) * 2
        max_score = max(max_score, score)

    # 限制在 0-10 范围
    return float(np.clip(max_score, 0.0, 10.0))


def fuse_multi_signal_anomaly(
    complaint_scores: Dict[str, float],
    sentiment_scores: Dict[str, float],
    qc_scores: Dict[str, float],
    satisfaction_scores: Dict[str, float],
) -> Dict[str, float]:
    """
    加权融合多源异常信号，计算每个科室/维度的综合风险评分。

    Args:
        complaint_scores: 投诉异常评分字典 {科室: 评分}
        sentiment_scores: 舆情异常评分字典 {科室: 评分}
        qc_scores: 质控指标异常评分字典 {科室: 评分}
        satisfaction_scores: 满意度异常评分字典 {科室: 评分}

    Returns:
        综合风险评分字典 {科室: 综合评分}
    """
    # 获取所有科室
    all_keys = set()
    all_keys.update(complaint_scores.keys())
    all_keys.update(sentiment_scores.keys())
    all_keys.update(qc_scores.keys())
    all_keys.update(satisfaction_scores.keys())

    fused_scores = {}

    for key in all_keys:
        c_score = complaint_scores.get(key, 0.0)
        s_score = sentiment_scores.get(key, 0.0)
        q_score = qc_scores.get(key, 0.0)
        sat_score = satisfaction_scores.get(key, 0.0)

        # 加权融合
        fused = (
            c_score * SIGNAL_WEIGHTS["complaint"]
            + s_score * SIGNAL_WEIGHTS["sentiment"]
            + q_score * SIGNAL_WEIGHTS["qc"]
            + sat_score * SIGNAL_WEIGHTS["satisfaction"]
        )

        fused_scores[key] = round(fused, 3)

    return fused_scores


def compute_department_risk(
    department_signals: Dict[str, Dict[str, float]]
) -> Dict[str, Dict[str, float]]:
    """
    计算每个科室的综合风险评分，包含各信号源的详细评分和综合评分。

    Args:
        department_signals: 科室信号字典
        {
            "科室名": {
                "complaint": 评分,
                "sentiment": 评分,
                "qc": 评分,
                "satisfaction": 评分
            }
        }

    Returns:
        科室风险详情字典
        {
            "科室名": {
                "complaint": 评分,
                "sentiment": 评分,
                "qc": 评分,
                "satisfaction": 评分,
                "overall": 综合评分,
                "risk_level": 风险等级(low/medium/high/critical)
            }
        }
    """
    RISK_THRESHOLDS = {
        "low": 2.0,
        "medium": 4.0,
        "high": 6.0,
        "critical": 8.0,
    }

    department_risks = {}

    for dept, signals in department_signals.items():
        complaint = signals.get("complaint", 0.0)
        sentiment = signals.get("sentiment", 0.0)
        qc = signals.get("qc", 0.0)
        satisfaction = signals.get("satisfaction", 0.0)

        # 加权综合评分
        overall = (
            complaint * SIGNAL_WEIGHTS["complaint"]
            + sentiment * SIGNAL_WEIGHTS["sentiment"]
            + qc * SIGNAL_WEIGHTS["qc"]
            + satisfaction * SIGNAL_WEIGHTS["satisfaction"]
        )

        # 确定风险等级
        if overall >= RISK_THRESHOLDS["critical"]:
            risk_level = "critical"
        elif overall >= RISK_THRESHOLDS["high"]:
            risk_level = "high"
        elif overall >= RISK_THRESHOLDS["medium"]:
            risk_level = "medium"
        else:
            risk_level = "low"

        department_risks[dept] = {
            "complaint": round(complaint, 3),
            "sentiment": round(sentiment, 3),
            "qc": round(qc, 3),
            "satisfaction": round(satisfaction, 3),
            "overall": round(overall, 3),
            "risk_level": risk_level,
        }

    return department_risks


def compute_time_window_risk(
    time_series_matrix: pd.DataFrame,
    window_size: int = 7,
) -> pd.DataFrame:
    """
    计算滑动时间窗口风险评分。

    Args:
        time_series_matrix: 统一时序矩阵 DataFrame（行=时间，列=科室-指标组合）
        window_size: 滑动窗口大小（天数），默认7天

    Returns:
        包含滑动窗口风险评分的 DataFrame
    """
    if time_series_matrix.empty:
        return pd.DataFrame()

    # 复制避免修改原数据
    df = time_series_matrix.copy()

    # 计算每列的滚动均值风险
    risk_scores = pd.DataFrame(index=df.index)

    for col in df.columns:
        series = df[col]

        # 标准化后计算滚动窗口内均值作为风险评分
        if series.std() > 0:
            normalized = (series - series.mean()) / (series.std() + 1e-6)

            # 超过阈值的部分视为风险
            threshold = 1.0
            risk = normalized.clip(lower=0).rolling(
                window=window_size, min_periods=1
            ).mean()

            risk_scores[col] = risk * threshold
        else:
            risk_scores[col] = 0.0

    # 计算综合风险（所有信号源的加权平均）
    # 按权重合并
    weights = []
    for col in risk_scores.columns:
        if "complaint" in col.lower():
            weights.append(SIGNAL_WEIGHTS["complaint"])
        elif "sentiment" in col.lower():
            weights.append(SIGNAL_WEIGHTS["sentiment"])
        elif "qc" in col.lower() or "indicator" in col.lower():
            weights.append(SIGNAL_WEIGHTS["qc"])
        elif "satisfaction" in col.lower():
            weights.append(SIGNAL_WEIGHTS["satisfaction"])
        else:
            weights.append(0.25)  # 默认权重

    weight_array = np.array(weights) / sum(weights)
    risk_scores["overall_risk"] = risk_scores.values @ weight_array

    return risk_scores

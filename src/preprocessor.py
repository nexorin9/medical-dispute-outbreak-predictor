"""医疗纠纷暴发预测系统 - 时序数据预处理模块"""

from datetime import datetime
from typing import List, Any

import pandas as pd
import numpy as np

from .data_models import (
    ComplaintRecord,
    SentimentRecord,
    QCIndicatorRecord,
    SatisfactionRecord,
)


def resample_to_daily(records: List[Any], date_column: str = "timestamp") -> pd.DataFrame:
    """
    将数据重采样到日粒度。

    Args:
        records: 数据记录列表（ComplaintRecord, SentimentRecord 等）
        date_column: 日期列名

    Returns:
        重采样后的 DataFrame，按日期聚合
    """
    if not records:
        return pd.DataFrame()

    # 转换为字典列表
    dict_list = []
    for record in records:
        record_dict = {}
        for field, value in record.__dict__.items():
            if isinstance(value, datetime):
                record_dict[field] = value
            else:
                record_dict[field] = value
        dict_list.append(record_dict)

    df = pd.DataFrame(dict_list)

    # 确保日期列是 datetime 类型
    if date_column in df.columns:
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.set_index(date_column)

        # 按不同类型聚合
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            return df.reset_index()

        # 聚合到日粒度
        daily_df = df[numeric_cols].resample("D").sum()
        return daily_df.reset_index()

    return df


def resample_to_weekly(records: List[Any], date_column: str = "timestamp") -> pd.DataFrame:
    """
    将数据重采样到周粒度。

    Args:
        records: 数据记录列表
        date_column: 日期列名

    Returns:
        重采样后的 DataFrame，按周聚合
    """
    if not records:
        return pd.DataFrame()

    dict_list = []
    for record in records:
        record_dict = {}
        for field, value in record.__dict__.items():
            if isinstance(value, datetime):
                record_dict[field] = value
            else:
                record_dict[field] = value
        dict_list.append(record_dict)

    df = pd.DataFrame(dict_list)

    if date_column in df.columns:
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.set_index(date_column)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            return df.reset_index()

        weekly_df = df[numeric_cols].resample("W").sum()
        return weekly_df.reset_index()

    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    用前向填充处理缺失值。

    Args:
        df: 输入 DataFrame

    Returns:
        缺失值填充后的 DataFrame
    """
    if df.empty:
        return df

    # 前向填充
    filled_df = df.ffill()

    # 如果开头有缺失，用后向填充
    filled_df = filled_df.bfill()

    return filled_df


def normalize_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    对多指标做 Z-score 标准化。

    Args:
        df: 输入 DataFrame（包含多个数值指标列）

    Returns:
        标准化后的 DataFrame
    """
    if df.empty:
        return df

    result_df = df.copy()

    # 识别数值列（排除 timestamp/date 列）
    numeric_cols = result_df.select_dtypes(include=[np.number]).columns.tolist()

    for col in numeric_cols:
        mean = result_df[col].mean()
        std = result_df[col].std()
        if std > 0:
            result_df[col] = (result_df[col] - mean) / std
        else:
            result_df[col] = 0.0

    return result_df


def create_time_series_matrix(
    complaints: List[ComplaintRecord],
    sentiment: List[SentimentRecord],
    qc: List[QCIndicatorRecord],
    satisfaction: List[SatisfactionRecord],
    freq: str = "D",
) -> pd.DataFrame:
    """
    创建统一的时序矩阵 DataFrame。

    将多源数据按时间聚合到统一粒度，每列代表一种指标。

    Args:
        complaints: 投诉数据列表
        sentiment: 舆情数据列表
        qc: 质控指标数据列表
        satisfaction: 满意度数据列表
        freq: 重采样频率，'D' 为日，'W' 为周

    Returns:
        统一时序矩阵 DataFrame，索引为时间
    """
    matrices = []

    # 处理投诉数据
    if complaints:
        comp_df = pd.DataFrame([{
            "timestamp": c.timestamp,
            "department": c.department,
            "severity_score": c.severity_score,
        } for c in complaints])
        comp_df["timestamp"] = pd.to_datetime(comp_df["timestamp"])
        comp_df = comp_df.set_index("timestamp")

        # 按科室和日期聚合
        daily_complaints = comp_df.groupby([pd.Grouper(freq=freq), "department"])["severity_score"].sum().unstack(fill_value=0)
        daily_complaints.columns = [f"complaint_{col}" for col in daily_complaints.columns]
        matrices.append(daily_complaints)

    # 处理舆情数据
    if sentiment:
        sent_df = pd.DataFrame([{
            "timestamp": s.timestamp,
            "department": s.department,
            "sentiment_score": s.sentiment_score,
        } for s in sentiment])
        sent_df["timestamp"] = pd.to_datetime(sent_df["timestamp"])
        sent_df = sent_df.set_index("timestamp")

        # 负面情感取反，使低分代表高风险
        daily_sentiment = sent_df.groupby([pd.Grouper(freq=freq), "department"])["sentiment_score"].mean().unstack(fill_value=0)
        daily_sentiment.columns = [f"sentiment_{col}" for col in daily_sentiment.columns]
        matrices.append(daily_sentiment)

    # 处理质控指标
    if qc:
        qc_df = pd.DataFrame([{
            "timestamp": q.timestamp,
            "department": q.department,
            "indicator_name": q.indicator_name,
            "value": q.value,
            "threshold": q.threshold,
        } for q in qc])
        qc_df["timestamp"] = pd.to_datetime(qc_df["timestamp"])

        # 计算超出阈值的情况
        qc_df["exceed"] = (qc_df["value"] > qc_df["threshold"]).astype(float)
        qc_df = qc_df.set_index("timestamp")

        daily_qc = qc_df.groupby([pd.Grouper(freq=freq), "department"])["exceed"].sum().unstack(fill_value=0)
        daily_qc.columns = [f"qc_exceed_{col}" for col in daily_qc.columns]
        matrices.append(daily_qc)

    # 处理满意度数据
    if satisfaction:
        sat_df = pd.DataFrame([{
            "timestamp": s.timestamp,
            "department": s.department,
            "survey_score": s.survey_score,
            "response_count": s.response_count,
        } for s in satisfaction])
        sat_df["timestamp"] = pd.to_datetime(sat_df["timestamp"])
        sat_df = sat_df.set_index("timestamp")

        # 满意度取反，低满意度代表高风险
        daily_sat = sat_df.groupby([pd.Grouper(freq=freq), "department"])["survey_score"].mean().unstack(fill_value=0)
        daily_sat.columns = [f"satisfaction_{col}" for col in daily_sat.columns]
        matrices.append(daily_sat)

    if not matrices:
        return pd.DataFrame()

    # 合并所有矩阵
    result = matrices[0]
    for mat in matrices[1:]:
        result = result.join(mat, how="outer")

    # 填充缺失值
    result = handle_missing_values(result)

    # 填充后的 NaN 用 0 替代（表示无信号）
    result = result.fillna(0)

    return result


__all__ = [
    "resample_to_daily",
    "resample_to_weekly",
    "handle_missing_values",
    "normalize_signals",
    "create_time_series_matrix",
]
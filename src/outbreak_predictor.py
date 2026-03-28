"""
纠纷暴发预警模块

基于变点聚集性分析识别暴发时间窗口，输出预警等级和重点科室。
将流行病学暴发预警方法引入医疗纠纷预测。
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

__all__ = [
    "OUTBREAK_THRESHOLDS",
    "OutbreakWindow",
    "RiskDepartment",
    "AlertInfo",
    "find_outbreak_windows",
    "identify_risk_departments",
    "compute_outbreak_intensity",
    "predict_outbreak",
    "generate_alert_text",
]

# 暴发预警阈值配置
OUTBREAK_THRESHOLDS = {
    "low": 0.5,       # 低风险阈值
    "medium": 1.0,    # 中风险阈值
    "high": 2.0,      # 高风险阈值
    "critical": 3.5,  # 极高风险阈值
}


@dataclass
class OutbreakWindow:
    """暴发时间窗口"""
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    duration_days: int
    peak_risk: float
    avg_risk: float
    risk_level: str  # low/medium/high/critical


@dataclass
class RiskDepartment:
    """高风险科室"""
    department: str
    risk_score: float
    risk_level: str
    main_driver: str  # 主要风险驱动因素
    trend: str  # 趋势：rising/falling/stable


@dataclass
class AlertInfo:
    """预警信息"""
    department: str
    risk_level: str
    alert_text: str
    outbreak_windows: List[OutbreakWindow]
    intensity: float
    recommended_actions: List[str]


def find_outbreak_windows(
    risk_timeseries: pd.Series,
    threshold: float = 1.0,
) -> List[OutbreakWindow]:
    """
    找到超过阈值的连续暴发时间窗口。

    Args:
        risk_timeseries: 风险评分时间序列
        threshold: 风险阈值，超过此值视为异常

    Returns:
        暴发时间窗口列表
    """
    if risk_timeseries.empty or len(risk_timeseries) < 2:
        return []

    windows: List[OutbreakWindow] = []
    dates = risk_timeseries.index
    values = risk_timeseries.values

    # 找到连续超过阈值的区间
    in_outbreak = False
    window_start_idx = 0
    window_values = []

    for i, (date, value) in enumerate(zip(dates, values)):
        if value >= threshold:
            if not in_outbreak:
                # 开始新的暴发窗口
                in_outbreak = True
                window_start_idx = i
                window_values = [value]
            else:
                # 继续当前暴发窗口
                window_values.append(value)
        else:
            if in_outbreak:
                # 结束当前暴发窗口
                window_end_idx = i - 1
                window_dates = dates[window_start_idx:window_end_idx + 1]
                window_vals = np.array(window_values)

                # 计算窗口统计信息
                peak_risk = float(np.max(window_vals))
                avg_risk = float(np.mean(window_vals))
                duration_days = len(window_vals)

                # 确定风险等级
                risk_level = _get_risk_level(avg_risk)

                windows.append(OutbreakWindow(
                    start_date=window_dates[0],
                    end_date=window_dates[-1],
                    duration_days=duration_days,
                    peak_risk=peak_risk,
                    avg_risk=avg_risk,
                    risk_level=risk_level,
                ))

                in_outbreak = False
                window_values = []

    # 处理最后一个窗口（如果序列以暴发结束）
    if in_outbreak and window_values:
        window_end_idx = len(dates) - 1
        window_dates = dates[window_start_idx:window_end_idx + 1]
        window_vals = np.array(window_values)

        peak_risk = float(np.max(window_vals))
        avg_risk = float(np.mean(window_vals))
        duration_days = len(window_vals)
        risk_level = _get_risk_level(avg_risk)

        windows.append(OutbreakWindow(
            start_date=window_dates[0],
            end_date=window_dates[-1],
            duration_days=duration_days,
            peak_risk=peak_risk,
            avg_risk=avg_risk,
            risk_level=risk_level,
        ))

    return windows


def _get_risk_level(score: float) -> str:
    """根据评分获取风险等级"""
    if score >= OUTBREAK_THRESHOLDS["critical"]:
        return "critical"
    elif score >= OUTBREAK_THRESHOLDS["high"]:
        return "high"
    elif score >= OUTBREAK_THRESHOLDS["medium"]:
        return "medium"
    else:
        return "low"


def identify_risk_departments(
    department_risk_scores: Dict[str, Dict[str, float]],
    top_n: int = 5,
) -> List[RiskDepartment]:
    """
    识别风险最高的N个科室。

    Args:
        department_risk_scores: 科室风险评分字典，来自 signal_fusion.compute_department_risk
        top_n: 返回前N个高风险科室

    Returns:
        高风险科室列表，按风险评分降序排列
    """
    if not department_risk_scores:
        return []

    # 按综合风险评分排序
    sorted_depts = sorted(
        department_risk_scores.items(),
        key=lambda x: x[1].get("overall", 0),
        reverse=True,
    )

    risk_departments: List[RiskDepartment] = []

    for dept, scores in sorted_depts[:top_n]:
        # 确定主要风险驱动因素
        main_driver = _identify_main_driver(scores)

        # 简单趋势判断（基于各维度评分对比）
        # 如果综合评分高于各单项最高评分的一半，认为趋势稳定
        trend = _estimate_trend(scores)

        risk_departments.append(RiskDepartment(
            department=dept,
            risk_score=scores.get("overall", 0),
            risk_level=scores.get("risk_level", "low"),
            main_driver=main_driver,
            trend=trend,
        ))

    return risk_departments


def _identify_main_driver(scores: Dict[str, float]) -> str:
    """识别主要风险驱动因素"""
    # 排除 overall 键
    signal_scores = {k: v for k, v in scores.items() if k != "overall" and k != "risk_level"}

    if not signal_scores:
        return "unknown"

    # 找到评分最高的信号源
    max_signal = max(signal_scores.items(), key=lambda x: x[1])
    max_value = max_signal[1]

    # 只有当最高评分达到一定阈值时才认为它是驱动因素
    if max_value >= 3.0:
        driver_map = {
            "complaint": "投诉量增加",
            "sentiment": "舆情负面",
            "qc": "质控指标异常",
            "satisfaction": "满意度下降",
        }
        return driver_map.get(max_signal[0], max_signal[0])
    else:
        return "多因素综合"


def _estimate_trend(scores: Dict[str, float]) -> str:
    """估算风险趋势"""
    # 基于当前评分估算
    overall = scores.get("overall", 0)

    if overall >= OUTBREAK_THRESHOLDS["critical"]:
        return "rising"
    elif overall >= OUTBREAK_THRESHOLDS["high"]:
        return "stable"  # 高风险状态稳定
    else:
        return "stable"


def compute_outbreak_intensity(
    outbreak_windows: List[OutbreakWindow],
    risk_values: Optional[pd.Series] = None,
) -> float:
    """
    计算暴发强度（综合考虑持续天数和峰值风险）。

    Args:
        outbreak_windows: 暴发时间窗口列表
        risk_values: 可选的风险值时间序列，用于计算更多统计量

    Returns:
        暴发强度评分（0-10）
    """
    if not outbreak_windows:
        return 0.0

    total_intensity = 0.0

    for window in outbreak_windows:
        # 基础强度 = 平均风险 * 持续天数权重
        base_intensity = window.avg_risk

        # 持续天数权重（越长越严重）
        if window.duration_days <= 3:
            duration_weight = 1.0
        elif window.duration_days <= 7:
            duration_weight = 1.3
        elif window.duration_days <= 14:
            duration_weight = 1.6
        else:
            duration_weight = 2.0

        # 峰值惩罚（峰值过高说明风险集中爆发）
        peak_weight = 1.0 + (window.peak_risk - window.avg_risk) * 0.1

        window_intensity = base_intensity * duration_weight * peak_weight
        total_intensity += window_intensity

    # 限制在 0-10 范围
    return float(np.clip(total_intensity / len(outbreak_windows), 0.0, 10.0))


def predict_outbreak(
    data_matrix: pd.DataFrame,
    lookback_windows: List[int] = [7, 14, 30],
) -> Dict[str, float]:
    """
    基于历史模式预测未来暴发风险。

    通过分析历史数据的变化趋势，预测未来短期内的暴发风险。

    Args:
        data_matrix: 时间序数矩阵（行=时间，列=指标）
        lookback_windows: 回溯窗口列表（天数）

    Returns:
        预测风险评分字典
    """
    if data_matrix.empty or len(data_matrix) < 7:
        return {"overall": 0.0, "short_term": 0.0, "medium_term": 0.0}

    predictions = {}

    for window in lookback_windows:
        if len(data_matrix) >= window:
            # 计算最近 window 天的平均风险
            recent_data = data_matrix.iloc[-window:]

            # 标准化处理
            normalized = (recent_data - recent_data.mean()) / (recent_data.std() + 1e-6)

            # 计算各指标的风险评分（超过均值越多，风险越高）
            risk_scores = normalized.clip(lower=0).mean()

            # 综合风险
            if isinstance(risk_scores, pd.Series):
                predictions[f"window_{window}d"] = float(risk_scores.mean()) * 5
            else:
                predictions[f"window_{window}d"] = float(risk_scores) * 5

    # 计算总体预测
    if predictions:
        overall_pred = np.mean(list(predictions.values()))
        predictions["overall"] = float(np.clip(overall_pred, 0.0, 10.0))

        # 短期（7天）和中期（14天）
        predictions["short_term"] = predictions.get("window_7d", 0.0)
        predictions["medium_term"] = predictions.get("window_14d", 0.0)
    else:
        predictions = {"overall": 0.0, "short_term": 0.0, "medium_term": 0.0}

    return predictions


def generate_alert_text(
    department: str,
    outbreak_windows: List[OutbreakWindow],
    intensity: float,
) -> AlertInfo:
    """
    生成预警文本描述。

    Args:
        department: 科室名称
        outbreak_windows: 暴发时间窗口列表
        intensity: 暴发强度

    Returns:
        预警信息对象
    """
    # 确定风险等级
    if intensity >= OUTBREAK_THRESHOLDS["critical"]:
        risk_level = "critical"
    elif intensity >= OUTBREAK_THRESHOLDS["high"]:
        risk_level = "high"
    elif intensity >= OUTBREAK_THRESHOLDS["medium"]:
        risk_level = "medium"
    else:
        risk_level = "low"

    # 生成预警文本
    if not outbreak_windows:
        alert_text = f"【{department}】当前风险等级：{risk_level}。未检测到明确的暴发时间窗口，建议持续关注。"
    else:
        # 找出最严重的暴发窗口
        worst_window = max(outbreak_windows, key=lambda w: w.peak_risk)

        window_desc = f"暴发区间：{worst_window.start_date.strftime('%Y-%m-%d')} 至 {worst_window.end_date.strftime('%Y-%m-%d')}，"
        window_desc += f"持续 {worst_window.duration_days} 天，峰值风险 {worst_window.peak_risk:.2f}。"

        alert_text = f"【{department}】风险等级：{risk_level}。{window_desc}"

        if len(outbreak_windows) > 1:
            alert_text += f"共检测到 {len(outbreak_windows)} 个暴发周期，请关注风险演变。"

    # 生成建议措施
    recommended_actions = _generate_recommended_actions(department, risk_level, intensity)

    return AlertInfo(
        department=department,
        risk_level=risk_level,
        alert_text=alert_text,
        outbreak_windows=outbreak_windows,
        intensity=intensity,
        recommended_actions=recommended_actions,
    )


def _generate_recommended_actions(
    department: str,
    risk_level: str,
    intensity: float,
) -> List[str]:
    """根据风险等级生成建议措施"""
    actions = []

    if risk_level == "critical":
        actions.extend([
            f"立即对 {department} 开展纠纷隐患排查",
            "建议科室负责人牵头召开风险分析会",
            "暂停非紧急择期手术",
            "24小时内向医务处报告",
        ])
    elif risk_level == "high":
        actions.extend([
            f"加强对 {department} 的巡查和沟通",
            "梳理近期投诉案例，分析主要纠纷类型",
            "检查病历书写质量和知情同意流程",
            "3天内向医务处提交风险评估报告",
        ])
    elif risk_level == "medium":
        actions.extend([
            f"关注 {department} 投诉处理情况",
            "核对近期质控指标异常项",
            "一周内完成自查并上报",
        ])
    else:
        actions.extend([
            "持续常规监测",
            "保持关注，无需特殊干预",
        ])

    return actions
"""医疗纠纷暴发预测系统 - 数据模型定义"""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class ComplaintRecord:
    """投诉数据记录"""
    patient_id: str
    department: str
    complaint_text: str
    timestamp: datetime
    severity_score: float  # 严重程度评分 0-10


@dataclass
class SentimentRecord:
    """舆情数据记录"""
    source: str  # 来源：社交媒体、医院评价平台等
    department: str
    sentiment_score: float  # 情感评分 -1到1
    topic: str
    timestamp: datetime


@dataclass
class QCIndicatorRecord:
    """质控指标数据记录"""
    department: str
    indicator_name: str  # 指标名称
    value: float  # 指标值
    timestamp: datetime
    threshold: float  # 阈值，超过阈值为异常


@dataclass
class SatisfactionRecord:
    """满意度调查数据记录"""
    department: str
    survey_score: float  # 满意度评分 0-100
    response_count: int  # 样本数
    timestamp: datetime


@dataclass
class DisputeRiskSignal:
    """纠纷风险信号"""
    department: str
    signal_type: str  # 信号类型：complaint/sentiment/qc/satisfaction
    value: float  # 信号值
    timestamp: datetime
    risk_level: str  # 风险等级：low/medium/high/critical


__all__ = [
    "ComplaintRecord",
    "SentimentRecord",
    "QCIndicatorRecord",
    "SatisfactionRecord",
    "DisputeRiskSignal",
]
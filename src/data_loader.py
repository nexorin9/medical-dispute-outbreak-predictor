"""医疗纠纷暴发预测系统 - CSV数据加载模块"""

import os
from datetime import datetime
from typing import List, Dict, Any

import pandas as pd

from .data_models import (
    ComplaintRecord,
    SentimentRecord,
    QCIndicatorRecord,
    SatisfactionRecord,
)


# CSV文件路径映射
DATA_FILES = {
    "complaints": "complaints.csv",
    "sentiment": "sentiment.csv",
    "qc_indicators": "qc_indicators.csv",
    "satisfaction": "satisfaction.csv",
}


def _validate_columns(df: pd.DataFrame, required_columns: List[str], file_path: str) -> None:
    """验证DataFrame是否包含必需的列

    Args:
        df: 待验证的DataFrame
        required_columns: 必需的列名列表
        file_path: 文件路径（用于错误信息）

    Raises:
        ValueError: 当必需的列缺失时
    """
    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"CSV文件 {file_path} 缺少必需列: {missing_columns}. "
            f"文件包含的列: {list(df.columns)}"
        )


def _parse_datetime(value: Any) -> datetime:
    """解析日期时间值

    Args:
        value: 待解析的值（字符串或datetime）

    Returns:
        datetime对象
    """
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        # 尝试多种日期格式
        for fmt in ["%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d"]:
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                continue
        # 如果都无法解析，返回当前时间
        return datetime.now()
    return datetime.now()


def load_complaints(csv_path: str) -> List[ComplaintRecord]:
    """加载投诉数据CSV文件

    Args:
        csv_path: CSV文件路径

    Returns:
        ComplaintRecord列表

    Raises:
        FileNotFoundError: 文件不存在时
        ValueError: 数据格式不正确时
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"投诉数据文件不存在: {csv_path}\n"
            "请检查文件路径是否正确，或使用 load_all_data() 自动查找 data/ 目录"
        )

    df = pd.read_csv(csv_path)

    # 验证必需列
    required_columns = ["patient_id", "department", "complaint_text", "timestamp", "severity_score"]
    _validate_columns(df, required_columns, csv_path)

    # 转换数据
    records = []
    for _, row in df.iterrows():
        record = ComplaintRecord(
            patient_id=str(row["patient_id"]),
            department=str(row["department"]),
            complaint_text=str(row["complaint_text"]),
            timestamp=_parse_datetime(row["timestamp"]),
            severity_score=float(row["severity_score"]),
        )
        records.append(record)

    return records


def load_sentiment(csv_path: str) -> List[SentimentRecord]:
    """加载舆情数据CSV文件

    Args:
        csv_path: CSV文件路径

    Returns:
        SentimentRecord列表

    Raises:
        FileNotFoundError: 文件不存在时
        ValueError: 数据格式不正确时
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"舆情数据文件不存在: {csv_path}\n"
            "请检查文件路径是否正确，或使用 load_all_data() 自动查找 data/ 目录"
        )

    df = pd.read_csv(csv_path)

    # 验证必需列
    required_columns = ["source", "department", "sentiment_score", "topic", "timestamp"]
    _validate_columns(df, required_columns, csv_path)

    # 转换数据
    records = []
    for _, row in df.iterrows():
        record = SentimentRecord(
            source=str(row["source"]),
            department=str(row["department"]),
            sentiment_score=float(row["sentiment_score"]),
            topic=str(row["topic"]),
            timestamp=_parse_datetime(row["timestamp"]),
        )
        records.append(record)

    return records


def load_qc_indicators(csv_path: str) -> List[QCIndicatorRecord]:
    """加载质控指标数据CSV文件

    Args:
        csv_path: CSV文件路径

    Returns:
        QCIndicatorRecord列表

    Raises:
        FileNotFoundError: 文件不存在时
        ValueError: 数据格式不正确时
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"质控指标数据文件不存在: {csv_path}\n"
            "请检查文件路径是否正确，或使用 load_all_data() 自动查找 data/ 目录"
        )

    df = pd.read_csv(csv_path)

    # 验证必需列
    required_columns = ["department", "indicator_name", "value", "timestamp", "threshold"]
    _validate_columns(df, required_columns, csv_path)

    # 转换数据
    records = []
    for _, row in df.iterrows():
        record = QCIndicatorRecord(
            department=str(row["department"]),
            indicator_name=str(row["indicator_name"]),
            value=float(row["value"]),
            timestamp=_parse_datetime(row["timestamp"]),
            threshold=float(row["threshold"]),
        )
        records.append(record)

    return records


def load_satisfaction(csv_path: str) -> List[SatisfactionRecord]:
    """加载满意度数据CSV文件

    Args:
        csv_path: CSV文件路径

    Returns:
        SatisfactionRecord列表

    Raises:
        FileNotFoundError: 文件不存在时
        ValueError: 数据格式不正确时
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"满意度数据文件不存在: {csv_path}\n"
            "请检查文件路径是否正确，或使用 load_all_data() 自动查找 data/ 目录"
        )

    df = pd.read_csv(csv_path)

    # 验证必需列
    required_columns = ["department", "survey_score", "response_count", "timestamp"]
    _validate_columns(df, required_columns, csv_path)

    # 转换数据
    records = []
    for _, row in df.iterrows():
        record = SatisfactionRecord(
            department=str(row["department"]),
            survey_score=float(row["survey_score"]),
            response_count=int(row["response_count"]),
            timestamp=_parse_datetime(row["timestamp"]),
        )
        records.append(record)

    return records


def load_all_data(data_dir: str) -> Dict[str, Any]:
    """加载所有CSV数据文件

    Args:
        data_dir: 数据目录路径

    Returns:
        包含所有数据的字典:
        {
            "complaints": List[ComplaintRecord],
            "sentiment": List[SentimentRecord],
            "qc_indicators": List[QCIndicatorRecord],
            "satisfaction": List[SatisfactionRecord],
            "metadata": {
                "data_dir": str,
                "loaded_files": List[str],
                "record_counts": Dict[str, int]
            }
        }

    Raises:
        FileNotFoundError: 数据目录不存在时
        ValueError: 必要的CSV文件缺失时
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"数据目录不存在: {data_dir}\n"
            "请检查目录路径是否正确"
        )

    result = {
        "complaints": [],
        "sentiment": [],
        "qc_indicators": [],
        "satisfaction": [],
        "metadata": {
            "data_dir": data_dir,
            "loaded_files": [],
            "record_counts": {}
        }
    }

    # 加载投诉数据
    complaints_path = os.path.join(data_dir, DATA_FILES["complaints"])
    if os.path.exists(complaints_path):
        result["complaints"] = load_complaints(complaints_path)
        result["metadata"]["loaded_files"].append(complaints_path)
        result["metadata"]["record_counts"]["complaints"] = len(result["complaints"])
    else:
        raise FileNotFoundError(
            f"投诉数据文件不存在: {complaints_path}\n"
            "data/ 目录中必须包含 complaints.csv 文件"
        )

    # 加载舆情数据
    sentiment_path = os.path.join(data_dir, DATA_FILES["sentiment"])
    if os.path.exists(sentiment_path):
        result["sentiment"] = load_sentiment(sentiment_path)
        result["metadata"]["loaded_files"].append(sentiment_path)
        result["metadata"]["record_counts"]["sentiment"] = len(result["sentiment"])
    else:
        raise FileNotFoundError(
            f"舆情数据文件不存在: {sentiment_path}\n"
            "data/ 目录中必须包含 sentiment.csv 文件"
        )

    # 加载质控指标数据
    qc_path = os.path.join(data_dir, DATA_FILES["qc_indicators"])
    if os.path.exists(qc_path):
        result["qc_indicators"] = load_qc_indicators(qc_path)
        result["metadata"]["loaded_files"].append(qc_path)
        result["metadata"]["record_counts"]["qc_indicators"] = len(result["qc_indicators"])
    else:
        raise FileNotFoundError(
            f"质控指标数据文件不存在: {qc_path}\n"
            "data/ 目录中必须包含 qc_indicators.csv 文件"
        )

    # 加载满意度数据
    satisfaction_path = os.path.join(data_dir, DATA_FILES["satisfaction"])
    if os.path.exists(satisfaction_path):
        result["satisfaction"] = load_satisfaction(satisfaction_path)
        result["metadata"]["loaded_files"].append(satisfaction_path)
        result["metadata"]["record_counts"]["satisfaction"] = len(result["satisfaction"])
    else:
        raise FileNotFoundError(
            f"满意度数据文件不存在: {satisfaction_path}\n"
            "data/ 目录中必须包含 satisfaction.csv 文件"
        )

    return result


__all__ = [
    "load_complaints",
    "load_sentiment",
    "load_qc_indicators",
    "load_satisfaction",
    "load_all_data",
]
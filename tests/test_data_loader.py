"""医疗纠纷暴发预测系统 - 数据加载模块测试"""

import os
import tempfile
import pytest
from datetime import datetime

import pandas as pd

from src.data_loader import (
    load_complaints,
    load_sentiment,
    load_qc_indicators,
    load_satisfaction,
    load_all_data,
    _validate_columns,
    _parse_datetime,
)


class TestValidateColumns:
    """测试列验证功能"""

    def test_validate_columns_success(self):
        """测试必需的列都存在时验证通过"""
        df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})
        # 不应抛出异常
        _validate_columns(df, ["col1", "col2"], "test.csv")

    def test_validate_columns_missing(self):
        """测试缺少必需列时抛出 ValueError"""
        df = pd.DataFrame({"col1": [1, 2]})
        with pytest.raises(ValueError) as exc_info:
            _validate_columns(df, ["col1", "col2"], "test.csv")
        assert "col2" in str(exc_info.value)


class TestParseDatetime:
    """测试日期时间解析功能"""

    def test_parse_datetime_from_datetime(self):
        """测试 datetime 对象直接返回"""
        dt = datetime(2024, 1, 15, 10, 30, 0)
        result = _parse_datetime(dt)
        assert result == dt

    def test_parse_datetime_from_string_yyyy_mm_dd(self):
        """测试 YYYY-MM-DD 格式解析"""
        result = _parse_datetime("2024-01-15")
        assert result.year == 2024
        assert result.month == 1
        assert result.day == 15

    def test_parse_datetime_from_string_with_time(self):
        """测试 YYYY-MM-DD HH:MM:SS 格式解析"""
        result = _parse_datetime("2024-01-15 10:30:00")
        assert result.year == 2024
        assert result.month == 1
        assert result.day == 15
        assert result.hour == 10
        assert result.minute == 30

    def test_parse_datetime_invalid_string(self):
        """测试无效字符串返回当前时间"""
        result = _parse_datetime("invalid-date")
        assert isinstance(result, datetime)


class TestLoadComplaints:
    """测试投诉数据加载"""

    def test_load_complaints_success(self):
        """测试成功加载投诉数据"""
        # 创建临时 CSV 文件
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as f:
            f.write("patient_id,department,complaint_text,timestamp,severity_score\n")
            f.write("P001,内科,服务态度差,2024-01-15,7.5\n")
            f.write("P002,外科,等待时间过长,2024-01-16,5.0\n")
            temp_path = f.name

        try:
            records = load_complaints(temp_path)
            assert len(records) == 2
            assert records[0].patient_id == "P001"
            assert records[0].department == "内科"
            assert records[0].severity_score == 7.5
            assert records[1].department == "外科"
        finally:
            os.unlink(temp_path)

    def test_load_complaints_file_not_found(self):
        """测试文件不存在时抛出 FileNotFoundError"""
        with pytest.raises(FileNotFoundError) as exc_info:
            load_complaints("nonexistent_file.csv")
        assert "不存在" in str(exc_info.value)

    def test_load_complaints_missing_columns(self):
        """测试缺少必需列时抛出 ValueError"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as f:
            f.write("patient_id,department\n")
            f.write("P001,内科\n")
            temp_path = f.name

        try:
            with pytest.raises(ValueError) as exc_info:
                load_complaints(temp_path)
            assert "缺少必需列" in str(exc_info.value)
        finally:
            os.unlink(temp_path)


class TestLoadSentiment:
    """测试舆情数据加载"""

    def test_load_sentiment_success(self):
        """测试成功加载舆情数据"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as f:
            f.write("source,department,sentiment_score,topic,timestamp\n")
            f.write("微博,内科,-0.5,服务态度,2024-01-15\n")
            f.write("大众点评,外科,-0.3,等待时间,2024-01-16\n")
            temp_path = f.name

        try:
            records = load_sentiment(temp_path)
            assert len(records) == 2
            assert records[0].source == "微博"
            assert records[0].sentiment_score == -0.5
            assert records[1].department == "外科"
        finally:
            os.unlink(temp_path)


class TestLoadQCIndicators:
    """测试质控指标数据加载"""

    def test_load_qc_indicators_success(self):
        """测试成功加载质控指标数据"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as f:
            f.write("department,indicator_name,value,timestamp,threshold\n")
            f.write("内科,感染率,2.5,2024-01-15,3.0\n")
            f.write("外科,手术并发症率,1.2,2024-01-16,1.0\n")
            temp_path = f.name

        try:
            records = load_qc_indicators(temp_path)
            assert len(records) == 2
            assert records[0].department == "内科"
            assert records[0].value == 2.5
            assert records[1].threshold == 1.0
        finally:
            os.unlink(temp_path)


class TestLoadSatisfaction:
    """测试满意度数据加载"""

    def test_load_satisfaction_success(self):
        """测试成功加载满意度数据"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as f:
            f.write("department,survey_score,response_count,timestamp\n")
            f.write("内科,75.5,100,2024-01-15\n")
            f.write("外科,82.0,80,2024-01-16\n")
            temp_path = f.name

        try:
            records = load_satisfaction(temp_path)
            assert len(records) == 2
            assert records[0].department == "内科"
            assert records[0].survey_score == 75.5
            assert records[0].response_count == 100
        finally:
            os.unlink(temp_path)


class TestLoadAllData:
    """测试加载所有数据"""

    def test_load_all_data_success(self):
        """测试成功加载所有数据文件"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # 创建投诉数据
            complaints_path = os.path.join(temp_dir, "complaints.csv")
            pd.DataFrame({
                "patient_id": ["P001"],
                "department": ["内科"],
                "complaint_text": ["服务态度差"],
                "timestamp": ["2024-01-15"],
                "severity_score": [7.5],
            }).to_csv(complaints_path, index=False)

            # 创建舆情数据
            sentiment_path = os.path.join(temp_dir, "sentiment.csv")
            pd.DataFrame({
                "source": ["微博"],
                "department": ["内科"],
                "sentiment_score": [-0.5],
                "topic": ["服务态度"],
                "timestamp": ["2024-01-15"],
            }).to_csv(sentiment_path, index=False)

            # 创建质控指标数据
            qc_path = os.path.join(temp_dir, "qc_indicators.csv")
            pd.DataFrame({
                "department": ["内科"],
                "indicator_name": ["感染率"],
                "value": [2.5],
                "timestamp": ["2024-01-15"],
                "threshold": [3.0],
            }).to_csv(qc_path, index=False)

            # 创建满意度数据
            satisfaction_path = os.path.join(temp_dir, "satisfaction.csv")
            pd.DataFrame({
                "department": ["内科"],
                "survey_score": [75.5],
                "response_count": [100],
                "timestamp": ["2024-01-15"],
            }).to_csv(satisfaction_path, index=False)

            # 加载所有数据
            result = load_all_data(temp_dir)

            assert len(result["complaints"]) == 1
            assert len(result["sentiment"]) == 1
            assert len(result["qc_indicators"]) == 1
            assert len(result["satisfaction"]) == 1
            assert result["metadata"]["data_dir"] == temp_dir
            assert len(result["metadata"]["loaded_files"]) == 4

    def test_load_all_data_missing_directory(self):
        """测试数据目录不存在时抛出 FileNotFoundError"""
        with pytest.raises(FileNotFoundError) as exc_info:
            load_all_data("nonexistent_directory")
        assert "目录不存在" in str(exc_info.value)

    def test_load_all_data_missing_file(self):
        """测试缺少必需文件时抛出 FileNotFoundError"""
        with tempfile.TemporaryDirectory() as temp_dir:
            with pytest.raises(FileNotFoundError) as exc_info:
                load_all_data(temp_dir)
            assert "不存在" in str(exc_info.value)

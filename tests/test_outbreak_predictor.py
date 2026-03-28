"""医疗纠纷暴发预测系统 - 暴发预警模块测试"""

import numpy as np
import pandas as pd
import pytest
from datetime import datetime

from src.outbreak_predictor import (
    OUTBREAK_THRESHOLDS,
    OutbreakWindow,
    RiskDepartment,
    AlertInfo,
    find_outbreak_windows,
    identify_risk_departments,
    compute_outbreak_intensity,
    predict_outbreak,
    generate_alert_text,
    _get_risk_level,
    _identify_main_driver,
)


class TestOutbreakThresholds:
    """测试暴发阈值配置"""

    def test_threshold_keys(self):
        """测试包含所有阈值等级"""
        assert "low" in OUTBREAK_THRESHOLDS
        assert "medium" in OUTBREAK_THRESHOLDS
        assert "high" in OUTBREAK_THRESHOLDS
        assert "critical" in OUTBREAK_THRESHOLDS

    def test_threshold_order(self):
        """测试阈值递增"""
        assert OUTBREAK_THRESHOLDS["low"] < OUTBREAK_THRESHOLDS["medium"]
        assert OUTBREAK_THRESHOLDS["medium"] < OUTBREAK_THRESHOLDS["high"]
        assert OUTBREAK_THRESHOLDS["high"] < OUTBREAK_THRESHOLDS["critical"]


class TestGetRiskLevel:
    """测试风险等级判定"""

    def test_low_risk(self):
        """测试低风险"""
        assert _get_risk_level(0.3) == "low"
        assert _get_risk_level(0.49) == "low"

    def test_medium_risk(self):
        """测试中风险"""
        # threshold medium = 1.0, so >= 1.0 and < 2.0 is medium
        assert _get_risk_level(1.0) == "medium"
        assert _get_risk_level(1.5) == "medium"

    def test_high_risk(self):
        """测试高风险"""
        # threshold high = 2.0, so >= 2.0 and < 3.5 is high
        assert _get_risk_level(2.0) == "high"
        assert _get_risk_level(3.0) == "high"

    def test_critical_risk(self):
        """测试极高风险"""
        assert _get_risk_level(3.6) == "critical"
        assert _get_risk_level(5.0) == "critical"


class TestFindOutbreakWindows:
    """测试暴发窗口检测"""

    def test_find_outbreak_windows_empty(self):
        """测试空序列"""
        series = pd.Series([], index=pd.DatetimeIndex([]))
        result = find_outbreak_windows(series)
        assert result == []

    def test_find_outbreak_windows_below_threshold(self):
        """测试所有值都低于阈值"""
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        series = pd.Series([0.3, 0.4, 0.5, 0.3, 0.4], index=dates)
        result = find_outbreak_windows(series, threshold=1.0)
        assert result == []

    def test_find_outbreak_windows_single_window(self):
        """测试单一暴发窗口"""
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        series = pd.Series([0.3, 1.5, 2.0, 1.8, 0.5, 0.3, 0.4, 0.3, 0.3, 0.3], index=dates)
        result = find_outbreak_windows(series, threshold=1.0)

        assert len(result) == 1
        assert result[0].start_date == pd.Timestamp("2024-01-02")
        assert result[0].end_date == pd.Timestamp("2024-01-04")
        assert result[0].duration_days == 3
        assert result[0].risk_level in ["medium", "high", "critical"]

    def test_find_outbreak_windows_multiple_windows(self):
        """测试多个暴发窗口"""
        dates = pd.date_range("2024-01-01", periods=15, freq="D")
        series = pd.Series(
            [0.3, 1.5, 2.0, 1.8, 0.3,  # 第一个暴发
             0.3, 0.4, 0.3,            # 平静期
             0.3, 1.2, 1.5, 1.3, 0.3,  # 第二个暴发
             0.3, 0.3],
            index=dates
        )
        result = find_outbreak_windows(series, threshold=1.0)
        assert len(result) == 2

    def test_find_outbreak_windows_continuous_high(self):
        """测试连续高于阈值的情况"""
        dates = pd.date_range("2024-01-01", periods=7, freq="D")
        series = pd.Series([1.5, 1.6, 1.4, 1.7, 1.5, 1.3, 1.2], index=dates)
        result = find_outbreak_windows(series, threshold=1.0)
        assert len(result) == 1
        assert result[0].duration_days == 7


class TestIdentifyRiskDepartments:
    """测试风险科室识别"""

    def test_identify_risk_departments_empty(self):
        """测试空输入"""
        result = identify_risk_departments({})
        assert result == []

    def test_identify_risk_departments_single(self):
        """测试单个科室"""
        scores = {
            "内科": {
                "complaint": 5.0,
                "sentiment": 3.0,
                "qc": 2.0,
                "satisfaction": 1.0,
                "overall": 3.0,
                "risk_level": "high",
            }
        }
        result = identify_risk_departments(scores)
        assert len(result) == 1
        assert result[0].department == "内科"
        assert result[0].risk_score == 3.0

    def test_identify_risk_departments_top_n(self):
        """测试返回前 N 个科室"""
        scores = {
            "内科": {"overall": 5.0, "risk_level": "critical", "complaint": 5.0, "sentiment": 5.0, "qc": 5.0, "satisfaction": 5.0},
            "外科": {"overall": 3.0, "risk_level": "high", "complaint": 3.0, "sentiment": 3.0, "qc": 3.0, "satisfaction": 3.0},
            "儿科": {"overall": 4.0, "risk_level": "high", "complaint": 4.0, "sentiment": 4.0, "qc": 4.0, "satisfaction": 4.0},
            "妇产科": {"overall": 1.0, "risk_level": "low", "complaint": 1.0, "sentiment": 1.0, "qc": 1.0, "satisfaction": 1.0},
        }
        result = identify_risk_departments(scores, top_n=2)
        assert len(result) == 2
        assert result[0].department == "内科"  # 最高分
        assert result[1].department == "儿科"   # 第二高分

    def test_identify_risk_departments_sorted(self):
        """测试结果按风险评分降序排列"""
        scores = {
            "低风险科": {"overall": 1.0, "risk_level": "low", "complaint": 1.0, "sentiment": 1.0, "qc": 1.0, "satisfaction": 1.0},
            "高风险科": {"overall": 5.0, "risk_level": "critical", "complaint": 5.0, "sentiment": 5.0, "qc": 5.0, "satisfaction": 5.0},
        }
        result = identify_risk_departments(scores)
        assert result[0].risk_score >= result[1].risk_score


class TestIdentifyMainDriver:
    """测试主要风险驱动因素识别"""

    def test_complaint_driver(self):
        """测试投诉驱动"""
        scores = {"complaint": 5.0, "sentiment": 1.0, "qc": 1.0, "satisfaction": 1.0}
        driver = _identify_main_driver(scores)
        assert "投诉" in driver

    def test_sentiment_driver(self):
        """测试舆情驱动"""
        scores = {"complaint": 1.0, "sentiment": 5.0, "qc": 1.0, "satisfaction": 1.0}
        driver = _identify_main_driver(scores)
        assert "舆情" in driver

    def test_multi_factor(self):
        """测试多因素综合"""
        scores = {"complaint": 2.0, "sentiment": 2.0, "qc": 2.0, "satisfaction": 2.0}
        driver = _identify_main_driver(scores)
        assert driver == "多因素综合"


class TestComputeOutbreakIntensity:
    """测试暴发强度计算"""

    def test_compute_outbreak_intensity_empty(self):
        """测试空窗口列表"""
        result = compute_outbreak_intensity([])
        assert result == 0.0

    def test_compute_outbreak_intensity_single_window(self):
        """测试单个暴发窗口"""
        windows = [
            OutbreakWindow(
                start_date=pd.Timestamp("2024-01-01"),
                end_date=pd.Timestamp("2024-01-03"),
                duration_days=3,
                peak_risk=2.5,
                avg_risk=2.0,
                risk_level="high",
            )
        ]
        result = compute_outbreak_intensity(windows)
        assert 0.0 <= result <= 10.0

    def test_compute_outbreak_intensity_multiple_windows(self):
        """测试多个暴发窗口"""
        windows = [
            OutbreakWindow(
                start_date=pd.Timestamp("2024-01-01"),
                end_date=pd.Timestamp("2024-01-03"),
                duration_days=3,
                peak_risk=2.5,
                avg_risk=2.0,
                risk_level="high",
            ),
            OutbreakWindow(
                start_date=pd.Timestamp("2024-01-10"),
                end_date=pd.Timestamp("2024-01-15"),
                duration_days=6,
                peak_risk=3.0,
                avg_risk=2.5,
                risk_level="critical",
            ),
        ]
        result = compute_outbreak_intensity(windows)
        assert 0.0 <= result <= 10.0

    def test_longer_duration_higher_intensity(self):
        """测试持续时间越长强度越高"""
        windows_short = [
            OutbreakWindow(
                start_date=pd.Timestamp("2024-01-01"),
                end_date=pd.Timestamp("2024-01-02"),
                duration_days=2,
                peak_risk=2.0,
                avg_risk=2.0,
                risk_level="medium",
            )
        ]
        windows_long = [
            OutbreakWindow(
                start_date=pd.Timestamp("2024-01-01"),
                end_date=pd.Timestamp("2024-01-10"),
                duration_days=10,
                peak_risk=2.0,
                avg_risk=2.0,
                risk_level="medium",
            )
        ]
        intensity_short = compute_outbreak_intensity(windows_short)
        intensity_long = compute_outbreak_intensity(windows_long)
        assert intensity_long >= intensity_short


class TestPredictOutbreak:
    """测试暴发预测"""

    def test_predict_outbreak_empty(self):
        """测试空数据框"""
        df = pd.DataFrame()
        result = predict_outbreak(df)
        assert result == {"overall": 0.0, "short_term": 0.0, "medium_term": 0.0}

    def test_predict_outbreak_too_short(self):
        """测试数据太少"""
        df = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
        result = predict_outbreak(df)
        assert result["overall"] == 0.0

    def test_predict_outbreak_success(self):
        """测试正常预测"""
        # 创建 30 天的数据
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        df = pd.DataFrame({
            "内科_投诉": list(range(30)),
            "内科_舆情": list(range(15, 45)),
        }, index=dates)

        result = predict_outbreak(df)
        assert "overall" in result
        assert "short_term" in result
        assert "medium_term" in result
        assert 0.0 <= result["overall"] <= 10.0


class TestGenerateAlertText:
    """测试预警文本生成"""

    def test_generate_alert_text_no_windows(self):
        """测试无暴发窗口"""
        result = generate_alert_text("内科", [], 0.5)

        assert isinstance(result, AlertInfo)
        assert result.department == "内科"
        assert result.risk_level == "low"
        assert "未检测到" in result.alert_text

    def test_generate_alert_text_with_windows(self):
        """测试有暴发窗口"""
        windows = [
            OutbreakWindow(
                start_date=pd.Timestamp("2024-01-01"),
                end_date=pd.Timestamp("2024-01-05"),
                duration_days=5,
                peak_risk=2.5,
                avg_risk=2.0,
                risk_level="high",
            )
        ]
        result = generate_alert_text("外科", windows, 2.5)

        assert result.department == "外科"
        assert result.risk_level == "high"
        assert "暴发区间" in result.alert_text
        assert "2024-01-01" in result.alert_text
        assert "2024-01-05" in result.alert_text
        assert len(result.recommended_actions) > 0

    def test_generate_alert_text_multiple_windows(self):
        """测试多个暴发窗口"""
        windows = [
            OutbreakWindow(
                start_date=pd.Timestamp("2024-01-01"),
                end_date=pd.Timestamp("2024-01-03"),
                duration_days=3,
                peak_risk=2.0,
                avg_risk=1.5,
                risk_level="medium",
            ),
            OutbreakWindow(
                start_date=pd.Timestamp("2024-01-10"),
                end_date=pd.Timestamp("2024-01-12"),
                duration_days=3,
                peak_risk=2.5,
                avg_risk=2.0,
                risk_level="high",
            ),
        ]
        result = generate_alert_text("儿科", windows, 3.0)

        assert "2" in result.alert_text  # 包含暴发周期数
        assert "演变" in result.alert_text

    def test_generate_alert_text_critical(self):
        """测试极高风险预警"""
        windows = [
            OutbreakWindow(
                start_date=pd.Timestamp("2024-01-01"),
                end_date=pd.Timestamp("2024-01-10"),
                duration_days=10,
                peak_risk=5.0,
                avg_risk=4.0,
                risk_level="critical",
            )
        ]
        result = generate_alert_text("急诊科", windows, 5.0)

        assert result.risk_level == "critical"
        assert "立即" in result.recommended_actions[0]
        assert "24小时" in result.recommended_actions[-1]

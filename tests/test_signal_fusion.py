"""医疗纠纷暴发预测系统 - 信号融合模块测试"""

import numpy as np
import pandas as pd
import pytest

from src.signal_fusion import (
    SIGNAL_WEIGHTS,
    compute_anomaly_score_per_signal,
    fuse_multi_signal_anomaly,
    compute_department_risk,
    compute_time_window_risk,
)


class TestSignalWeights:
    """测试信号权重配置"""

    def test_signal_weights_sum(self):
        """测试权重总和为 1"""
        total = sum(SIGNAL_WEIGHTS.values())
        assert abs(total - 1.0) < 0.01

    def test_signal_weights_keys(self):
        """测试权重包含所有信号类型"""
        assert "complaint" in SIGNAL_WEIGHTS
        assert "sentiment" in SIGNAL_WEIGHTS
        assert "qc" in SIGNAL_WEIGHTS
        assert "satisfaction" in SIGNAL_WEIGHTS


class TestComputeAnomalyScorePerSignal:
    """测试单信号异常评分计算"""

    def test_empty_series(self):
        """测试空序列返回 0"""
        series = pd.Series([])
        score = compute_anomaly_score_per_signal(series, [])
        assert score == 0.0

    def test_series_too_short(self):
        """测试序列太短返回 0"""
        series = pd.Series([1.0])
        score = compute_anomaly_score_per_signal(series, [0])
        assert score == 0.0

    def test_no_changepoints(self):
        """测试无变点时使用波动性评分"""
        series = pd.Series([1.0, 1.1, 0.9, 1.05, 0.95])
        score = compute_anomaly_score_per_signal(series, [])
        assert 0.0 <= score <= 10.0

    def test_with_changepoints_normal(self):
        """测试正常变点检测"""
        # 创建有变点的序列
        series = pd.Series(
            [1.0, 1.1, 0.9, 1.0, 1.05] +  # 变点前
            [5.0, 5.1, 4.9, 5.0, 5.05]     # 变点后
        )
        score = compute_anomaly_score_per_signal(series, [5])
        assert 0.0 <= score <= 10.0

    def test_score_clamped_to_range(self):
        """测试评分被限制在 0-10 范围内"""
        # 创建增幅巨大的序列
        series = pd.Series(
            [0.01, 0.01, 0.01] +
            [100.0, 100.0, 100.0]
        )
        score = compute_anomaly_score_per_signal(series, [3])
        assert 0.0 <= score <= 10.0


class TestFuseMultiSignalAnomaly:
    """测试多信号融合"""

    def test_fuse_multi_signal_empty(self):
        """测试空输入"""
        result = fuse_multi_signal_anomaly({}, {}, {}, {})
        assert result == {}

    def test_fuse_multi_signal_single_source(self):
        """测试单一信号源"""
        result = fuse_multi_signal_anomaly(
            {"内科": 5.0}, {}, {}, {}
        )
        # 应该只使用投诉权重
        expected = 5.0 * SIGNAL_WEIGHTS["complaint"]
        assert abs(result["内科"] - expected) < 0.001

    def test_fuse_multi_signal_all_sources(self):
        """测试所有信号源融合"""
        result = fuse_multi_signal_anomaly(
            {"内科": 4.0},
            {"内科": 3.0},
            {"内科": 2.0},
            {"内科": 1.0},
        )
        # 计算期望值
        expected = (
            4.0 * SIGNAL_WEIGHTS["complaint"] +
            3.0 * SIGNAL_WEIGHTS["sentiment"] +
            2.0 * SIGNAL_WEIGHTS["qc"] +
            1.0 * SIGNAL_WEIGHTS["satisfaction"]
        )
        assert abs(result["内科"] - expected) < 0.001

    def test_fuse_multi_signal_missing_sources(self):
        """测试部分信号源缺失"""
        result = fuse_multi_signal_anomaly(
            {"内科": 4.0, "外科": 3.0},
            {"内科": 2.0},
            {},
            {"外科": 1.0},
        )
        assert "内科" in result
        assert "外科" in result
        # 验证缺失的信号使用默认值 0
        expected_内科 = 4.0 * SIGNAL_WEIGHTS["complaint"] + 2.0 * SIGNAL_WEIGHTS["sentiment"]
        expected_外科 = 3.0 * SIGNAL_WEIGHTS["complaint"] + 1.0 * SIGNAL_WEIGHTS["satisfaction"]
        assert abs(result["内科"] - expected_内科) < 0.001
        assert abs(result["外科"] - expected_外科) < 0.001


class TestComputeDepartmentRisk:
    """测试科室风险计算"""

    def test_compute_department_risk_empty(self):
        """测试空输入"""
        result = compute_department_risk({})
        assert result == {}

    def test_compute_department_risk_single(self):
        """测试单个科室"""
        signals = {
            "内科": {
                "complaint": 5.0,
                "sentiment": 3.0,
                "qc": 2.0,
                "satisfaction": 1.0,
            }
        }
        result = compute_department_risk(signals)

        assert "内科" in result
        assert "complaint" in result["内科"]
        assert "overall" in result["内科"]
        assert "risk_level" in result["内科"]

    def test_compute_department_risk_levels(self):
        """测试风险等级判定"""
        # 测试 critical 级别
        signals = {
            "科室A": {
                "complaint": 10.0,
                "sentiment": 10.0,
                "qc": 10.0,
                "satisfaction": 10.0,
            }
        }
        result = compute_department_risk(signals)
        assert result["科室A"]["risk_level"] == "critical"

        # 测试 low 级别
        signals = {
            "科室B": {
                "complaint": 0.5,
                "sentiment": 0.5,
                "qc": 0.5,
                "satisfaction": 0.5,
            }
        }
        result = compute_department_risk(signals)
        assert result["科室B"]["risk_level"] == "low"

    def test_compute_department_risk_multiple(self):
        """测试多个科室"""
        signals = {
            "内科": {"complaint": 5.0, "sentiment": 3.0, "qc": 2.0, "satisfaction": 1.0},
            "外科": {"complaint": 2.0, "sentiment": 2.0, "qc": 2.0, "satisfaction": 2.0},
        }
        result = compute_department_risk(signals)
        assert len(result) == 2
        assert result["内科"]["overall"] > result["外科"]["overall"]


class TestComputeTimeWindowRisk:
    """测试时间窗口风险计算"""

    def test_compute_time_window_risk_empty(self):
        """测试空数据框"""
        df = pd.DataFrame()
        result = compute_time_window_risk(df)
        assert result.empty

    def test_compute_time_window_risk_single_column(self):
        """测试单列数据"""
        df = pd.DataFrame({
            "内科_投诉": [1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5],
        })
        result = compute_time_window_risk(df, window_size=3)

        assert not result.empty
        assert "overall_risk" in result.columns

    def test_compute_time_window_risk_multiple_columns(self):
        """测试多列数据"""
        df = pd.DataFrame({
            "内科_投诉": [1.0, 2.0, 3.0, 4.0, 5.0],
            "内科_舆情": [0.5, 1.0, 1.5, 2.0, 2.5],
            "外科_投诉": [2.0, 2.5, 3.0, 3.5, 4.0],
        })
        result = compute_time_window_risk(df, window_size=3)

        assert len(result) == 5
        assert "overall_risk" in result.columns

    def test_compute_time_window_risk_window_size(self):
        """测试不同窗口大小"""
        df = pd.DataFrame({
            "内科_投诉": range(20),
        })
        result_7 = compute_time_window_risk(df, window_size=7)
        result_14 = compute_time_window_risk(df, window_size=14)

        assert len(result_7) == len(result_14)

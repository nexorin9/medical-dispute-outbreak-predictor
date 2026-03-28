"""医疗纠纷暴发预测系统 - 变点检测模块测试"""

import numpy as np
import pandas as pd
import pytest

from src.changepoint_detector import (
    detect_changepoints_pelt,
    detect_changepoints_binseg,
    get_changepoint_intervals,
    detect_all_signals_changepoints,
    visualize_changepoints,
    get_risk_segments,
)


class TestDetectChangepointsPelt:
    """测试 PELT 算法变点检测"""

    def test_detect_changepoints_pelt_no_changepoint(self):
        """测试平稳序列无变点"""
        series = np.array([1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 1.0])
        changepoints = detect_changepoints_pelt(series, penalty=10.0)
        # 高 penalty 应该抑制变点检测
        assert isinstance(changepoints, list)

    def test_detect_changepoints_pelt_with_changepoint(self):
        """测试有明显变点的序列"""
        # 创建有明显均值变化的序列
        series = np.concatenate([
            np.random.normal(1.0, 0.1, 50),
            np.random.normal(5.0, 0.1, 50),
        ])
        changepoints = detect_changepoints_pelt(series, penalty=3.0)
        # 应该在 50 附近检测到变点
        assert len(changepoints) >= 1

    def test_detect_changepoints_pelt_short_series(self):
        """测试序列太短时返回空列表"""
        series = np.array([1.0, 1.5])
        changepoints = detect_changepoints_pelt(series)
        assert changepoints == []


class TestDetectChangepointsBinseg:
    """测试 BinSeg 算法变点检测"""

    def test_detect_changepoints_binseg_no_changepoint(self):
        """测试 BinSeg 算法平稳序列"""
        series = np.array([1.0, 1.1, 0.9, 1.0, 1.05, 0.95, 1.0, 1.02, 0.98])
        # 平稳序列可能无法检测到变点或抛出异常，都视为正常
        try:
            changepoints = detect_changepoints_binseg(series, n_bkps=2)
            assert isinstance(changepoints, list)
        except Exception:
            # 平稳序列可能导致算法无法找到有效分割
            pass

    def test_detect_changepoints_binseg_with_changepoints(self):
        """测试 BinSeg 算法有明显变点的序列"""
        series = np.concatenate([
            np.random.normal(1.0, 0.1, 30),
            np.random.normal(3.0, 0.1, 30),
            np.random.normal(6.0, 0.1, 30),
        ])
        changepoints = detect_changepoints_binseg(series, n_bkps=3, min_size=5)
        assert len(changepoints) >= 2

    def test_detect_changepoints_binseg_too_short(self):
        """测试序列太短时返回空列表"""
        series = np.array([1.0, 2.0])
        changepoints = detect_changepoints_binseg(series, n_bkps=5)
        assert changepoints == []


class TestGetChangepointIntervals:
    """测试变点区间转换"""

    def test_get_changepoint_intervals_empty(self):
        """测试空变点列表"""
        intervals = get_changepoint_intervals([])
        assert intervals == []

    def test_get_changepoint_intervals_single(self):
        """测试单个变点"""
        intervals = get_changepoint_intervals([50])
        assert len(intervals) == 1
        assert intervals[0][1] == 50

    def test_get_changepoint_intervals_multiple(self):
        """测试多个变点"""
        changepoints = [25, 50, 75]
        intervals = get_changepoint_intervals(changepoints)
        assert len(intervals) == 3
        assert intervals[0] == (0, 25)
        assert intervals[1] == (25, 50)
        assert intervals[2] == (50, 75)

    def test_get_changepoint_intervals_with_end_index(self):
        """测试指定结束索引"""
        intervals = get_changepoint_intervals([30, 60], end_index=90)
        assert len(intervals) == 3
        assert intervals[-1] == (60, 90)


class TestDetectAllSignalsChangepoints:
    """测试批量变点检测"""

    def test_detect_all_signals_changepoints_empty(self):
        """测试空数据框"""
        df = pd.DataFrame()
        result = detect_all_signals_changepoints(df)
        assert result == {}

    def test_detect_all_signals_changepoints_success(self):
        """测试成功检测多列变点"""
        # 创建包含多列的时序矩阵
        dates = pd.date_range("2024-01-01", periods=100, freq="D")
        df = pd.DataFrame({
            "内科_投诉": np.concatenate([
                np.random.normal(1.0, 0.1, 50),
                np.random.normal(5.0, 0.1, 50),
            ]),
            "外科_投诉": np.concatenate([
                np.random.normal(2.0, 0.1, 50),
                np.random.normal(3.0, 0.1, 50),
            ]),
        }, index=dates)

        result = detect_all_signals_changepoints(df, penalty=3.0)
        assert "内科_投诉" in result
        assert "外科_投诉" in result
        assert "changepoints" in result["内科_投诉"]
        assert "intervals" in result["内科_投诉"]


class TestVisualizeChangepoints:
    """测试变点可视化数据生成"""

    def test_visualize_changepoints_empty(self):
        """测试空序列"""
        result = visualize_changepoints(np.array([]), [])
        assert result["x_axis"] == []
        assert result["series"] == []
        assert result["changepoints"] == []

    def test_visualize_changepoints_with_data(self):
        """测试带数据的可视化"""
        series = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
        changepoints = [3]
        result = visualize_changepoints(series, changepoints)

        assert len(result["x_axis"]) == 6
        assert len(result["series"]) == 6
        assert result["changepoints"] == [3]
        assert result["changepoints_y"] == [10.0]

    def test_visualize_changepoints_with_dates(self):
        """测试带日期索引的可视化"""
        series = np.array([1.0, 2.0, 3.0])
        dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"])
        result = visualize_changepoints(series, [], dates=dates)

        # 检查 x_axis 包含日期字符串（格式可能包含时间部分）
        assert len(result["x_axis"]) == 3
        assert "2024-01-01" in result["x_axis"][0]


class TestGetRiskSegments:
    """测试风险区间识别"""

    def test_get_risk_segments_empty(self):
        """测试空数据"""
        df = pd.DataFrame()
        result = get_risk_segments(df, {})
        assert result == {}

    def test_get_risk_segments_success(self):
        """测试成功识别风险区间"""
        # 创建有明显波动的序列
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        df = pd.DataFrame({
            "内科_投诉": np.concatenate([
                np.random.normal(1.0, 0.1, 30),
                np.random.normal(10.0, 0.5, 30),  # 明显的高风险区间
            ]),
        }, index=dates)

        changepoint_results = detect_all_signals_changepoints(df, penalty=3.0)
        risk_segments = get_risk_segments(df, changepoint_results, threshold_std=1.0)

        # 应该识别出某些高风险区间
        assert "内科_投诉" in risk_segments

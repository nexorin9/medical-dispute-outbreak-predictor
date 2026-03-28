"""医疗纠纷暴发预测系统 - ECharts可视化模块"""

from typing import Any, Dict, List, Set

import pandas as pd

__all__ = [
    "make_risk_timeline_chart",
    "make_signal_heatmap",
    "make_department_risk_bar",
    "make_changepoint_annotation",
    "inject_charts_into_template",
    "make_department_heatmap",
    "make_department_trend_chart",
    "make_alert_timeline",
]


# 风险等级颜色
RISK_COLORS = {
    "critical": "#d32f2f",
    "high": "#f57c00",
    "medium": "#fbc02d",
    "low": "#388e3c",
}

# 信号类型颜色
SIGNAL_COLORS = {
    "complaint": "#e53935",
    "sentiment": "#8e24aa",
    "qc": "#fb8c00",
    "satisfaction": "#43a047",
}


def make_risk_timeline_chart(
    risk_timeseries: pd.Series,
    outbreak_windows: List[Any],
) -> Dict[str, Any]:
    """
    生成ECharts折线图配置：综合风险时间线（含暴发区间高亮标注）。

    Args:
        risk_timeseries: 风险评分时间序列，索引为日期，值为风险评分
        outbreak_windows: 暴发时间窗口列表（OutbreakWindow对象列表）

    Returns:
        ECharts图表配置字典
    """
    if risk_timeseries.empty:
        return {"error": "数据为空，无法生成图表"}

    dates = risk_timeseries.index.tolist()
    values = risk_timeseries.values.tolist()

    # 日期格式化
    x_data = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]

    # 构建暴发区间标注
    mark_area_data = []
    for window in outbreak_windows:
        start = window.start_date.strftime("%Y-%m-%d")
        end = window.end_date.strftime("%Y-%m-%d")
        mark_area_data.append([
            {"name": window.risk_level, "xAxis": start},
            {"xAxis": end},
        ])

    # 构建风险等级阈值线
    mark_line_data = []
    thresholds = [
        (OUTBREAK_THRESHOLDS["low"], "low"),
        (OUTBREAK_THRESHOLDS["medium"], "medium"),
        (OUTBREAK_THRESHOLDS["high"], "high"),
        (OUTBREAK_THRESHOLDS["critical"], "critical"),
    ]
    for value, level in thresholds:
        mark_line_data.append({
            "yAxis": value,
            "label": {
                "formatter": f"{level}: {value}",
                "position": "end",
            },
            "lineStyle": {
                "color": RISK_COLORS[level],
                "type": "dashed",
                "width": 1,
            },
        })

    chart_config = {
        "chart_id": "risk_timeline",
        "title": {
            "text": "纠纷风险天气预报",
            "subtext": "综合风险时间线（含暴发区间预警）",
            "left": "center",
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": lambda params: (
                f"{params[0]['name']}<br/>"
                f"风险评分: <strong>{params[0]['value']:.2f}</strong>"
            ) if params else "",
        },
        "legend": {
            "data": ["综合风险评分"],
            "top": 30,
        },
        "grid": {
            "left": "10%",
            "right": "10%",
            "top": 80,
            "bottom": 60,
        },
        "xAxis": {
            "type": "category",
            "data": x_data,
            "boundaryGap": False,
            "axisLabel": {
                "rotate": 45,
                "interval": max(0, len(x_data) // 20 - 1),
            },
        },
        "yAxis": {
            "type": "value",
            "name": "风险评分",
            "min": 0,
            "axisLabel": {"formatter": "{value}"},
        },
        "series": [
            {
                "name": "综合风险评分",
                "type": "line",
                "data": values,
                "smooth": True,
                "lineStyle": {"width": 3, "color": "#1a73e8"},
                "itemStyle": {"color": "#1a73e8"},
                "areaStyle": {
                    "color": {
                        "type": "linear",
                        "x": 0, "y": 0, "x2": 0, "y2": 1,
                        "colorStops": [
                            {"offset": 0, "color": "rgba(26,115,232,0.4)"},
                            {"offset": 1, "color": "rgba(26,115,232,0.05)"},
                        ],
                    },
                },
                "markArea": {
                    "silent": True,
                    "data": mark_area_data,
                    "itemStyle": {
                        "color": "rgba(250,160,0,0.15)",
                        "borderWidth": 2,
                        "borderColor": "rgba(250,160,0,0.6)",
                    },
                    "emphasis": {
                        "itemStyle": {
                            "color": "rgba(250,160,0,0.25)",
                        },
                    },
                } if mark_area_data else {},
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": mark_line_data,
                },
            },
        ],
        "dataZoom": [
            {
                "type": "inside",
                "start": 0,
                "end": 100,
            },
            {
                "type": "slider",
                "start": 0,
                "end": 100,
                "height": 20,
                "bottom": 10,
            },
        ],
    }

    return chart_config


# 引用阈值（避免循环导入）
OUTBREAK_THRESHOLDS = {
    "low": 0.5,
    "medium": 1.0,
    "high": 2.0,
    "critical": 3.5,
}


def make_signal_heatmap(time_series_matrix: pd.DataFrame) -> Dict[str, Any]:
    """
    生成ECharts热力图配置：展示多指标在不同时间的风险强度。

    Args:
        time_series_matrix: 统一时序矩阵，列为各指标，索引为日期

    Returns:
        ECharts热力图配置字典
    """
    if time_series_matrix.empty:
        return {"error": "数据为空，无法生成图表"}

    # 获取所有指标列
    indicators = time_series_matrix.columns.tolist()
    dates = time_series_matrix.index.tolist()

    # 将宽表转换为热力图需要的格式
    heatmap_data = []
    for i, date in enumerate(dates):
        for j, indicator in enumerate(indicators):
            value = float(time_series_matrix.iloc[i][indicator])
            # 取绝对值使正负信号都显示为强度
            heatmap_data.append([j, i, abs(value)])

    x_data = [ind.replace("complaint_", "投诉-").replace("sentiment_", "舆情-")
              .replace("qc_exceed_", "质控-").replace("satisfaction_", "满意度-")
              for ind in indicators]
    y_data = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates]

    chart_config = {
        "chart_id": "signal_heatmap",
        "title": {
            "text": "多源信号热力图",
            "subtext": "各指标在不同时间的风险强度",
            "left": "center",
        },
        "tooltip": {
            "formatter": lambda params: (
                f"日期: {y_data[int(params.value[1])]}<br/>"
                f"指标: {x_data[int(params.value[0])]}<br/>"
                f"强度: {params.value[2]:.2f}"
            ),
        },
        "grid": {
            "left": "15%",
            "right": "5%",
            "top": 70,
            "bottom": "20%",
        },
        "xAxis": {
            "type": "category",
            "data": x_data,
            "splitArea": {"show": True},
            "axisLabel": {
                "rotate": 45,
                "interval": 0,
                "fontSize": 10,
            },
        },
        "yAxis": {
            "type": "category",
            "data": y_data,
            "splitArea": {"show": True},
            "axisLabel": {
                "interval": max(0, len(y_data) // 15 - 1),
            },
        },
        "visualMap": {
            "min": 0,
            "max": 3,
            "calculable": True,
            "orient": "horizontal",
            "left": "center",
            "top": 10,
            "inRange": {
                "color": ["#e8f5e9", "#c8e6c9", "#fff9c4", "#ffcc80", "#ef9a9a", "#e53935"],
            },
            "textStyle": {"fontSize": 10},
        },
        "series": [{
            "name": "信号强度",
            "type": "heatmap",
            "data": heatmap_data,
            "label": {"show": False},
            "emphasis": {
                "itemStyle": {
                    "shadowBlur": 10,
                    "shadowColor": "rgba(0,0,0,0.3)",
                },
            },
        }],
    }

    return chart_config


def make_department_risk_bar(department_risks: List[Dict]) -> Dict[str, Any]:
    """
    生成ECharts柱状图配置：各科室风险评分对比。

    Args:
        department_risks: 科室风险列表，每个字典包含 department, risk_score, risk_level

    Returns:
        ECharts柱状图配置字典
    """
    if not department_risks:
        return {"error": "数据为空，无法生成图表"}

    departments = [d["department"] for d in department_risks]
    scores = [d["risk_score"] for d in department_risks]
    colors = [RISK_COLORS.get(d.get("risk_level", "low"), "#388e3c") for d in department_risks]

    chart_config = {
        "chart_id": "department_risk_bar",
        "title": {
            "text": "科室风险评分排行榜",
            "subtext": "按综合风险评分排序",
            "left": "center",
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": lambda params: (
                f"{params[0]['name']}<br/>"
                f"风险评分: <strong>{params[0]['value']:.2f}</strong><br/>"
                f"风险等级: {department_risks[params[0]['dataIndex']].get('risk_level', 'low')}"
            ),
        },
        "grid": {
            "left": "20%",
            "right": "15%",
            "top": 70,
            "bottom": 40,
        },
        "xAxis": {
            "type": "value",
            "name": "风险评分",
            "axisLabel": {"formatter": "{value}"},
        },
        "yAxis": {
            "type": "category",
            "data": departments[::-1],  # 倒序，最高的在上面
            "axisLabel": {"fontSize": 11},
        },
        "series": [{
            "name": "风险评分",
            "type": "bar",
            "data": scores[::-1],  # 倒序匹配
            "itemStyle": {
                "color": lambda params: colors[::-1][params.dataIndex],
                "borderRadius": [0, 4, 4, 0],
            },
            "label": {
                "show": True,
                "position": "right",
                "formatter": lambda params: f"{params.value:.1f}",
                "fontSize": 11,
            },
            "emphasis": {
                "itemStyle": {
                    "shadowBlur": 10,
                    "shadowColor": "rgba(0,0,0,0.3)",
                },
            },
        }],
        "graphic": [
            {
                "type": "rect",
                "id": "threshold_high",
                "left": lambda: None,  # 动态计算
                "shape": {"width": 2},
            },
        ],
    }

    # 添加阈值参考线（用 markLine 实现）
    chart_config["series"][0]["markLine"] = {
        "silent": True,
        "symbol": "none",
        "data": [
            {
                "xAxis": OUTBREAK_THRESHOLDS["medium"],
                "label": {"formatter": f"中风险线({OUTBREAK_THRESHOLDS['medium']})", "position": "end"},
                "lineStyle": {"color": RISK_COLORS["medium"], "type": "dashed", "width": 1.5},
            },
            {
                "xAxis": OUTBREAK_THRESHOLDS["high"],
                "label": {"formatter": f"高风险线({OUTBREAK_THRESHOLDS['high']})", "position": "end"},
                "lineStyle": {"color": RISK_COLORS["high"], "type": "dashed", "width": 1.5},
            },
        ],
    }

    return chart_config


def make_changepoint_annotation(
    changepoints_map: Dict[str, List[Any]],
) -> Dict[str, Any]:
    """
    生成变点标注配置（附加到时间线图上）。

    Args:
        changepoints_map: 变点字典，key 为指标名，value 为变点日期/位置列表

    Returns:
        变点标注配置字典（用于注入到主图）
    """
    all_changepoints = []

    for signal_type, changepoints in changepoints_map.items():
        color = SIGNAL_COLORS.get(signal_type, "#666")
        for cp in changepoints:
            if isinstance(cp, dict):
                date = cp.get("date", cp.get("index", ""))
                label = cp.get("label", signal_type)
            else:
                date = str(cp)
                label = signal_type

            all_changepoints.append({
                "date": date,
                "label": label,
                "color": color,
                "signal_type": signal_type,
            })

    # 按日期排序
    all_changepoints.sort(key=lambda x: str(x["date"]))

    # 生成标注点数据
    annotation_data = [
        {
            "name": f"cp_{i}",
            "coord": [cp["date"]],
            "value": cp["label"],
            "itemStyle": {"color": cp["color"]},
        }
        for i, cp in enumerate(all_changepoints)
    ]

    return {
        "annotation_type": "changepoint",
        "changepoints": all_changepoints,
        "markPoint": {
            "symbol": "pin",
            "symbolSize": 40,
            "data": annotation_data,
            "label": {
                "formatter": lambda params: params.data.value,
                "fontSize": 9,
                "color": "#fff",
            },
            "emphasis": {
                "scale": 1.5,
            },
        },
    }


def make_department_heatmap(department_risks: List[Dict]) -> Dict[str, Any]:
    """
    生成ECharts treemap配置：科室风险分布热力图。

    Args:
        department_risks: 科室风险列表，每个字典包含 department, risk_score, risk_level

    Returns:
        ECharts treemap配置字典
    """
    if not department_risks:
        return {"error": "数据为空，无法生成图表"}

    # 构建树形数据
    tree_data = []
    for dept in department_risks:
        risk_level = dept.get("risk_level", "low")
        color = RISK_COLORS.get(risk_level, "#388e3c")
        tree_data.append({
            "name": dept["department"],
            "value": max(dept["risk_score"], 0.1),  # 避免0值
            "risk_level": risk_level,
            "risk_score": dept["risk_score"],
            "itemStyle": {"color": color},
        })

    chart_config = {
        "chart_id": "department_heatmap",
        "title": {
            "text": "科室风险分布图",
            "subtext": "按风险评分大小排列，颜色表示风险等级",
            "left": "center",
        },
        "tooltip": {
            "trigger": "item",
            "formatter": lambda params: (
                f"<strong>{params.name}</strong><br/>"
                f"风险评分: {params.data.risk_score:.2f}<br/>"
                f"风险等级: {params.data.risk_level}"
            ),
        },
        "series": [{
            "name": "科室风险",
            "type": "treemap",
            "width": "90%",
            "height": "80%",
            "top": 70,
            "bottom": 20,
            "left": "5%",
            "right": "5%",
            "label": {
                "show": True,
                "formatter": lambda params: (
                    f"{params.name}\n{params.data.risk_score:.1f}"
                ),
                "fontSize": 12,
                "fontWeight": "bold",
            },
            "upperLabel": {
                "show": False,
            },
            "itemStyle": {
                "borderWidth": 2,
                "borderColor": "#fff",
                "gapWidth": 2,
            },
            "emphasis": {
                "itemStyle": {
                    "shadowBlur": 20,
                    "shadowColor": "rgba(0,0,0,0.5)",
                },
            },
            "levels": [
                {
                    "itemStyle": {
                        "borderColor": "#fff",
                        "borderWidth": 5,
                        "gapWidth": 5,
                    },
                },
            ],
            "data": tree_data,
        }],
        "visualMap": {
            "show": True,
            "min": 0,
            "max": 5,
            "calculable": True,
            "orient": "horizontal",
            "left": "center",
            "top": 10,
            "inRange": {
                "color": ["#388e3c", "#fbc02d", "#f57c00", "#d32f2f"],
            },
            "textStyle": {"fontSize": 10},
            "formatter": lambda value: (
                f"风险 {value:.1f}"
            ),
        },
    }

    return chart_config


def make_department_trend_chart(department_timeseries: Dict[str, pd.Series]) -> Dict[str, Any]:
    """
    生成ECharts多线图配置：各科室风险时序对比图。

    Args:
        department_timeseries: 科室风险时序字典，key 为科室名，value 为风险评分 Series

    Returns:
        ECharts多线图配置字典
    """
    if not department_timeseries:
        return {"error": "数据为空，无法生成图表"}

    # 收集所有日期
    all_dates: Set[str] = set()
    for series in department_timeseries.values():
        all_dates.update(pd.Timestamp(d).strftime("%Y-%m-%d") for d in series.index)
    sorted_dates = sorted(all_dates)

    # 为每个科室生成数据
    series_data = []
    for dept, series in department_timeseries.items():
        dept_dates = {pd.Timestamp(d).strftime("%Y-%m-%d"): v for d, v in series.items()}
        values = [dept_dates.get(d, None) for d in sorted_dates]
        series_data.append({
            "name": dept,
            "type": "line",
            "data": values,
            "smooth": True,
            "lineStyle": {"width": 2},
            "emphasis": {"lineStyle": {"width": 3}},
            "symbol": "circle",
            "symbolSize": 4,
        })

    # 计算日期标签显示间隔
    date_interval = max(0, len(sorted_dates) // 15 - 1)

    chart_config = {
        "chart_id": "department_trend",
        "title": {
            "text": "科室风险时序对比",
            "subtext": "各科室风险评分随时间变化趋势",
            "left": "center",
        },
        "tooltip": {
            "trigger": "axis",
            "formatter": lambda params: (
                f"{params[0]['name']}<br/>" +
                "<br/>".join(
                    f"{p['seriesName']}: <strong>{p.value:.2f}</strong>"
                    for p in params if p.value is not None
                )
            ) if params else "",
        },
        "legend": {
            "data": list(department_timeseries.keys()),
            "top": 30,
            "type": "scroll",
        },
        "grid": {
            "left": "10%",
            "right": "10%",
            "top": 80,
            "bottom": 60,
        },
        "xAxis": {
            "type": "category",
            "data": sorted_dates,
            "boundaryGap": False,
            "axisLabel": {
                "rotate": 45,
                "interval": date_interval,
            },
        },
        "yAxis": {
            "type": "value",
            "name": "风险评分",
            "min": 0,
            "axisLabel": {"formatter": "{value}"},
        },
        "series": series_data,
        "dataZoom": [
            {"type": "inside", "start": 0, "end": 100},
            {"type": "slider", "start": 0, "end": 100, "height": 20, "bottom": 10},
        ],
    }

    return chart_config


def make_alert_timeline(alerts: List[Dict]) -> Dict[str, Any]:
    """
    生成ECharts时间线图配置：预警事件时间线。

    Args:
        alerts: 预警事件列表，每个字典包含 department, risk_level, alert_text, timestamp

    Returns:
        ECharts时间线配置字典
    """
    if not alerts:
        return {"error": "数据为空，无法生成图表"}

    # 按时间排序
    sorted_alerts = sorted(alerts, key=lambda x: str(x.get("timestamp", "")))

    # 构建时间线数据
    timeline_data = []
    for i, alert in enumerate(sorted_alerts):
        risk_level = alert.get("risk_level", "low")
        color = RISK_COLORS.get(risk_level, "#388e3c")
        timestamp = alert.get("timestamp", "")
        if isinstance(timestamp, pd.Timestamp):
            timestamp = timestamp.strftime("%Y-%m-%d")

        timeline_data.append({
            "name": f"{alert.get('department', '未知科室')} - {timestamp}",
            "value": [timestamp, alert.get("department", "未知"), risk_level],
            "alert_text": alert.get("alert_text", ""),
            "risk_level": risk_level,
            "itemStyle": {"color": color},
        })

    chart_config = {
        "chart_id": "alert_timeline",
        "title": {
            "text": "预警事件时间线",
            "subtext": "按时间顺序展示所有预警事件",
            "left": "center",
        },
        "tooltip": {
            "trigger": "item",
            "formatter": lambda params: (
                f"<strong>{params.data.value[1]}</strong> - {params.data.value[0]}<br/>"
                f"风险等级: <span style='color:{params.data.itemStyle.color}'>"
                f"● {params.data.value[2]}</span><br/>"
                f"{params.data.alert_text}"
            ),
        },
        "grid": {
            "left": "15%",
            "right": "10%",
            "top": 70,
            "bottom": 30,
        },
        "xAxis": {
            "type": "category",
            "data": [a["value"][0] for a in timeline_data],
            "axisLabel": {"rotate": 45, "interval": 0},
            "axisLine": {"onZero": False},
        },
        "yAxis": {
            "type": "category",
            "data": [a["value"][1] for a in timeline_data],
            "splitLine": {"show": False},
        },
        "series": [{
            "type": "scatter",
            "symbolSize": lambda val: 30 if val[2] in ["high", "critical"] else 20,
            "data": [[a["value"][0], a["value"][1], a["value"][2]] for a in timeline_data],
            "itemStyle": {
                "color": lambda params: RISK_COLORS.get(
                    params.value[2] if len(params.value) > 2 else "low",
                    "#388e3c"
                ),
            },
            "label": {
                "show": True,
                "position": "right",
                "formatter": lambda params: params.value[2] if len(params.value) > 2 else "",
                "fontSize": 10,
            },
        }],
        "graphic": [
            {
                "type": "line",
                "shape": {"x1": 0, "y1": 0, "x2": 1, "y2": 0},
                "style": {
                    "stroke": "#999",
                    "lineWidth": 1,
                    "lineDash": [4, 4],
                },
            },
        ],
    }

    return chart_config


def inject_charts_into_template(
    template: str,
    charts: List[Dict[str, Any]],
) -> str:
    """
    将ECharts图表配置注入到HTML模板中。

    Args:
        template: HTML模板字符串
        charts: 图表配置字典列表

    Returns:
        包含图表的完整HTML字符串
    """
    chart_html_snippets = []

    for i, chart in enumerate(charts):
        if "error" in chart:
            continue

        chart_id = chart.get("chart_id", f"chart_{i}")
        title_text = chart.get("title", {}).get("text", f"图表 {i+1}")

        # 提取配置（去掉 chart_id）
        config = {k: v for k, v in chart.items() if k != "chart_id"}

        snippet = f"""
        <div class="chart-section">
            <div class="chart-title">{title_text}</div>
            <div id="{chart_id}" class="chart-container"></div>
            <script>
                (function() {{
                    var chart_{i} = echarts.init(document.getElementById('{chart_id}'));
                    var option_{i} = {config};
                    chart_{i}.setOption(option_{i});
                    window.addEventListener('resize', function() {{
                        chart_{i}.resize();
                    }});
                }})();
            </script>
        </div>
        """
        chart_html_snippets.append(snippet)

    if not chart_html_snippets:
        return template

    charts_html = "\n".join(chart_html_snippets)

    # 在报告尾部之前插入图表
    if "{charts}" in template:
        return template.replace("{charts}", charts_html)
    else:
        # 默认追加到内容区
        return template.replace("</body>", f"{charts_html}\n</body>")

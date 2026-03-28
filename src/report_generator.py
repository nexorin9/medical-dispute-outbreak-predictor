"""
可视化报告生成器模块

生成包含ECharts可视化的HTML报告页面。
"""

from datetime import datetime
from typing import Dict, List

__all__ = [
    "HTML_REPORT_TEMPLATE",
    "generate_report_header",
    "generate_report_footer",
    "render_alert_summary",
    "render_disclaimer",
]

# HTML报告模板
HTML_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://cdn.jsdelivr.net/npm/echarts@5.4.3/dist/echarts.min.js"></script>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background-color: #f5f7fa;
            color: #333;
            line-height: 1.6;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }}
        .header {{
            background: linear-gradient(135deg, #1a73e8 0%, #0d47a1 100%);
            color: white;
            padding: 30px;
            border-radius: 12px;
            margin-bottom: 24px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        }}
        .header h1 {{
            font-size: 28px;
            margin-bottom: 8px;
        }}
        .header .subtitle {{
            font-size: 14px;
            opacity: 0.9;
        }}
        .summary-cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .card {{
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        .card.critical {{ border-left: 4px solid #d32f2f; }}
        .card.high {{ border-left: 4px solid #f57c00; }}
        .card.medium {{ border-left: 4px solid #fbc02d; }}
        .card.low {{ border-left: 4px solid #388e3c; }}
        .card-title {{
            font-size: 12px;
            color: #666;
            text-transform: uppercase;
            margin-bottom: 8px;
        }}
        .card-value {{
            font-size: 32px;
            font-weight: bold;
        }}
        .card-label {{
            font-size: 14px;
            color: #666;
            margin-top: 4px;
        }}
        .chart-section {{
            background: white;
            border-radius: 10px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        .chart-title {{
            font-size: 18px;
            font-weight: 600;
            margin-bottom: 16px;
            color: #1a73e8;
        }}
        .chart-container {{
            width: 100%;
            height: 400px;
        }}
        .alert-section {{
            background: white;
            border-radius: 10px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }}
        .alert-item {{
            padding: 16px;
            border-radius: 8px;
            margin-bottom: 12px;
            border-left: 4px solid;
        }}
        .alert-item.critical {{ background: #ffebee; border-color: #d32f2f; }}
        .alert-item.high {{ background: #fff3e0; border-color: #f57c00; }}
        .alert-item.medium {{ background: #fffde7; border-color: #fbc02d; }}
        .alert-item.low {{ background: #e8f5e9; border-color: #388e3c; }}
        .alert-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }}
        .alert-dept {{
            font-weight: 600;
            font-size: 16px;
        }}
        .alert-level {{
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
        }}
        .alert-level.critical {{ background: #d32f2f; color: white; }}
        .alert-level.high {{ background: #f57c00; color: white; }}
        .alert-level.medium {{ background: #fbc02d; color: #333; }}
        .alert-level.low {{ background: #388e3c; color: white; }}
        .alert-body {{
            font-size: 14px;
            color: #555;
        }}
        .actions-list {{
            margin-top: 8px;
            padding-left: 20px;
        }}
        .actions-list li {{
            margin-bottom: 4px;
            font-size: 13px;
        }}
        .disclaimer {{
            background: #f5f5f5;
            border-radius: 8px;
            padding: 16px;
            margin-top: 24px;
            font-size: 12px;
            color: #666;
        }}
        .disclaimer-title {{
            font-weight: 600;
            margin-bottom: 8px;
        }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #999;
            font-size: 12px;
        }}
        .two-column {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 24px;
        }}
        @media (max-width: 768px) {{
            .two-column {{
                grid-template-columns: 1fr;
            }}
        }}
    </style>
</head>
<body>
    {content}
</body>
</html>
"""

# 风险等级颜色映射
RISK_COLORS = {
    "critical": "#d32f2f",
    "high": "#f57c00",
    "medium": "#fbc02d",
    "low": "#388e3c",
}

# 风险等级中文映射
RISK_LABELS = {
    "critical": "极高风险",
    "high": "高风险",
    "medium": "中风险",
    "low": "低风险",
}


def generate_report_header(title: str) -> str:
    """
    生成报告头部HTML。

    Args:
        title: 报告标题

    Returns:
        报告头部HTML字符串
    """
    return f"""
    <div class="header">
        <h1>{title}</h1>
        <div class="subtitle">医疗纠纷暴发预测系统 | 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
    </div>
    """


def generate_report_footer() -> str:
    """
    生成报告尾部HTML。

    Returns:
        报告尾部HTML字符串
    """
    return f"""
    <div class="footer">
        <p>本报告由医疗纠纷暴发预测系统自动生成</p>
        <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    </div>
    """


def render_alert_summary(alerts: List[Dict]) -> str:
    """
    生成预警摘要HTML片段。

    Args:
        alerts: 预警信息列表，每个字典包含:
            - department: 科室名称
            - risk_level: 风险等级 (critical/high/medium/low)
            - alert_text: 预警文本
            - intensity: 暴发强度
            - recommended_actions: 建议措施列表

    Returns:
        预警摘要HTML字符串
    """
    if not alerts:
        return """
        <div class="alert-section">
            <div class="chart-title">预警信息</div>
            <div class="alert-item low">
                <div class="alert-body">当前未检测到明显的纠纷暴发风险。</div>
            </div>
        </div>
        """

    alerts_html = []
    for alert in alerts:
        dept = alert.get("department", "未知科室")
        risk_level = alert.get("risk_level", "low")
        alert_text = alert.get("alert_text", "")
        intensity = alert.get("intensity", 0)
        actions = alert.get("recommended_actions", [])

        # 获取颜色和标签
        label = RISK_LABELS.get(risk_level, RISK_LABELS["low"])

        # 构建操作建议列表
        actions_html = ""
        if actions:
            actions_html = '<ul class="actions-list">' + "".join(
                f"<li>{action}</li>" for action in actions
            ) + "</ul>"

        alert_html = f"""
        <div class="alert-item {risk_level}">
            <div class="alert-header">
                <span class="alert-dept">{dept}</span>
                <span class="alert-level {risk_level}">{label}</span>
            </div>
            <div class="alert-body">
                {alert_text}
                {f"<br>暴发强度: {intensity:.1f}/10" if intensity else ""}
                {actions_html}
            </div>
        </div>
        """
        alerts_html.append(alert_html)

    return f"""
    <div class="alert-section">
        <div class="chart-title">预警信息</div>
        {''.join(alerts_html)}
    </div>
    """


def render_disclaimer() -> str:
    """
    生成数据说明和免责声明。

    Returns:
        免责声明HTML字符串
    """
    return """
    <div class="disclaimer">
        <div class="disclaimer-title">数据说明与免责声明</div>
        <ul>
            <li>本报告基于患者投诉、舆情数据、质控指标和满意度调查等多源数据进行分析。</li>
            <li>预警结果仅供参考，不能替代人工判断和实际调查。</li>
            <li>纠纷风险受多种复杂因素影响，本系统无法覆盖所有潜在风险因素。</li>
            <li>建议结合实际情况，由专业人员进行综合分析和决策。</li>
            <li>本系统不提供任何医疗、法律或专业咨询服务。</li>
        </ul>
    </div>
    """


def build_report_html(
    title: str,
    content: str,
) -> str:
    """
    构建完整的HTML报告。

    Args:
        title: 报告标题
        content: 报告内容HTML

    Returns:
        完整的HTML报告字符串
    """
    return HTML_REPORT_TEMPLATE.format(
        title=title,
        content=content,
    )
"""
医疗纠纷暴发预测系统 - CLI主入口

使用方法:
    python src/main.py --data-dir data --output output/report.html
    python src/main.py --data-dir data --output output/report.html --use-llm --api-key YOUR_KEY
    python src/main.py --data-dir data --output output/report.html --window-size 7
"""

import argparse
import os
import sys
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd

# 添加 src 目录到路径
src_dir = os.path.dirname(__file__)
project_root = os.path.dirname(src_dir)
sys.path.insert(0, project_root)

from src.data_loader import load_all_data  # noqa: E402
from src.preprocessor import create_time_series_matrix, normalize_signals  # noqa: E402
from src.changepoint_detector import detect_all_signals_changepoints  # noqa: E402
from src.signal_fusion import (  # noqa: E402
    compute_anomaly_score_per_signal,
    compute_department_risk,
    compute_time_window_risk,
)
from src.outbreak_predictor import (  # noqa: E402
    OutbreakWindow,
    find_outbreak_windows,
    identify_risk_departments,
    generate_alert_text,
)
from src.visualizations import (  # noqa: E402
    make_risk_timeline_chart,
    make_signal_heatmap,
    make_department_risk_bar,
    inject_charts_into_template,
    make_department_heatmap,
    make_department_trend_chart,
    make_alert_timeline,
)
from src.report_generator import (  # noqa: E402
    generate_report_header,
    generate_report_footer,
    render_alert_summary,
    render_disclaimer,
    build_report_html,
)
from src.llm_interpreter import (  # noqa: E402
    load_api_key,
    batch_interpret_departments,
)

# 暴发预警阈值配置（与 outbreak_predictor 保持一致）
OUTBREAK_THRESHOLDS = {
    "low": 0.5,
    "medium": 1.0,
    "high": 2.0,
    "critical": 3.5,
}


def load_arguments() -> argparse.Namespace:
    """
    解析命令行参数。

    Returns:
        解析后的参数对象
    """
    parser = argparse.ArgumentParser(
        prog="medical-dispute-outbreak-predictor",
        description="医疗纠纷暴发预测系统 - 将流行病学暴发预警方法引入医疗纠纷预测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python src/main.py --data-dir data --output output/report.html
  python src/main.py --data-dir data --output report.html --use-llm
  python src/main.py --data-dir data --output report.html --window-size 14

关于 LLM 解读功能:
  使用 --use-llm 启用 LLM 驱动的异常解读（需要 OPENAI_API_KEY）
  也可通过环境变量 OPENAI_API_KEY 或 .env 文件配置 API key
        """,
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="数据目录路径，包含 complaints.csv, sentiment.csv, qc_indicators.csv, satisfaction.csv（默认: data）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/report.html",
        help="输出 HTML 报告路径（默认: output/report.html）",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="启用 LLM 驱动的异常解读功能（需要 API key）",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenAI API key（可选，优先使用环境变量或 .env 文件）",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=7,
        help="滑动时间窗口大小（天数，默认: 7）",
    )
    parser.add_argument(
        "--changepoint-penalty",
        type=float,
        default=10.0,
        help="PELT 变点检测惩罚参数（值越大检测到的变点越少，默认: 10.0）",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="显示的高风险科室数量（默认: 5）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="显示详细处理信息",
    )

    return parser.parse_args()


def print_section(title: str, verbose: bool = False) -> None:
    """打印处理阶段标题"""
    if verbose:
        print(f"\n{'='*60}")
        print(f"  {title}")
        print(f"{'='*60}")


def print_status(msg: str, verbose: bool = False) -> None:
    """打印状态信息"""
    if verbose:
        print(f"  {msg}")


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    """
    执行完整处理流程：加载数据→预处理→变点检测→信号融合→预警→可视化。

    Args:
        args: 命令行参数对象

    Returns:
        包含所有处理结果的字典
    """
    verbose = getattr(args, "verbose", False)
    window_size = getattr(args, "window_size", 7)
    changepoint_penalty = getattr(args, "changepoint_penalty", 10.0)
    top_n = getattr(args, "top_n", 5)
    data_dir = args.data_dir

    results: Dict[str, Any] = {
        "start_time": datetime.now(),
        "args": vars(args),
    }

    # ========== 1. 加载数据 ==========
    print_section("Step 1: 加载数据", verbose)
    print_status(f"数据目录: {data_dir}", verbose)

    try:
        all_data = load_all_data(data_dir)
    except FileNotFoundError as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)

    results["data"] = all_data
    results["metadata"] = all_data.get("metadata", {})
    print_status(
        f"加载完成: 投诉 {len(all_data['complaints'])} 条, "
        f"舆情 {len(all_data['sentiment'])} 条, "
        f"质控 {len(all_data['qc_indicators'])} 条, "
        f"满意度 {len(all_data['satisfaction'])} 条",
        verbose,
    )

    # ========== 2. 预处理：创建时序矩阵 ==========
    print_section("Step 2: 时序数据预处理", verbose)

    time_series_matrix = create_time_series_matrix(
        complaints=all_data["complaints"],
        sentiment=all_data["sentiment"],
        qc=all_data["qc_indicators"],
        satisfaction=all_data["satisfaction"],
        freq="D",
    )
    print_status(f"时序矩阵形状: {time_series_matrix.shape}（天数 x 指标数）", verbose)

    # Z-score 标准化
    normalized_matrix = normalize_signals(time_series_matrix)
    results["time_series_matrix"] = time_series_matrix
    results["normalized_matrix"] = normalized_matrix

    # ========== 3. 变点检测 ==========
    print_section("Step 3: 多指标变点检测", verbose)

    changepoint_results = detect_all_signals_changepoints(
        normalized_matrix,
        method="pelt",
        penalty=changepoint_penalty,
    )
    changepoint_count = sum(
        cp_info.get("n_changepoints", 0) for cp_info in changepoint_results.values()
    )
    print_status(f"检测到 {changepoint_count} 个变点，覆盖 {len(changepoint_results)} 个指标", verbose)
    results["changepoint_results"] = changepoint_results

    # ========== 4. 计算滑动窗口风险 ==========
    print_section("Step 4: 滑动窗口风险评分", verbose)

    window_risk = compute_time_window_risk(normalized_matrix, window_size=window_size)
    print_status(f"窗口风险时间序列形状: {window_risk.shape}", verbose)
    results["window_risk"] = window_risk

    # ========== 5. 识别暴发窗口 ==========
    print_section("Step 5: 纠纷暴发窗口识别", verbose)

    if "overall_risk" in window_risk.columns:
        overall_risk_series = window_risk["overall_risk"]
    else:
        # 如果没有 overall_risk 列，取所有列的均值
        overall_risk_series = window_risk.mean(axis=1)

    # 转换为 Series（如果需要）
    if hasattr(overall_risk_series, "to_frame"):
        overall_risk_series = overall_risk_series.squeeze()

    outbreak_windows: List[OutbreakWindow] = find_outbreak_windows(
        overall_risk_series,
        threshold=OUTBREAK_THRESHOLDS["medium"],
    )
    print_status(f"识别到 {len(outbreak_windows)} 个暴发时间窗口", verbose)
    results["outbreak_windows"] = outbreak_windows
    results["overall_risk_series"] = overall_risk_series

    # ========== 6. 计算各科室风险 ==========
    print_section("Step 6: 科室风险评估", verbose)

    # 为每个科室计算异常评分
    complaint_scores: Dict[str, float] = {}
    sentiment_scores: Dict[str, float] = {}
    qc_scores: Dict[str, float] = {}
    satisfaction_scores: Dict[str, float] = {}

    # 从投诉数据计算科室评分
    for col in normalized_matrix.columns:
        if "complaint_" in col:
            dept = col.replace("complaint_", "")
            series = normalized_matrix[col]
            cps = changepoint_results.get(col, {}).get("changepoints", [])
            score = compute_anomaly_score_per_signal(series, cps)
            complaint_scores[dept] = score

    # 从舆情数据计算科室评分
    for col in normalized_matrix.columns:
        if "sentiment_" in col:
            dept = col.replace("sentiment_", "")
            series = normalized_matrix[col]
            cps = changepoint_results.get(col, {}).get("changepoints", [])
            score = compute_anomaly_score_per_signal(series, cps)
            sentiment_scores[dept] = score

    # 从质控数据计算科室评分
    for col in normalized_matrix.columns:
        if "qc_exceed_" in col:
            dept = col.replace("qc_exceed_", "")
            series = normalized_matrix[col]
            cps = changepoint_results.get(col, {}).get("changepoints", [])
            score = compute_anomaly_score_per_signal(series, cps)
            qc_scores[dept] = score

    # 从满意度数据计算科室评分
    for col in normalized_matrix.columns:
        if "satisfaction_" in col:
            dept = col.replace("satisfaction_", "")
            series = normalized_matrix[col]
            cps = changepoint_results.get(col, {}).get("changepoints", [])
            score = compute_anomaly_score_per_signal(series, cps)
            satisfaction_scores[dept] = score

    # 构建科室信号字典
    all_depts = set(complaint_scores.keys()) | set(sentiment_scores.keys()) | \
                set(qc_scores.keys()) | set(satisfaction_scores.keys())

    department_signals: Dict[str, Dict[str, float]] = {}
    for dept in all_depts:
        department_signals[dept] = {
            "complaint": complaint_scores.get(dept, 0.0),
            "sentiment": sentiment_scores.get(dept, 0.0),
            "qc": qc_scores.get(dept, 0.0),
            "satisfaction": satisfaction_scores.get(dept, 0.0),
        }

    # 计算综合风险
    department_risk_details = compute_department_risk(department_signals)
    print_status(f"评估了 {len(department_risk_details)} 个科室的风险", verbose)
    results["department_risk_details"] = department_risk_details

    # ========== 7. 识别高风险科室 ==========
    print_section("Step 7: 高风险科室排名", verbose)

    risk_departments = identify_risk_departments(department_risk_details, top_n=top_n)
    print_status(f"前 {len(risk_departments)} 高风险科室:", verbose)
    for rd in risk_departments:
        print_status(
            f"  - {rd.department}: {rd.risk_score:.2f} ({rd.risk_level}) - {rd.main_driver}",
            verbose,
        )
    results["risk_departments"] = risk_departments

    # ========== 8. 生成预警信息 ==========
    print_section("Step 8: 生成预警报告", verbose)

    alerts = []
    for rd in risk_departments:
        dept_windows = [ow for ow in outbreak_windows]
        alert_info = generate_alert_text(rd.department, dept_windows, rd.risk_score)
        alert_dict = {
            "department": alert_info.department,
            "risk_level": alert_info.risk_level,
            "alert_text": alert_info.alert_text,
            "intensity": alert_info.intensity,
            "recommended_actions": alert_info.recommended_actions,
        }
        alerts.append(alert_dict)

    print_status(f"生成 {len(alerts)} 条预警信息", verbose)
    results["alerts"] = alerts

    # ========== 9. LLM 解读（可选） ==========
    use_llm = getattr(args, "use_llm", False)
    api_key = getattr(args, "api_key", None)

    if use_llm or api_key:
        print_section("Step 9: LLM 异常解读（可选）", verbose)
        if api_key is None:
            api_key = load_api_key()

        # 构建科室数据列表
        dept_data_list = [
            {
                "department": rd.department,
                "risk_score": rd.risk_score,
                "risk_level": rd.risk_level,
                "main_driver": rd.main_driver,
                "trend": rd.trend,
            }
            for rd in risk_departments
        ]

        if api_key:
            print_status("使用 LLM 生成风险解读...", verbose)
        else:
            print_status("未提供有效 API key，使用默认解读", verbose)

        # 调用批量解读（内部处理 fallback）
        llm_interpretations = batch_interpret_departments(dept_data_list, api_key)
        results["llm_interpretations"] = llm_interpretations
        print_status(f"LLM 解读完成（{'真实API' if api_key else '默认解读'}）", verbose)
    else:
        results["llm_interpretations"] = {}

    # ========== 10. 生成可视化 ==========
    print_section("Step 10: 生成可视化报告", verbose)

    charts = []

    # 风险时间线图
    risk_timeline_chart = make_risk_timeline_chart(
        overall_risk_series,
        outbreak_windows,
    )
    if "error" not in risk_timeline_chart:
        charts.append(risk_timeline_chart)
        print_status("生成风险时间线图", verbose)

    # 信号热力图
    signal_heatmap_chart = make_signal_heatmap(normalized_matrix)
    if "error" not in signal_heatmap_chart:
        charts.append(signal_heatmap_chart)
        print_status("生成信号热力图", verbose)

    # 科室风险柱状图
    dept_risk_list = [
        {
            "department": rd.department,
            "risk_score": rd.risk_score,
            "risk_level": rd.risk_level,
        }
        for rd in risk_departments
    ]
    if dept_risk_list:
        dept_risk_bar = make_department_risk_bar(dept_risk_list)
        if "error" not in dept_risk_bar:
            charts.append(dept_risk_bar)
            print_status("生成科室风险柱状图", verbose)

    # 科室风险热力图
    dept_heatmap = make_department_heatmap(dept_risk_list)
    if "error" not in dept_heatmap:
        charts.append(dept_heatmap)
        print_status("生成科室风险热力图", verbose)

    # 科室趋势对比图
    dept_trend_data: Dict[str, Any] = {}
    for dept in department_risk_details.keys():
        # 提取该科室的时间序列
        dept_series_list = []
        for col in normalized_matrix.columns:
            if f"_{dept}" in col or col.endswith(f"_{dept}"):
                dept_series_list.append(normalized_matrix[col])
        if dept_series_list:
            dept_trend_data[dept] = pd.concat(dept_series_list, axis=1).mean(axis=1)

    if len(dept_trend_data) > 1:
        dept_trend_chart = make_department_trend_chart(dept_trend_data)
        if "error" not in dept_trend_chart:
            charts.append(dept_trend_chart)
            print_status("生成科室趋势对比图", verbose)

    # 预警时间线
    alert_timeline_data = [
        {
            "department": a["department"],
            "risk_level": a["risk_level"],
            "alert_text": a["alert_text"],
            "timestamp": ow.start_date if outbreak_windows else datetime.now(),
        }
        for a, ow in zip(alerts, outbreak_windows) if outbreak_windows
    ]
    if alert_timeline_data:
        alert_timeline_chart = make_alert_timeline(alert_timeline_data)
        if "error" not in alert_timeline_chart:
            charts.append(alert_timeline_chart)
            print_status("生成预警时间线图", verbose)

    results["charts"] = charts

    # ========== 11. 构建 HTML 报告 ==========
    print_section("Step 11: 生成 HTML 报告", verbose)

    # 构建预警摘要
    alert_summary_html = render_alert_summary(alerts)

    # 如果有 LLM 解读，追加到预警摘要中
    llm_interpretations = results.get("llm_interpretations", {})
    if llm_interpretations:
        llm_html = '<div class="alert-section"><div class="chart-title">LLM 智能解读</div>'
        for dept, interpretation in llm_interpretations.items():
            llm_html += f"""
            <div class="alert-item medium">
                <div class="alert-header">
                    <span class="alert-dept">{dept}</span>
                </div>
                <div class="alert-body">{interpretation}</div>
            </div>
            """
        llm_html += "</div>"
        alert_summary_html = llm_html + alert_summary_html

    # 构建报告内容
    report_content = generate_report_header("医疗纠纷暴发预测报告") + \
                    alert_summary_html + \
                    render_disclaimer() + \
                    generate_report_footer()

    # 注入图表
    report_html = build_report_html("医疗纠纷暴发预测报告", report_content)
    report_html = inject_charts_into_template(report_html, charts)

    results["report_html"] = report_html
    print_status(f"报告包含 {len(charts)} 个图表", verbose)

    # ========== 12. 保存报告 ==========
    print_section("Step 12: 保存报告", verbose)

    output_path = args.output
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print_status(f"创建输出目录: {output_dir}", verbose)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_html)

    results["output_path"] = os.path.abspath(output_path)
    results["end_time"] = datetime.now()
    results["duration"] = (results["end_time"] - results["start_time"]).total_seconds()

    print_status(f"报告已保存至: {results['output_path']}", verbose)
    print_status(f"处理耗时: {results['duration']:.2f} 秒", verbose)

    return results


def main() -> None:
    """CLI 主入口函数"""
    args = load_arguments()

    try:
        results = run_pipeline(args)

        # 打印摘要信息
        print("\n" + "=" * 60)
        print("  处理完成！")
        print("=" * 60)
        print(f"  报告路径: {results['output_path']}")
        print(f"  处理耗时: {results['duration']:.2f} 秒")
        print(f"  暴发窗口: {len(results['outbreak_windows'])} 个")
        print(f"  高风险科室: {len(results['risk_departments'])} 个")
        print(f"  生成图表: {len(results['charts'])} 个")
        print("=" * 60)

        if results.get("llm_interpretations"):
            print("  LLM 解读: 已启用")
        else:
            print("  LLM 解读: 未启用（使用 --use-llm 启用）")

    except FileNotFoundError as e:
        print(f"\n错误: {e}", file=sys.stderr)
        print("请检查数据目录路径是否正确。", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"\n错误: 数据格式错误 - {e}", file=sys.stderr)
        sys.exit(1)
    except ImportError as e:
        print(f"\n错误: 缺少必要的库 - {e}", file=sys.stderr)
        print("请运行: pip install -r requirements.txt", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n处理已取消。", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"\n错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
LLM异常解读模块

使用LLM将检测到的异常信号解释为自然语言报告。
这是一个可选功能，需要有效的API key。
"""

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

__all__ = [
    "load_api_key",
    "build_interpretation_prompt",
    "call_llm_api",
    "interpret_outbreak",
    "interpret_department_risk",
    "format_interpretation",
    "batch_interpret_departments",
    "DEFAULT_INTERPRETATIONS",
]


# 默认解读（当API key不可用时使用）
DEFAULT_INTERPRETATIONS = {
    "critical": "【高风险预警】当前检测到多源信号异常叠加，建议立即关注。建议措施：开展纠纷隐患排查，召开风险分析会，24小时内向医务处报告。",
    "high": "【中高风险预警】检测到明显的风险信号聚集，建议加强巡查和沟通，梳理近期投诉案例，分析主要纠纷类型，3天内向医务处提交风险评估报告。",
    "medium": "【中等风险提示】存在一定的风险信号，建议关注投诉处理情况，核对近期质控指标异常项，一周内完成自查并上报。",
    "low": "【低风险】当前风险处于可控范围，建议持续常规监测，保持关注。",
}


@dataclass
class LLMInterpretationResult:
    """LLM解读结果"""
    text: str
    success: bool
    error_message: Optional[str] = None
    model_used: Optional[str] = None
    tokens_used: Optional[int] = None


def load_api_key() -> Optional[str]:
    """
    从 .env 文件或环境变量读取 API key。

    优先顺序：
    1. 环境变量 OPENAI_API_KEY
    2. .env 文件中的 OPENAI_API_KEY

    Returns:
        API key字符串，如果不存在返回None
    """
    # 首先检查环境变量
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        return api_key

    # 尝试从 .env 文件读取
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("OPENAI_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if api_key:
                        return api_key

    return None


def build_interpretation_prompt(
    alert_data: Union[Dict[str, Any], List[Dict[str, Any]]],
    prompt_type: str = "outbreak",
) -> str:
    """
    根据预警数据构建LLM解读prompt。

    Args:
        alert_data: 预警数据，可以是单个预警字典或预警列表
        prompt_type: prompt类型，"outbreak"或"department"

    Returns:
        格式化后的prompt字符串
    """
    if prompt_type == "outbreak":
        return _build_outbreak_prompt(alert_data)
    else:
        return _build_department_prompt(alert_data)


def _build_outbreak_prompt(alert_data: Union[Dict[str, Any], List[Dict[str, Any]]]) -> str:
    """构建暴发预警解读prompt"""
    if isinstance(alert_data, list):
        alerts_summary = "\n".join([
            f"- {a.get('department', '未知科室')}: "
            f"风险等级={a.get('risk_level', 'unknown')}, "
            f"强度={a.get('intensity', 0):.2f}, "
            f"暴发窗口数={len(a.get('outbreak_windows', []))}"
            for a in alert_data
        ])
        context = f"共有 {len(alert_data)} 个科室存在风险预警：\n{alerts_summary}\n\n请对整体态势进行总结解读，并提出针对性的风险管控建议。"
    else:
        dept = alert_data.get("department", "未知科室")
        risk_level = alert_data.get("risk_level", "unknown")
        intensity = alert_data.get("intensity", 0)
        windows = alert_data.get("outbreak_windows", [])

        window_details = ""
        if windows:
            window_details = "暴发时间窗口：\n"
            for w in windows:
                if isinstance(w, dict):
                    window_details += (
                        f"- {w.get('start_date', 'N/A')} 至 {w.get('end_date', 'N/A')}, "
                        f"持续{w.get('duration_days', 0)}天, "
                        f"峰值风险={w.get('peak_risk', 0):.2f}\n"
                    )
                else:
                    window_details += f"- {w}\n"

        context = (
            f"科室：{dept}\n"
            f"风险等级：{risk_level}\n"
            f"暴发强度：{intensity:.2f}\n"
            f"{window_details}\n\n"
            f"请分析该科室的纠纷风险态势，用中性、专业的语言解读预警结果，"
            f"避免有罪推定式的叙事，提供切实可行的改进建议。"
        )

    prompt = f"""你是一位医院纠纷风险管理专家。你的任务是解读医疗纠纷暴发预警数据，用协办式的、客观专业的语言为医院管理者提供决策支持。

【基本原则】
- 使用中性、客观的表述，如"建议关注"、"建议核查"，避免"指控"、"定罪"等强硬措辞
- 聚焦于"如何改进"而非"追究责任"
- 结合中式医院管理实务习惯表达

【预警数据】
{context}

请生成一段简洁、专业的解读文本，帮助管理者理解当前风险状态和推荐的下一步行动。
"""
    return prompt


def _build_department_prompt(dept_data: Dict[str, Any]) -> str:
    """构建科室风险解读prompt"""
    dept = dept_data.get("department", "未知科室")
    risk_score = dept_data.get("risk_score", 0)
    risk_level = dept_data.get("risk_level", "unknown")
    main_driver = dept_data.get("main_driver", "未知")
    trend = dept_data.get("trend", "未知")

    # 获取各维度评分
    scores_detail = ""
    for key, value in dept_data.items():
        if key in ("overall", "complaint", "sentiment", "qc", "satisfaction", "risk_level"):
            scores_detail += f"- {key}: {value}\n"

    prompt = f"""你是一位医院纠纷风险管理专家。你的任务是对特定科室的风险状况进行专业解读。

【科室信息】
- 科室名称：{dept}
- 综合风险评分：{risk_score:.2f}
- 风险等级：{risk_level}
- 主要风险驱动因素：{main_driver}
- 风险趋势：{trend}

【各维度评分详情】
{scores_detail}

请用协办式的、客观专业的语言解读该科室的风险状态：
1. 分析当前风险的主要特征
2. 指出需要重点关注的方面
3. 提出切实可行的改进建议

请保持表述客观中性，聚焦于问题发现和解决方案，避免过度渲染负面情绪。
"""
    return prompt


def call_llm_api(
    prompt: str,
    api_key: Optional[str] = None,
    model: str = "gpt-3.5-turbo",
    max_tokens: int = 500,
    temperature: float = 0.3,
    timeout: int = 30,
    max_retries: int = 2,
) -> LLMInterpretationResult:
    """
    调用 OpenAI 兼容 API。

    Args:
        prompt: 输入prompt
        api_key: API key，如果为None则尝试自动加载
        model: 模型名称
        max_tokens: 最大token数
        temperature: 温度参数（创造性）
        timeout: 超时时间（秒）
        max_retries: 最大重试次数

    Returns:
        LLM解读结果
    """
    if api_key is None:
        api_key = load_api_key()

    if not api_key:
        return LLMInterpretationResult(
            text="",
            success=False,
            error_message="未找到有效的API key，请设置 OPENAI_API_KEY 环境变量或创建 .env 文件。",
        )

    # 尝试导入 openai
    try:
        from openai import OpenAI
    except ImportError:
        return LLMInterpretationResult(
            text="",
            success=False,
            error_message="未安装 openai 库，请运行: pip install openai",
        )

    client = OpenAI(api_key=api_key, timeout=timeout)

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "你是一位专业的医院纠纷风险管理顾问。"},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )

            return LLMInterpretationResult(
                text=response.choices[0].message.content,
                success=True,
                model_used=model,
                tokens_used=response.usage.total_tokens if hasattr(response, "usage") else None,
            )

        except Exception as e:
            error_msg = str(e)
            if attempt < max_retries:
                # 重试前等待一下
                time.sleep(1 * (attempt + 1))
                continue
            else:
                return LLMInterpretationResult(
                    text="",
                    success=False,
                    error_message=f"API调用失败: {error_msg}",
                )

    return LLMInterpretationResult(
        text="",
        success=False,
        error_message="API调用失败：达到最大重试次数",
    )


def interpret_outbreak(
    outbreak_data: Union[Dict[str, Any], List[Dict[str, Any]]],
    api_key: Optional[str] = None,
    use_fallback: bool = True,
) -> str:
    """
    生成暴发异常的自然语言解读。

    Args:
        outbreak_data: 暴发预警数据
        api_key: 可选的API key
        use_fallback: 当API调用失败时是否使用默认解读

    Returns:
        解读文本字符串
    """
    # 如果没有API key且允许使用默认解读，直接返回
    if api_key is None:
        api_key = load_api_key()

    if not api_key:
        if use_fallback:
            return _get_default_outbreak_interpretation(outbreak_data)
        else:
            return "无法生成解读：未提供有效的API key。"

    # 构建prompt
    prompt = build_interpretation_prompt(outbreak_data, prompt_type="outbreak")

    # 调用LLM
    result = call_llm_api(prompt, api_key)

    if result.success:
        return result.text
    elif use_fallback:
        # 降级到默认解读
        fallback_text = _get_default_outbreak_interpretation(outbreak_data)
        return f"{fallback_text}\n\n[注：LLM解读服务暂时不可用，当前为系统预设解读]"
    else:
        return f"LLM解读失败: {result.error_message}"


def interpret_department_risk(
    dept_data: Dict[str, Any],
    api_key: Optional[str] = None,
    use_fallback: bool = True,
) -> str:
    """
    生成科室风险的自然语言解读。

    Args:
        dept_data: 科室风险数据
        api_key: 可选的API key
        use_fallback: 当API调用失败时是否使用默认解读

    Returns:
        解读文本字符串
    """
    if api_key is None:
        api_key = load_api_key()

    if not api_key:
        if use_fallback:
            return _get_default_department_interpretation(dept_data)
        else:
            return "无法生成解读：未提供有效的API key。"

    # 构建prompt
    prompt = build_interpretation_prompt(dept_data, prompt_type="department")

    # 调用LLM
    result = call_llm_api(prompt, api_key)

    if result.success:
        return result.text
    elif use_fallback:
        fallback_text = _get_default_department_interpretation(dept_data)
        return f"{fallback_text}\n\n[注：LLM解读服务暂时不可用，当前为系统预设解读]"
    else:
        return f"LLM解读失败: {result.error_message}"


def format_interpretation(
    interpretation: str,
    max_length: Optional[int] = None,
) -> str:
    """
    将LLM响应格式化为结构化文本。

    Args:
        interpretation: LLM原始响应
        max_length: 最大字符数，超过则截断

    Returns:
        格式化后的文本
    """
    if not interpretation:
        return ""

    # 清理空白字符
    formatted = interpretation.strip()

    # 如果超过最大长度，截断并添加省略号
    if max_length and len(formatted) > max_length:
        formatted = formatted[:max_length].rstrip("。！？.!?,，,") + "..."

    return formatted


def _get_default_outbreak_interpretation(
    outbreak_data: Union[Dict[str, Any], List[Dict[str, Any]]],
) -> str:
    """获取默认的暴发解读"""
    if isinstance(outbreak_data, list):
        # 多科室预警
        critical_count = sum(
            1 for a in outbreak_data
            if a.get("risk_level") == "critical"
        )
        high_count = sum(
            1 for a in outbreak_data
            if a.get("risk_level") == "high"
        )

        if critical_count > 0:
            return DEFAULT_INTERPRETATIONS["critical"]
        elif high_count > 0:
            return DEFAULT_INTERPRETATIONS["high"]
        elif outbreak_data:
            return DEFAULT_INTERPRETATIONS["medium"]
        else:
            return DEFAULT_INTERPRETATIONS["low"]
    else:
        # 单科室预警
        risk_level = outbreak_data.get("risk_level", "low")
        return DEFAULT_INTERPRETATIONS.get(risk_level, DEFAULT_INTERPRETATIONS["low"])


def _get_default_department_interpretation(dept_data: Dict[str, Any]) -> str:
    """获取默认的科室风险解读"""
    risk_level = dept_data.get("risk_level", "low")
    dept = dept_data.get("department", "该科室")
    main_driver = dept_data.get("main_driver", "多因素")

    base_interpretation = DEFAULT_INTERPRETATIONS.get(risk_level, DEFAULT_INTERPRETATIONS["low"])

    # 在基础解读上添加科室特定信息
    return f"【{dept}】{base_interpretation}\n\n主要风险驱动因素：{main_driver}。"


def batch_interpret_departments(
    department_data_list: List[Dict[str, Any]],
    api_key: Optional[str] = None,
) -> Dict[str, str]:
    """
    批量生成多科室风险解读。

    Args:
        department_data_list: 科室风险数据列表
        api_key: 可选的API key

    Returns:
        科室名称到解读文本的字典
    """
    results = {}

    for dept_data in department_data_list:
        dept_name = dept_data.get("department", "未知科室")
        interpretation = interpret_department_risk(dept_data, api_key)
        results[dept_name] = interpretation

    return results

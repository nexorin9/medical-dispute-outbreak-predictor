# 医疗纠纷暴发预测系统

将流行病学暴发预警方法引入医疗纠纷预测领域，通过时序变点检测和多源信号融合，预测纠纷暴发风险窗口和重点科室，输出直观的"纠纷天气预报"HTML可视化报告。

## 快速开始

```bash
# 1. 克隆项目
git clone <repository-url>
cd medical-dispute-outbreak-predictor

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行预测（使用示例数据）
python src/main.py --data-dir data --output output/report.html

# 4. 查看报告
open output/report.html
```

## 功能特性

- **多源数据融合**：整合患者投诉、舆情监控、质控指标、满意度调查等数据
- **时序变点检测**：采用 PELT/BinSeg 算法识别数据结构性断点
- **风险量化评估**：基于加权融合算法计算综合风险评分
- **暴发预警**：识别高风险时间窗口和重点科室
- **可视化报告**：生成 ECharts "纠纷天气预报" HTML 报告

## 输入数据格式

系统支持 4 类 CSV 数据：

### 投诉数据 (complaints.csv)
| 字段 | 类型 | 说明 |
|------|------|------|
| patient_id | string | 患者ID |
| department | string | 科室名称 |
| complaint_text | string | 投诉文本 |
| timestamp | datetime | 投诉时间 |
| severity_score | int | 严重程度评分 (1-5) |

### 舆情数据 (sentiment.csv)
| 字段 | 类型 | 说明 |
|------|------|------|
| source | string | 数据来源（社交媒体、论坛等） |
| department | string | 科室名称 |
| sentiment_score | float | 情感评分 (-1~1) |
| topic | string | 话题分类 |
| timestamp | datetime | 发布时间 |

### 质控指标 (qc_indicators.csv)
| 字段 | 类型 | 说明 |
|------|------|------|
| department | string | 科室名称 |
| indicator_name | string | 指标名称 |
| value | float | 指标值 |
| timestamp | datetime | 统计时间 |
| threshold | float | 阈值 |

### 满意度调查 (satisfaction.csv)
| 字段 | 类型 | 说明 |
|------|------|------|
| department | string | 科室名称 |
| survey_score | float | 满意度评分 (0-100) |
| response_count | int | 样本数量 |
| timestamp | datetime | 调查时间 |

## 使用方法

### 安装依赖

```bash
pip install -r requirements.txt
```

### 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data-dir` | CSV数据文件所在目录 | `data/` |
| `--output` | 输出HTML报告路径 | `output/report.html` |
| `--window-size` | 滑动窗口大小(天) | `7` |
| `--use-llm` | 启用LLM异常解读 | `False` |
| `--api-key` | OpenAI API密钥 | 从.env读取 |

### 运行预测

```bash
# 基本用法
python src/main.py --data-dir data --output output/report.html

# 带 LLM 解读功能（如已配置 API key）
python src/main.py --data-dir data --output output/report.html --use-llm --api-key YOUR_KEY

# 自定义窗口大小
python src/main.py --data-dir data --output output/report.html --window-size 14
```

### 配置说明

如需使用 LLM 解读功能，请创建 `.env` 文件：

```
OPENAI_API_KEY=your_api_key_here
```

## 算法说明

本系统采用以下核心算法：

1. **变点检测 (Change Point Detection)**：使用 ruptures 库的 PELT 和 BinSeg 算法检测时序数据中的结构性断点，识别投诉量、舆情情绪等指标的异常突变点。

2. **多源信号融合 (Multi-signal Fusion)**：对投诉、舆情、质控指标、满意度四类信号进行 Z-score 标准化后加权融合，权重可配置。

3. **风险评分计算**：基于变点区间内的异常强度和持续时间计算综合风险评分，识别暴发时间窗口。

4. **科室风险排名**：按科室聚合各类信号异常，输出科室风险排行榜。

## 输出报告解读

生成的 HTML 报告包含以下模块：

### 1. 纠纷天气预报时间线
展示综合风险评分随时间变化的折线图，高亮标注暴发区间。风险等级：
- **绿色区间**：低风险（评分 < 0.3）
- **黄色区间**：中风险（评分 0.3-0.6）
- **橙色区间**：高风险（评分 0.6-0.8）
- **红色区间**：极高风险（评分 > 0.8）

### 2. 科室风险排行榜
以柱状图/热力图形式展示各科室风险评分对比，帮助识别重点防控科室。

### 3. 多指标热力图
以热力图形式展示投诉、舆情、质控、满意度四类信号的时间分布，颜色越深表示异常程度越高。

### 4. 预警摘要
自动生成的预警信息，包括：
- 重点关注时间窗口
- 风险科室排名
- 主要风险来源分析（如有LLM解读）

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8qaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |

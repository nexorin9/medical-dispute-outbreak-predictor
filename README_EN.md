# Medical Dispute Outbreak Predictor

Applying epidemiological outbreak warning methods to medical dispute prediction, this system forecasts dispute outbreak risk windows and key departments through time-series change point detection and multi-source signal fusion, outputting intuitive "dispute weather forecast" HTML visualization reports.

## Quick Start

```bash
# 1. Clone the project
git clone <repository-url>
cd medical-dispute-outbreak-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run prediction (using sample data)
python src/main.py --data-dir data --output output/report.html

# 4. View report
open output/report.html
```

## Features

- **Multi-source Data Fusion**: Integrates patient complaints, public opinion monitoring, quality control indicators, and satisfaction surveys
- **Time-series Change Point Detection**: Uses PELT/BinSeg algorithms to identify structural breakpoints in data
- **Risk Quantification**: Calculates comprehensive risk scores based on weighted fusion algorithms
- **Outbreak Warning**: Identifies high-risk time windows and key departments
- **Visual Reports**: Generates ECharts "Dispute Weather Forecast" HTML reports

## Input Data Format

The system supports 4 types of CSV data:

### Complaints Data (complaints.csv)
| Field | Type | Description |
|------|------|------|
| patient_id | string | Patient ID |
| department | string | Department name |
| complaint_text | string | Complaint text |
| timestamp | datetime | Complaint time |
| severity_score | int | Severity score (1-5) |

### Sentiment Data (sentiment.csv)
| Field | Type | Description |
|------|------|------|
| source | string | Data source (social media, forums, etc.) |
| department | string | Department name |
| sentiment_score | float | Sentiment score (-1 to 1) |
| topic | string | Topic category |
| timestamp | datetime | Publication time |

### QC Indicators (qc_indicators.csv)
| Field | Type | Description |
|------|------|------|
| department | string | Department name |
| indicator_name | string | Indicator name |
| value | float | Indicator value |
| timestamp | datetime | Statistics time |
| threshold | float | Threshold value |

### Satisfaction Survey (satisfaction.csv)
| Field | Type | Description |
|------|------|------|
| department | string | Department name |
| survey_score | float | Satisfaction score (0-100) |
| response_count | int | Sample count |
| timestamp | datetime | Survey time |

## Usage

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Command Line Arguments

| Argument | Description | Default |
|------|------|--------|
| `--data-dir` | CSV data directory | `data/` |
| `--output` | Output HTML report path | `output/report.html` |
| `--window-size` | Sliding window size (days) | `7` |
| `--use-llm` | Enable LLM anomaly interpretation | `False` |
| `--api-key` | OpenAI API key | Read from .env |

### Running Prediction

```bash
# Basic usage
python src/main.py --data-dir data --output output/report.html

# With LLM interpretation (if API key is configured)
python src/main.py --data-dir data --output output/report.html --use-llm --api-key YOUR_KEY

# Custom window size
python src/main.py --data-dir data --output output/report.html --window-size 14
```

### Configuration

To use LLM interpretation, create a `.env` file:

```
OPENAI_API_KEY=your_api_key_here
```

## Algorithm Description

This system uses the following core algorithms:

1. **Change Point Detection**: Uses PELT and BinSeg algorithms from the ruptures library to detect structural breakpoints in time-series data, identifying anomalous mutation points in complaint volume, public sentiment, and other indicators.

2. **Multi-signal Fusion**: Performs Z-score standardization on four types of signals (complaints, sentiment, quality control indicators, satisfaction) followed by weighted fusion. Weights are configurable.

3. **Risk Score Calculation**: Calculates comprehensive risk scores based on anomaly intensity and duration within change point intervals, identifying outbreak time windows.

4. **Department Risk Ranking**: Aggregates various signal anomalies by department, outputting department risk rankings.

## Output Report Interpretation

The generated HTML report contains the following modules:

### 1. Dispute Weather Forecast Timeline
Displays line charts showing comprehensive risk score changes over time, with highlighted outbreak intervals. Risk levels:
- **Green interval**: Low risk (score < 0.3)
- **Yellow interval**: Medium risk (score 0.3-0.6)
- **Orange interval**: High risk (score 0.6-0.8)
- **Red interval**: Very high risk (score > 0.8)

### 2. Department Risk Ranking
Displays department risk score comparisons in bar chart/heatmap format, helping identify key prevention and control departments.

### 3. Multi-indicator Heatmap
Displays time distribution of four signal types (complaints, sentiment, quality control, satisfaction) in heatmap format. Darker colors indicate higher anomaly levels.

### 4. Warning Summary
Auto-generated warning information including:
- Key time windows to focus on
- Risk department rankings
- Main risk source analysis (with LLM interpretation if available)

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |

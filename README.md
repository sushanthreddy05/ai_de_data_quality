# AI-Powered Data Quality Monitoring Pipeline

This project demonstrates a **Data Engineering pipeline enhanced with AI** to monitor data quality in a dataset.  

---

## **Project Overview**

- **Raw Data**: CSV with missing values and outliers.
- **Data Cleaning (DE part)**: Handled missing values, filtered unrealistic entries using Pandas.
- **AI Anomaly Detection**: Used Hugging Face Transformers (`distilgpt2`) to generate natural-language notes on column anomalies.
- **Visualizations**: Boxplot and histogram for quick insights.

---

## **Pipeline Steps**

1. Load raw data (`employee_data.csv`)
2. Clean data: fill missing values, remove unrealistic ages/salaries
3. Generate initial DE-only report (`dq_report_initial.csv`)
4. Visualize distributions (`salary_boxplot.png`, `age_histogram.png`)
5. AI-generated anomaly notes added to final report (`dq_report_with_ai.csv`)

---

## **Files**

| File | Description |
|------|-------------|
| `employee_data.csv` | Raw dataset |
| `data_quality_ai.py` | Python script (pipeline) |
| `dq_report_initial.csv` | DE-only data quality report |
| `dq_report_with_ai.csv` | Final data quality report with AI notes |
| `salary_boxplot.png` | Salary distribution visualization |
| `age_histogram.png` | Age distribution visualization |

---

## **Installation**

```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy matplotlib seaborn transformers torch


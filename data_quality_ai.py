# =====================
# AI-Powered Data Quality Monitoring
# =====================

import pandas as pd
from transformers import pipeline
import seaborn as sns
import matplotlib.pyplot as plt

# ---------- Step 1: Load Data ----------
df = pd.read_csv("employee_data.csv")
print("Raw Data:")
print(df)

# ---------- Step 2: Clean Data ----------
df['Age'].fillna(df['Age'].median(), inplace=True)  # Fill missing ages
df = df[df['Age'].between(18, 100)]                 # Remove unrealistic ages
df = df[df['Salary'] <= 200000]                    # Remove unrealistic salaries
print("\nCleaned Data:")
print(df)

# ---------- Step 3 / Step 5: Generate DE Report ----------
dq_rows = []
for col in df.columns:
    total = len(df)
    null_pct = df[col].isnull().mean() * 100
    dq_rows.append({
        'Column': col,
        'Total_Rows': total,
        'Null_Percentage': round(null_pct, 2),
        'AI_Notes': ""   # placeholder
    })
dq_report = pd.DataFrame(dq_rows)
dq_report.to_csv("dq_report_initial.csv", index=False)
print("\nInitial Data Quality Report (DE only):")
print(dq_report)

# ---------- Step 7: Visualization (optional) ----------
sns.boxplot(x='Salary', data=df)
plt.title("Salary Distribution with Outliers")
plt.savefig("salary_boxplot.png")
plt.close()

sns.histplot(df['Age'], bins=10)
plt.title("Age Distribution")
plt.savefig("age_histogram.png")
plt.close()
print("\nVisualizations saved: salary_boxplot.png, age_histogram.png")

# ---------- Step 6: Add AI Notes ----------
ai = pipeline("text-generation", model="distilgpt2")  # lightweight local model
ai_notes_list = []

for col in df.columns:
    sample_values = df[col].dropna().tolist()[:10]  # sample first 10 values
    prompt = f"Analyze this column for anomalies: {sample_values}"
    result = ai(prompt, max_length=50)
    ai_notes_list.append(result[0]['generated_text'])

dq_report['AI_Notes'] = ai_notes_list
dq_report.to_csv("dq_report_with_ai.csv", index=False)
print("\nData Quality Report (with AI):")
print(dq_report)


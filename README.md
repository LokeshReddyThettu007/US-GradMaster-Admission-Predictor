# University Admission Prediction - Comprehensive EDA

This repository contains a comprehensive exploratory data analysis (EDA) of a US university admissions dataset with 25,000 records.

## Project Structure

```
.
├── us_university_master_admissions_25000.csv  # Main dataset
├── comprehensive_eda.py                      # Complete EDA script
├── university_admissions_eda.ipynb           # Jupyter Notebook version of EDA
├── eda_summary_report.md                     # Summary of key findings
├── eda_plots/                                # Generated visualizations
│   ├── *.png                                 # Distribution plots, correlations, etc.
└── README.md                                 # This file
```

## Dataset Overview

The dataset contains information about:
- University characteristics (tier, acceptance rates, tuition costs)
- Applicant profiles (academic records, test scores, demographics)
- Application outcomes (admission probability, scholarship chance, visa approval)

## Key Files

### 1. `comprehensive_eda.py`
A complete Python script that performs end-to-end exploratory data analysis including:
- Data structure overview
- Data quality assessment
- Univariate and bivariate analysis
- Categorical feature analysis
- Admission pipeline insights
- University-level analysis
- Applicant demographics patterns
- ML readiness evaluation
- Actionable insights summary

### 2. `university_admissions_eda.ipynb`
Jupyter Notebook version of the EDA with all visualizations embedded for interactive exploration.

### 3. `eda_summary_report.md`
Executive summary of key findings, insights, and recommendations.

### 4. `eda_plots/`
Directory containing all generated visualizations:
- Distribution plots for numerical features
- Correlation heatmap
- Boxplots showing relationships between variables
- Tier comparison charts
- Demographic distributions

## How to Use

### Run the Complete EDA
```bash
python comprehensive_eda.py
```

This will:
1. Generate all statistical analyses
2. Create visualizations in the `eda_plots/` directory
3. Output findings to the console

### Explore Interactively
Open `university_admissions_eda.ipynb` in Jupyter Notebook to explore the analysis interactively with embedded visualizations.

## Key Insights

- **GPA** is the strongest predictor of admission success
- **Research publications** significantly boost both admission and scholarship chances
- **Financial proof amount** directly correlates with visa approval probability
- **Top-tier universities** are substantially more selective
- **Work experience** shows diminishing returns beyond 24-36 months

## ML Readiness

The dataset is well-prepared for machine learning applications:
- No missing values
- Clear target variables (admit_prob, scholarship_chance, visa_prob)
- Identified scaling needs for certain features
- No data leakage detected
- Recommended modeling approaches provided

## Requirements

- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scipy

Install requirements with:
```bash
pip install pandas numpy matplotlib seaborn scipy
```# US-GradMaster-Admission-Predictor

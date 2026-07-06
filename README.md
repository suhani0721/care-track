# Patient Readmission Risk Analysis

This project is a complete end-to-end healthcare data analysis workflow built using Python, Pandas, SQLite, Matplotlib, Seaborn, and Scikit-learn.

It uses the **Diabetes 130-US Hospitals for Years 1999-2008** dataset from UCI / Kaggle and performs:

- CSV data loading
- SQLite database creation
- SQL-based analysis
- Data cleaning with Pandas
- Exploratory Data Analysis (EDA)
- Feature engineering
- Basic feature selection
- Final insight generation

The main goal of the project is to analyze patterns related to **patient readmission risk**, especially early readmissions within 30 days.

## Dataset Used

Source:
- [UCI Dataset Page](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

Main file used:
- `dataset/diabetic_data.csv`

Supporting file included in the dataset:
- `dataset/IDS_mapping.csv`

## Project Structure

Below is the current folder and file layout of the project:

```text
Codex/
├── .matplotlib/
├── dataset/
│   ├── diabetic_data.csv
│   └── IDS_mapping.csv
├── outputs/
│   ├── numeric_correlation_heatmap.png
│   ├── readmission_class_distribution.png
│   ├── readmission_rate_by_age.png
│   └── top_10_medications.png
├── readmission_project/
│   ├── analytics.py
│   ├── config.py
│   ├── data_processing.py
│   └── pipeline.py
├── diabetes_dataset.zip
├── patient_readmission.sqlite
├── patient_readmission_analysis.py
├── run_analysis.py
└── README.md
```

## Folder-by-Folder Explanation

### `.matplotlib/`

This folder is automatically used by Matplotlib to store its local cache files.

Why it exists:
- Matplotlib tries to create cache files when generating plots
- On some systems, the default cache path can cause permission issues
- This project redirects the cache into the workspace so the plots save cleanly

You usually do not need to edit anything in this folder.

### `dataset/`

This folder stores the raw input data.

Files inside:
- `diabetic_data.csv`: the main dataset used in the project
- `IDS_mapping.csv`: supporting lookup/mapping file that comes with the dataset

Purpose:
- keeps raw source data separate from generated outputs
- makes the project easier to reuse with the same dataset

### `outputs/`

This folder stores all saved visualization files generated during the EDA step.

Files created:
- `readmission_rate_by_age.png`
- `numeric_correlation_heatmap.png`
- `top_10_medications.png`
- `readmission_class_distribution.png`

Purpose:
- lets you see the analysis results visually without rerunning the code each time
- keeps plots organized in a dedicated output folder

### `readmission_project/`

This is the main code package of the project.

It contains the core logic split into four focused Python files:
- `config.py`
- `data_processing.py`
- `analytics.py`
- `pipeline.py`

This folder is the heart of the project.

## File-by-File Explanation

### `readmission_project/config.py`

This file contains project-wide settings and shared constants.

What it does:
- defines the base project path
- sets the Matplotlib cache folder
- defines the dataset path
- defines the SQLite database path
- defines the output folder path
- defines the SQLite table name
- stores the list of medication columns used in the medication analysis

Why this file is useful:
- if you need to change file locations later, you can do it in one place
- if you need to update medication columns, you know exactly where to look

### `readmission_project/data_processing.py`

This file handles the early-stage data work.

Functions inside this file:
- `ensure_output_directory()`
- `load_data()`
- `load_dataframe_to_sqlite()`
- `run_sql_queries()`
- `print_sql_results()`
- `clean_data()`
- `print_shape_comparison()`

What this file is responsible for:
- creating the output folder if it does not already exist
- loading the CSV into a Pandas DataFrame
- pushing the raw data into SQLite
- running the required SQL queries
- printing SQL output as formatted tables
- cleaning the raw dataset
- showing the before/after shape comparison

Cleaning logic performed here:
- replaces `"?"` with `NaN`
- drops columns with more than 40% missing values
- removes duplicate patient encounters using `patient_nbr`
- creates `readmitted_binary`
  - `1` if `readmitted == "<30"`
  - `0` otherwise

### `readmission_project/analytics.py`

This file handles most of the analysis layer after cleaning.

Functions inside this file:
- `calculate_medication_usage()`
- `generate_eda_plots()`
- `engineer_features()`
- `print_selected_features()`
- `build_summary_report()`
- `print_summary_report()`

What this file is responsible for:
- counting medication usage
- generating and saving plots
- encoding categorical data
- creating the engineered feature `num_medications_per_day`
- selecting the top 10 features using `SelectKBest(chi2)`
- building the final text summary

Plots generated from this file:
- readmission rate by age group
- correlation heatmap of numeric features
- top 10 medications used
- distribution of readmission classes

Feature engineering performed here:
- label encoding of categorical columns
- creation of `num_medications_per_day`
- top 10 feature selection based on chi-square scores

### `readmission_project/pipeline.py`

This file is the orchestrator of the entire project.

What it does:
- imports all required functions from the other modules
- runs the steps in the correct order
- ensures the terminal supports UTF-8 output
- coordinates the full end-to-end workflow

Execution flow inside this file:
1. Create output directory
2. Load raw CSV
3. Push data to SQLite
4. Run SQL analysis
5. Clean the data
6. Generate plots
7. Engineer features
8. Print selected features
9. Build the summary report
10. Print final completion message

If you want to understand the whole project quickly, this is one of the best files to read first.

### `run_analysis.py`

This is the main entry script used to run the project.

What it does:
- imports `run_analysis()` from `readmission_project.pipeline`
- starts the full workflow when executed

Why it exists:
- gives you a clean, obvious command to run
- keeps the top-level entry point simple

Recommended command:

```bash
python run_analysis.py
```

### `patient_readmission_analysis.py`

This is a compatibility wrapper.

What it does:
- also imports `run_analysis()` from the pipeline
- allows the project to run using the original script name

Why it exists:
- preserves backward compatibility with the older single-file project structure
- useful if someone still expects the old filename

### `patient_readmission.sqlite`

This is the SQLite database created from the raw CSV.

Purpose:
- stores the dataset in SQL form
- allows SQL-based analysis on the raw patient records

This database is recreated when the pipeline is run.

### `diabetes_dataset.zip`

This is the downloaded ZIP archive of the UCI dataset.

Purpose:
- acts as the original downloaded archive
- useful if you want to re-extract the dataset later

It is not required for the daily execution of the project as long as `dataset/diabetic_data.csv` already exists.

## What the Project Actually Does Step by Step

### Step 1: Data Loading and SQL Setup

The project first loads the raw CSV into a Pandas DataFrame.

Then it writes that DataFrame into a SQLite database table named:
- `patient_data`

After that, it runs these SQL analyses:
- count total patients by race and gender
- find the top 10 primary diagnoses (`diag_1`) by frequency
- calculate average `time_in_hospital` grouped by readmission status

These results are printed as clean text tables in the terminal.

### Step 2: Data Cleaning

The project cleans the raw data using Pandas.

Cleaning rules applied:
- all `"?"` values are replaced with `NaN`
- columns with more than 40% missing values are dropped
- duplicate patient records are removed using `patient_nbr`
- the `readmitted` column is converted into a binary column called `readmitted_binary`

Binary logic:
- `<30` becomes `1`
- `>30` and `NO` become `0`

It also prints the dataset shape before and after cleaning.

### Step 3: Exploratory Data Analysis

The project creates and saves four plots:

1. Readmission rate by age group
2. Correlation matrix heatmap for numeric columns
3. Top 10 medications used
4. Pie chart of readmission class distribution

All plots are saved into the `outputs/` folder as PNG files.

### Step 4: Feature Engineering

The project prepares the data for a simple feature relevance analysis.

It does the following:
- label encodes categorical columns
- creates a new feature:
  - `num_medications_per_day = num_medications / time_in_hospital`
- applies `SelectKBest` with `chi2`
- selects the top 10 most relevant features

The selected feature names are printed in the terminal.

### Step 5: Insights and Summary Report

At the end, the project prints a final summary containing:
- total patients analyzed
- overall readmission rate
- age group with the highest readmission rate
- top 3 diagnoses in readmitted patients
- most common medication among readmitted patients
- a short recommendation based on the findings

Finally, it prints:

```text
Analysis Complete ✓
```

## Current Output Summary

When the project was last run successfully, it produced results like:

- Total patients analyzed: `71,518`
- Overall readmission rate: `8.80%`
- Highest readmission age group: `[80-90)`
- Most common medication among readmitted patients: `insulin`

These values can change slightly if the code or preprocessing logic changes.

## How to Run the Project

Open a terminal in the project root and run:

```bash
python run_analysis.py
```

Alternative command:

```bash
python patient_readmission_analysis.py
```

## Python Libraries Used

This project uses only the following main libraries as requested:

- `pandas`
- `sqlite3`
- `matplotlib`
- `seaborn`
- `sklearn`

## Expected Output Files

After running the project, you should have:

- `patient_readmission.sqlite`
- `outputs/readmission_rate_by_age.png`
- `outputs/numeric_correlation_heatmap.png`
- `outputs/top_10_medications.png`
- `outputs/readmission_class_distribution.png`

## If You Want to Modify the Project Later

Here is the fastest way to know where to make changes:

- Want to change file paths or medication column names?
  Edit `readmission_project/config.py`

- Want to change SQL queries or cleaning logic?
  Edit `readmission_project/data_processing.py`

- Want to change plots, feature engineering, or the final summary?
  Edit `readmission_project/analytics.py`

- Want to change the execution order of the full project?
  Edit `readmission_project/pipeline.py`

- Want to change how the project is launched?
  Edit `run_analysis.py`

## Notes About Auto-Generated Files

Some files or folders may appear automatically after execution.

Examples:
- `.matplotlib/`
- `readmission_project/__pycache__/`

These are normal generated files used by Python or Matplotlib.

You do not normally need to edit them.

## Quick Reading Guide

If later you forget how the project works, read files in this order:

1. `README.md`
2. `readmission_project/pipeline.py`
3. `readmission_project/config.py`
4. `readmission_project/data_processing.py`
5. `readmission_project/analytics.py`

That order will give you the fastest full understanding of the project.

## Final One-Line Summary

This project takes a hospital diabetes dataset, stores it in SQLite, cleans it with Pandas, analyzes readmission behavior with SQL and visualizations, engineers useful features, and prints a final healthcare-focused summary report.

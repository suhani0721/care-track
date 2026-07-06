from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.preprocessing import LabelEncoder


# Calculate medication usage counts by counting rows where the medication was not marked as 'No'.
def calculate_medication_usage(df: pd.DataFrame, medication_columns: list[str]) -> pd.Series:
    available_medications = [column for column in medication_columns if column in df.columns]
    usage_counts = {
        medication: df[medication].fillna("No").ne("No").sum()
        for medication in available_medications
    }
    return pd.Series(usage_counts).sort_values(ascending=False)


# Create and save all required EDA visualizations as PNG files.
def generate_eda_plots(df: pd.DataFrame, output_dir: Path, medication_columns: list[str]) -> None:
    print("\nGenerating EDA plots...")

    sns.set_theme(style="whitegrid")

    age_readmission = (
        df.groupby("age", observed=False)["readmitted_binary"]
        .mean()
        .sort_index()
        .mul(100)
        .reset_index(name="readmission_rate")
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(data=age_readmission, x="age", y="readmission_rate", color="#4C72B0")
    plt.title("Readmission Rate by Age Group")
    plt.xlabel("Age Group")
    plt.ylabel("Readmission Rate (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "readmission_rate_by_age.png", dpi=300)
    plt.close()

    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    correlation_matrix = df[numeric_columns].corr()

    plt.figure(figsize=(12, 9))
    sns.heatmap(correlation_matrix, cmap="coolwarm", center=0)
    plt.title("Correlation Matrix of Numeric Features")
    plt.tight_layout()
    plt.savefig(output_dir / "numeric_correlation_heatmap.png", dpi=300)
    plt.close()

    medication_usage = calculate_medication_usage(df, medication_columns).head(10).reset_index()
    medication_usage.columns = ["medication", "usage_count"]

    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=medication_usage,
        x="medication",
        y="usage_count",
        hue="medication",
        palette="Blues_d",
        legend=False,
    )
    plt.title("Top 10 Medications Used")
    plt.xlabel("Medication")
    plt.ylabel("Number of Patient Encounters")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "top_10_medications.png", dpi=300)
    plt.close()

    readmission_distribution = df["readmitted_binary"].value_counts().sort_index()
    pie_labels = ["Not Readmitted <30 Days", "Readmitted <30 Days"]

    plt.figure(figsize=(7, 7))
    plt.pie(
        readmission_distribution,
        labels=pie_labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#55A868", "#C44E52"],
    )
    plt.title("Distribution of Readmission Classes")
    plt.tight_layout()
    plt.savefig(output_dir / "readmission_class_distribution.png", dpi=300)
    plt.close()


# Encode categorical data, create a rate-based medication feature, and select the top features.
def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    feature_df = df.copy()

    feature_df["num_medications_per_day"] = (
        feature_df["num_medications"] / feature_df["time_in_hospital"].replace(0, 1)
    )

    model_df = feature_df.drop(columns=["readmitted"]).copy()

    for column in model_df.columns:
        if model_df[column].dtype == "object":
            encoder = LabelEncoder()
            model_df[column] = encoder.fit_transform(model_df[column].fillna("Missing").astype(str))
        else:
            model_df[column] = model_df[column].fillna(0)

    if "readmitted_binary" not in model_df.columns:
        raise ValueError("Target column 'readmitted_binary' was not created during cleaning.")

    target = model_df["readmitted_binary"]
    candidate_features = model_df.drop(columns=["readmitted_binary", "encounter_id", "patient_nbr"], errors="ignore")

    selector = SelectKBest(score_func=chi2, k=10)
    selector.fit(candidate_features, target)

    selected_feature_names = candidate_features.columns[selector.get_support()].tolist()
    return model_df, selected_feature_names


# Print the selected features so the user can quickly see the most informative columns.
def print_selected_features(selected_features: list[str]) -> None:
    print("\n" + "=" * 80)
    print("STEP 4 - SELECTED FEATURES")
    print("=" * 80)
    for index, feature in enumerate(selected_features, start=1):
        print(f"{index}. {feature}")


# Summarize the main business insights required for the final report.
def build_summary_report(df: pd.DataFrame, medication_columns: list[str]) -> dict[str, object]:
    total_patients = len(df)
    overall_readmission_rate = df["readmitted_binary"].mean() * 100

    age_group_rates = df.groupby("age", observed=False)["readmitted_binary"].mean()
    highest_readmission_age_group = age_group_rates.idxmax()

    top_readmitted_diagnoses = (
        df.loc[df["readmitted_binary"] == 1, "diag_1"]
        .dropna()
        .value_counts()
        .head(3)
    )

    readmitted_df = df.loc[df["readmitted_binary"] == 1]
    common_readmitted_medication = calculate_medication_usage(readmitted_df, medication_columns).idxmax()

    recommendation = (
        "Prioritize discharge planning and follow-up outreach for older high-risk diabetes patients, "
        "especially those with the most frequent primary diagnoses and heavier medication burden."
    )

    return {
        "total_patients": total_patients,
        "overall_readmission_rate": overall_readmission_rate,
        "highest_readmission_age_group": highest_readmission_age_group,
        "top_readmitted_diagnoses": top_readmitted_diagnoses,
        "common_readmitted_medication": common_readmitted_medication,
        "recommendation": recommendation,
    }


# Print a clean text summary of the key analytical findings.
def print_summary_report(summary: dict[str, object]) -> None:
    print("\n" + "=" * 80)
    print("STEP 5 - INSIGHTS & SUMMARY REPORT")
    print("=" * 80)
    print(f"Total patients analyzed: {summary['total_patients']:,}")
    print(f"Overall readmission rate: {summary['overall_readmission_rate']:.2f}%")
    print(f"Age group with highest readmission rate: {summary['highest_readmission_age_group']}")
    print("Top 3 diagnoses in readmitted patients:")

    for diagnosis, count in summary["top_readmitted_diagnoses"].items():
        print(f"  - {diagnosis}: {count:,}")

    print(f"Most common medication among readmitted patients: {summary['common_readmitted_medication']}")
    print(f"Key recommendation: {summary['recommendation']}")

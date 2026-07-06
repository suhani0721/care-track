import sqlite3
from pathlib import Path

import pandas as pd


# Create the output folder before saving plots and other artifacts.
def ensure_output_directory(output_dir: Path) -> None:
    output_dir.mkdir(exist_ok=True)


# Load the source CSV file into a Pandas DataFrame.
def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Place diabetic_data.csv in the dataset folder."
        )

    return pd.read_csv(csv_path)


# Push the raw DataFrame into SQLite so SQL queries can be executed on it.
def load_dataframe_to_sqlite(
    df: pd.DataFrame,
    db_path: Path,
    table_name: str,
) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    df.to_sql(table_name, connection, if_exists="replace", index=False)
    return connection


# Run the required SQL queries and return them as DataFrames for pretty printing.
def run_sql_queries(connection: sqlite3.Connection, table_name: str) -> dict[str, pd.DataFrame]:
    queries = {
        "Total patients by race and gender": f"""
            SELECT
                race,
                gender,
                COUNT(*) AS total_patients
            FROM {table_name}
            GROUP BY race, gender
            ORDER BY total_patients DESC;
        """,
        "Top 10 diagnoses (diag_1) by frequency": f"""
            SELECT
                diag_1,
                COUNT(*) AS frequency
            FROM {table_name}
            WHERE diag_1 IS NOT NULL AND diag_1 <> '?'
            GROUP BY diag_1
            ORDER BY frequency DESC
            LIMIT 10;
        """,
        "Average time_in_hospital grouped by readmission status": f"""
            SELECT
                readmitted,
                ROUND(AVG(time_in_hospital), 2) AS average_time_in_hospital
            FROM {table_name}
            GROUP BY readmitted
            ORDER BY readmitted;
        """,
    }

    return {title: pd.read_sql_query(query, connection) for title, query in queries.items()}


# Print each SQL query result as a simple formatted text table.
def print_sql_results(results: dict[str, pd.DataFrame]) -> None:
    print("\n" + "=" * 80)
    print("STEP 1 - SQL QUERY RESULTS")
    print("=" * 80)

    for title, result_df in results.items():
        print(f"\n{title}")
        print("-" * len(title))
        print(result_df.to_string(index=False))


# Clean the dataset by handling missing values, reducing sparse columns, and creating the binary target.
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, tuple[int, int], tuple[int, int]]:
    before_shape = df.shape

    cleaned_df = df.replace("?", pd.NA).copy()

    missing_ratio = cleaned_df.isna().mean()
    columns_to_drop = missing_ratio[missing_ratio > 0.40].index.tolist()
    cleaned_df = cleaned_df.drop(columns=columns_to_drop)

    cleaned_df = cleaned_df.drop_duplicates(subset="patient_nbr", keep="first").copy()
    cleaned_df["readmitted_binary"] = cleaned_df["readmitted"].apply(lambda value: 1 if value == "<30" else 0)

    after_shape = cleaned_df.shape
    return cleaned_df, before_shape, after_shape


# Print a compact before-and-after view so the impact of cleaning is easy to understand.
def print_shape_comparison(before_shape: tuple[int, int], after_shape: tuple[int, int]) -> None:
    print("\n" + "=" * 80)
    print("STEP 2 - DATA CLEANING SUMMARY")
    print("=" * 80)
    print(f"Shape before cleaning : {before_shape}")
    print(f"Shape after cleaning  : {after_shape}")

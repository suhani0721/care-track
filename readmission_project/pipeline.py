import sys

from readmission_project.config import DATA_PATH, DB_PATH, MEDICATION_COLUMNS, OUTPUT_DIR, TABLE_NAME
from readmission_project.analytics import (
    build_summary_report,
    engineer_features,
    generate_eda_plots,
    print_selected_features,
    print_summary_report,
)
from readmission_project.data_processing import (
    clean_data,
    ensure_output_directory,
    load_data,
    load_dataframe_to_sqlite,
    print_shape_comparison,
    print_sql_results,
    run_sql_queries,
)


# Coordinate the full end-to-end workflow from raw data to saved plots and final report.
def run_analysis() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ensure_output_directory(OUTPUT_DIR)

    raw_df = load_data(DATA_PATH)
    connection = load_dataframe_to_sqlite(raw_df, DB_PATH, TABLE_NAME)

    try:
        sql_results = run_sql_queries(connection, TABLE_NAME)
        print_sql_results(sql_results)
    finally:
        connection.close()

    cleaned_df, before_shape, after_shape = clean_data(raw_df)
    print_shape_comparison(before_shape, after_shape)

    generate_eda_plots(cleaned_df, OUTPUT_DIR, MEDICATION_COLUMNS)

    _, selected_features = engineer_features(cleaned_df)
    print_selected_features(selected_features)

    summary = build_summary_report(cleaned_df, MEDICATION_COLUMNS)
    print_summary_report(summary)

    print("\nAnalysis Complete ✓")

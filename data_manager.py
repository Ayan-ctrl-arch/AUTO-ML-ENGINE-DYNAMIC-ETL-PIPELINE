# ============================================================
# MODULE 1: DATA MANAGER
# Auto-ML Engine & Dynamic ETL Pipeline
# ============================================================

import os
import pandas as pd
import sqlite3 as sq


# ============================================================
# DATABASE SETTINGS
# ============================================================

DATABASE_NAME = "project_database.db"
DATA_TABLE = "SelectedData"
INFO_TABLE = "DatasetInfo"


# ============================================================
# 1. DATABASE CONNECTION
# ============================================================

def connect_db():
    """Connects to the local SQLite database."""
    return sq.connect(DATABASE_NAME)


# ============================================================
# 2. DATABASE SETUP
# ============================================================

def setup_database():
    """Creates the dataset information table if required."""

    conn = connect_db()
    cursor = conn.cursor()

    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {INFO_TABLE} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_name TEXT,
            total_rows INTEGER,
            total_columns INTEGER
        )
    """)

    conn.commit()
    conn.close()

    print("[SYSTEM] SQLite database initialized successfully.")


# ============================================================
# 3. FIND AVAILABLE CSV FILES
# ============================================================

def find_csv_files():
    """
    Scans the current project folder and returns
    all available CSV files.
    """

    csv_files = [
        file
        for file in os.listdir(".")
        if file.lower().endswith(".csv")
    ]

    return sorted(csv_files)


# ============================================================
# 4. DISPLAY DATASET MENU
# ============================================================

def choose_dataset(csv_files):
    """Displays available datasets and asks the user to select one."""

    print("\n" + "=" * 60)
    print("             AVAILABLE DATASETS")
    print("=" * 60)

    for number, file in enumerate(csv_files, 1):
        print(f"[{number}] {file}")

    print("=" * 60)

    while True:

        choice = input(
            f"Select dataset number (1-{len(csv_files)}): "
        ).strip()

        if choice.isdigit():

            choice = int(choice)

            if 1 <= choice <= len(csv_files):

                selected_file = csv_files[choice - 1]

                print(
                    f"\n[AUTO-SYSTEM] Selected dataset: "
                    f"{selected_file}"
                )

                return selected_file

        print(
            "[WARNING] Invalid selection. "
            "Please enter a valid dataset number."
        )


# ============================================================
# 5. LOAD DATASET
# ============================================================

def load_dataset(filename):
    """Reads the selected CSV file into a Pandas DataFrame."""

    try:

        df = pd.read_csv(filename)

        if df.empty:
            print(
                "[WARNING] The selected CSV file contains "
                "no data records."
            )
            return None

        print(
            "\n[SUCCESS] Dataset loaded successfully."
        )

        print(
            f"[INFO] Rows    : {df.shape[0]}"
        )

        print(
            f"[INFO] Columns : {df.shape[1]}"
        )

        return df

    except Exception as e:

        print(
            f"[ERROR] Could not read dataset: {e}"
        )

        return None


# ============================================================
# 6. DISPLAY BASIC DATASET INFORMATION
# ============================================================

def display_dataset_info(df):
    """Displays basic information about the selected dataset."""

    print("\n" + "=" * 60)
    print("             DATASET INFORMATION")
    print("=" * 60)

    print("\nColumn Names:")
    print(list(df.columns))

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDataset Shape:")
    print(df.shape)

    print("=" * 60)


# ============================================================
# 7. STORE DATASET IN SQLITE
# ============================================================

def save_to_database(df, dataset_name):
    """
    Stores the selected dataset in SQLite.

    The SelectedData table is replaced because the user
    selects one dataset for the current ML pipeline run.
    """

    try:

        conn = connect_db()

        # Store the complete selected dataset.
        #
        # The columns are kept dynamic because different
        # datasets can have different structures.
        df.to_sql(
            DATA_TABLE,
            conn,
            if_exists="replace",
            index=False
        )

        cursor = conn.cursor()

        # Keep only information about the current dataset.
        cursor.execute(
            f"DELETE FROM {INFO_TABLE}"
        )

        cursor.execute(
            f"""
            INSERT INTO {INFO_TABLE}
            (dataset_name, total_rows, total_columns)
            VALUES (?, ?, ?)
            """,
            (
                dataset_name,
                len(df),
                len(df.columns)
            )
        )

        conn.commit()
        conn.close()

        print(
            f"\n[SUCCESS] {len(df)} rows stored in "
            f"SQLite table '{DATA_TABLE}'."
        )

    except Exception as e:

        print(
            f"[ERROR] Could not store dataset: {e}"
        )


# ============================================================
# 8. READ SELECTED DATA FROM DATABASE
# ============================================================

def select_data():
    """
    Reads the currently selected dataset from SQLite
    and returns it as a Pandas DataFrame.
    """

    try:

        conn = connect_db()

        df = pd.read_sql_query(
            f"SELECT * FROM {DATA_TABLE}",
            conn
        )

        conn.close()

        return df

    except Exception as e:

        print(
            f"[ERROR] Could not read data from database: {e}"
        )

        return None


# ============================================================
# 9. READ DATASET INFORMATION
# ============================================================

def get_dataset_info():
    """Returns information about the currently selected dataset."""

    try:

        conn = connect_db()

        info = pd.read_sql_query(
            f"SELECT * FROM {INFO_TABLE}",
            conn
        )

        conn.close()

        return info

    except Exception as e:

        print(
            f"[ERROR] Could not read dataset information: {e}"
        )

        return None


# ============================================================
# 10. COMPLETE DATA MANAGER
# ============================================================

def run_data_manager():
    """
    Runs the complete Data Manager process:

    1. Initialize database
    2. Find CSV files
    3. Display dataset menu
    4. Load selected CSV
    5. Display dataset information
    6. Store dataset in SQLite
    7. Return DataFrame for Module 2
    """

    print("\n" + "=" * 60)
    print("       AUTO-ML ENGINE & DYNAMIC ETL PIPELINE")
    print("                    DATA MANAGER")
    print("=" * 60)

    # --------------------------------------------------------
    # STEP 1: DATABASE
    # --------------------------------------------------------

    setup_database()

    # --------------------------------------------------------
    # STEP 2: FIND CSV FILES
    # --------------------------------------------------------

    csv_files = find_csv_files()

    if not csv_files:

        print(
            "\n[ERROR] No CSV files found in the "
            "project folder."
        )

        print(
            "[INFO] Place at least one .csv file "
            "in the project folder."
        )

        return None

    # --------------------------------------------------------
    # STEP 3: SELECT DATASET
    # --------------------------------------------------------

    selected_file = choose_dataset(csv_files)

    # --------------------------------------------------------
    # STEP 4: LOAD DATASET
    # --------------------------------------------------------

    df = load_dataset(selected_file)

    if df is None:
        return None

    # --------------------------------------------------------
    # STEP 5: DISPLAY INFORMATION
    # --------------------------------------------------------

    display_dataset_info(df)

    # --------------------------------------------------------
    # STEP 6: SAVE TO SQLITE
    # --------------------------------------------------------

    save_to_database(
        df,
        selected_file
    )

    # --------------------------------------------------------
    # STEP 7: FINAL STATUS
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("           DATA MANAGER COMPLETED")
    print("=" * 60)

    print(
        f"[SUCCESS] Dataset '{selected_file}' "
        "is ready for Module 2."
    )

    # Return the DataFrame so that this module can
    # also be integrated directly into the pipeline.
    return df


# ============================================================
# SYSTEM EXECUTION
# ============================================================

if __name__ == "__main__":

    dataset = run_data_manager()

    if dataset is not None:

        print("\n" + "=" * 60)
        print("             DATABASE VIEW")
        print("=" * 60)

        database_data = select_data()

        if database_data is not None:
            print(database_data.head())

        print("\n[SYSTEM] Data Manager execution finished.")


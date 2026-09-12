# ============================================================
# MODULE 2: DATA CLEANER & SMART TARGETING
# Auto-ML Engine & Dynamic ETL Pipeline
# ============================================================

import pandas as pd
import data_manager


# ============================================================
# 1. TARGET COLUMN DETECTION
# ============================================================

def detect_target_column(df, target_col=None):
    """
    Detects a likely target column.

    Priority:
    1. User-provided target column
    2. Common target column names
    3. Returns None if no reliable target is found
    """

    if target_col is not None:

        if target_col in df.columns:
            return target_col

        print(
            f"[WARNING] Target column '{target_col}' "
            "was not found."
        )

    # Common target names used in ML datasets.
    target_candidates = [
        "target",
        "target_label",
        "label",
        "class",
        "survived",
        "outcome",
        "species",
        "result",
        "y"
    ]

    # First try exact column names.
    for candidate in target_candidates:

        if candidate in df.columns:
            return candidate

    # Then try case-insensitive matching.
    lower_columns = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in target_candidates:

        if candidate.lower() in lower_columns:
            return lower_columns[candidate.lower()]

    return None


# ============================================================
# 2. NUMERICAL FEATURE DETECTION
# ============================================================

def get_numeric_features(df, target_col=None):
    """
    Identifies numerical columns using select_dtypes().
    The target column is excluded from the feature list.
    """

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if target_col in numeric_columns:
        numeric_columns.remove(target_col)

    return numeric_columns


# ============================================================
# 3. CLEAN DATASET
# ============================================================

def clean_dataset(raw_df):
    """
    Performs basic data cleaning:

    1. Removes completely empty rows
    2. Removes duplicate rows
    3. Removes rows containing missing values
    """

    clean_df = raw_df.copy()

    # Remove completely empty rows.
    clean_df = clean_df.dropna(
        how="all"
    )

    # Remove duplicate records.
    clean_df = clean_df.drop_duplicates()

    # Remove rows containing remaining missing values.
    clean_df = clean_df.dropna()

    return clean_df


# ============================================================
# 4. PREPARE REINFORCEMENT LEARNING DATA
# ============================================================

def validate_rl_data(df):
    """
    Checks whether the dataset contains the basic
    transition columns required by Q-Learning.
    """

    required_columns = [
        "state",
        "action",
        "reward",
        "next_state"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Reinforcement Learning requires these columns: "
            + str(required_columns)
            + "\nMissing columns: "
            + str(missing_columns)
        )

    # Make sure reward is numeric.
    df["reward"] = pd.to_numeric(
        df["reward"],
        errors="coerce"
    )

    if df["reward"].isna().any():

        raise ValueError(
            "The 'reward' column contains invalid "
            "or non-numeric values."
        )

    return df


# ============================================================
# 5. MAIN DATA CLEANING FUNCTION
# ============================================================

def read_and_clean_data(
    task_type="supervised",
    target_col=None
):
    """
    Reads data from the Data Manager, cleans it,
    performs basic analysis, detects the target,
    and prepares information for the Master AI Router.

    task_type:
        supervised
        unsupervised
        reinforcement
    """

    print("\n" + "=" * 60)
    print("       DATA SANITIZATION & SMART TARGETING")
    print("=" * 60)

    # ========================================================
    # STEP 1: READ DATA FROM DATA MANAGER
    # ========================================================

    print("\n[READ] Fetching selected dataset from database...")

    raw_data = data_manager.select_data()

    if raw_data is None:

        raise ValueError(
            "No dataset could be retrieved from "
            "the Data Manager."
        )

    if not isinstance(raw_data, pd.DataFrame):

        raise TypeError(
            "Data Manager did not return a "
            "Pandas DataFrame."
        )

    raw_df = raw_data.copy()

    if raw_df.empty:

        raise ValueError(
            "The selected dataset is empty."
        )

    print(
        "[SUCCESS] Raw dataset retrieved successfully."
    )

    print(
        f"[INFO] Original Rows    : {len(raw_df)}"
    )

    print(
        f"[INFO] Original Columns : {len(raw_df.columns)}"
    )

    # ========================================================
    # STEP 2: BASIC DATA ANALYSIS
    # ========================================================

    print("\n" + "=" * 60)
    print("DATASET ANALYSIS")
    print("=" * 60)

    print("\nColumns:")
    print(list(raw_df.columns))

    print("\nData Types:")
    print(raw_df.dtypes)

    missing_values = raw_df.isnull().sum().sum()

    duplicate_rows = raw_df.duplicated().sum()

    print(
        "\nMissing Values      :",
        missing_values
    )

    print(
        "Duplicate Rows      :",
        duplicate_rows
    )

    # ========================================================
    # STEP 3: CLEAN DATA
    # ========================================================

    print("\n" + "=" * 60)
    print("DATA CLEANING")
    print("=" * 60)

    clean_df = clean_dataset(raw_df)

    print(
        "[CLEAN] Completely empty rows removed."
    )

    print(
        "[CLEAN] Duplicate rows removed."
    )

    print(
        "[CLEAN] Rows containing missing values removed."
    )

    print(
        f"\nRows Before Cleaning : {len(raw_df)}"
    )

    print(
        f"Rows After Cleaning  : {len(clean_df)}"
    )

    print(
        f"Rows Removed         : "
        f"{len(raw_df) - len(clean_df)}"
    )

    if clean_df.empty:

        raise ValueError(
            "No records remain after cleaning."
        )

    # ========================================================
    # STEP 4: TASK TYPE
    # ========================================================

    task_type = str(
        task_type
    ).strip().lower()

    valid_tasks = [
        "supervised",
        "unsupervised",
        "reinforcement"
    ]

    if task_type not in valid_tasks:

        raise ValueError(
            "Invalid task type. Choose: "
            + str(valid_tasks)
        )

    print(
        "\n[MODE] Learning Type:",
        task_type.upper()
    )

    # ========================================================
    # STEP 5: REINFORCEMENT LEARNING
    # ========================================================

    if task_type == "reinforcement":

        print("\n" + "=" * 60)
        print("REINFORCEMENT LEARNING VALIDATION")
        print("=" * 60)

        clean_df = validate_rl_data(
            clean_df
        )

        print(
            "[SUCCESS] Required RL transition "
            "columns detected."
        )

        print(
            "\nState      : state"
        )

        print(
            "Action     : action"
        )

        print(
            "Reward     : reward"
        )

        print(
            "Next State : next_state"
        )

        print("\n" + "=" * 60)
        print("DATA CLEANING COMPLETED")
        print("=" * 60)

        return {
            "Cleaned_Data": clean_df,
            "Target": None,
            "Features": [
                "state",
                "action",
                "reward",
                "next_state"
            ],
            "Numeric_Features": [],
            "Task_Type": "reinforcement"
        }

    # ========================================================
    # STEP 6: TARGET DETECTION
    # ========================================================

    detected_target = detect_target_column(
        clean_df,
        target_col
    )

    if task_type == "supervised":

        print("\n" + "=" * 60)
        print("SMART TARGET DETECTION")
        print("=" * 60)

        if detected_target is None:

            raise ValueError(
                "No target column could be detected "
                "automatically.\n"
                "Please provide the correct target "
                "column name."
            )

        print(
            "[SUCCESS] Target detected:",
            detected_target
        )

    else:

        print(
            "\n[INFO] Unsupervised Learning does "
            "not require a target column."
        )

        detected_target = None

    # ========================================================
    # STEP 7: NUMERICAL FEATURE DETECTION
    # ========================================================

    numeric_features = get_numeric_features(
        clean_df,
        detected_target
    )

    print("\n" + "=" * 60)
    print("NUMERICAL FEATURE DETECTION")
    print("=" * 60)

    if numeric_features:

        print(
            "[SUCCESS] Numerical features detected:"
        )

        for feature in numeric_features:
            print(
                " -",
                feature
            )

    else:

        print(
            "[WARNING] No numerical feature columns "
            "were detected."
        )

    # ========================================================
    # STEP 8: SEPARATE X AND y FOR SUPERVISED LEARNING
    # ========================================================

    X = None
    y = None

    if task_type == "supervised":

        X = clean_df.drop(
            columns=[detected_target]
        ).copy()

        y = clean_df[
            detected_target
        ].copy()

        print("\n" + "=" * 60)
        print("FEATURE / TARGET SEPARATION")
        print("=" * 60)

        print(
            "Features:",
            list(X.columns)
        )

        print(
            "Target  :",
            detected_target
        )

    # ========================================================
    # STEP 9: VERIFY CLEAN DATA
    # ========================================================

    print("\n" + "=" * 60)
    print("CLEAN DATA VERIFICATION")
    print("=" * 60)

    remaining_missing = (
        clean_df.isnull().sum().sum()
    )

    remaining_duplicates = (
        clean_df.duplicated().sum()
    )

    print(
        "Missing Values Remaining :",
        remaining_missing
    )

    print(
        "Duplicate Rows Remaining :",
        remaining_duplicates
    )

    print(
        "Final Shape              :",
        clean_df.shape
    )

    # ========================================================
    # STEP 10: FINAL MESSAGE
    # ========================================================

    print("\n" + "=" * 60)
    print("DATA SANITIZATION COMPLETED")
    print("=" * 60)

    print(
        "[SUCCESS] Cleaned data is ready "
        "for the Master AI Router."
    )

    # ========================================================
    # STEP 11: RETURN RESULTS
    # ========================================================

    return {
        "Cleaned_Data": clean_df,
        "Target": detected_target,
        "Features": list(X.columns) if X is not None else None,
        "Numeric_Features": numeric_features,
        "X": X,
        "y": y,
        "Task_Type": task_type
    }


# ============================================================
# SYSTEM EXECUTION
# ============================================================

if __name__ == "__main__":

    try:

        cleaned_results = read_and_clean_data(
            task_type="supervised"
        )

        print("\n" + "=" * 60)
        print("FINAL CLEANED DATA")
        print("=" * 60)

        print(
            cleaned_results["Cleaned_Data"]
        )

        print(
            "\nDetected Target:",
            cleaned_results["Target"]
        )

        print(
            "\nNumerical Features:",
            cleaned_results["Numeric_Features"]
        )

    except Exception as e:

        print(
            f"\n[ERROR] {e}"
        )

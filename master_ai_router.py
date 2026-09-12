# ============================================================
# MODULE 3: MASTER AI ROUTER
# Auto-ML Engine & Dynamic ETL Pipeline
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression
)

from sklearn.naive_bayes import GaussianNB

from sklearn.ensemble import RandomForestClassifier

from sklearn.neighbors import (
    KNeighborsClassifier,
    NearestNeighbors
)

from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
    DBSCAN
)

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    silhouette_score
)

import data_manager
import data_cleaner

from prediction_interface import run_prediction_interface

# ============================================================
# GENERAL HELPER FUNCTIONS
# ============================================================


def detect_target_column(df, target_col=None):
    """
    Detects a likely target column.

    Priority:
    1. User-provided target column
    2. Common target names
    3. Returns None if no target can be identified
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if target_col is not None:

        if target_col in df.columns:
            return target_col

        print(
            f"[WARNING] Target '{target_col}' "
            "was not found."
        )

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

    # Exact matching
    for candidate in target_candidates:

        if candidate in df.columns:
            return candidate

    # Case-insensitive matching
    lower_columns = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in target_candidates:

        if candidate.lower() in lower_columns:
            return lower_columns[candidate.lower()]

    return None


def detect_problem_type(df, target_col):
    """
    Detects whether a supervised dataset is more suitable
    for classification or regression.

    Rules:
    - Object/category/bool target -> Classification
    - Numeric target with exactly 2 unique values
      -> Classification
    - Otherwise -> Regression
    """

    y = df[target_col]

    if (
        y.dtype == "object"
        or str(y.dtype) == "category"
        or y.dtype == "bool"
    ):
        return "classification"

    if pd.api.types.is_numeric_dtype(y):

        unique_values = y.nunique()

        if unique_values == 2:
            return "classification"

        return "regression"

    return "classification"


def get_feature_columns(df, target_col):
    """Returns all columns except the target."""

    return [
        column
        for column in df.columns
        if column != target_col
    ]


def encode_features(X):
    """
    Encodes categorical feature columns using LabelEncoder.

    Returns:
        encoded X
        feature encoders
    """

    X = X.copy()

    feature_encoders = {}

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    for column in categorical_columns:

        encoder = LabelEncoder()

        X[column] = encoder.fit_transform(
            X[column].astype(str)
        )

        feature_encoders[column] = encoder

    return X, feature_encoders


def prepare_new_features(
    new_data,
    feature_cols,
    feature_encoders=None
):
    """
    Prepares new data using the same feature order
    and the same encoders used during training.
    """

    if isinstance(new_data, pd.DataFrame):

        new_df = new_data.copy()

    else:

        new_df = pd.DataFrame(
            new_data,
            columns=feature_cols
        )

    missing_features = [
        column
        for column in feature_cols
        if column not in new_df.columns
    ]

    if missing_features:

        raise ValueError(
            "New data is missing feature(s): "
            + str(missing_features)
        )

    new_df = new_df[
        feature_cols
    ].copy()

    if feature_encoders:

        for column, encoder in feature_encoders.items():

            new_df[column] = (
                new_df[column]
                .astype(str)
            )

            unknown_values = set(
                new_df[column]
            ) - set(
                encoder.classes_
            )

            if unknown_values:

                raise ValueError(
                    f"Unseen category found in "
                    f"'{column}': "
                    + str(unknown_values)
                )

            new_df[column] = (
                encoder.transform(
                    new_df[column]
                )
            )

    non_numeric = new_df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    if non_numeric:

        raise TypeError(
            "New data contains non-numeric "
            "feature(s): "
            + str(non_numeric)
        )

    return new_df


def safe_train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    classification=False
):
    """
    Performs a train/test split.

    Stratification is used for classification whenever
    the dataset has enough records in every class.
    """

    if classification:

        try:

            class_counts = (
                pd.Series(y)
                .value_counts()
            )

            if class_counts.min() >= 2:

                return train_test_split(
                    X,
                    y,
                    test_size=test_size,
                    random_state=random_state,
                    stratify=y
                )

        except Exception:
            pass

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )


# ============================================================
# 1. LINEAR REGRESSION
# ============================================================


def run_linear_regression(
    df,
    target_col,
    feature_cols=None,
    test_size=0.20,
    random_state=42,
    cv=5,
    new_data=None
):

    print("\n" + "=" * 60)
    print("LINEAR REGRESSION")
    print("=" * 60)

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    if target_col not in df.columns:
        raise ValueError(
            f"Target '{target_col}' was not found."
        )

    data = df.copy()

    y = data[
        target_col
    ].copy()

    if not pd.api.types.is_numeric_dtype(y):

        raise TypeError(
            "Linear Regression requires a "
            "numeric target."
        )

    if feature_cols is None:

        feature_cols = (
            data.drop(
                columns=[target_col]
            )
            .select_dtypes(
                include="number"
            )
            .columns
            .tolist()
        )

    else:

        feature_cols = list(
            feature_cols
        )

    if len(feature_cols) == 0:

        raise ValueError(
            "No numerical features are available "
            "for Linear Regression."
        )

    X = data[
        feature_cols
    ].copy()

    if X.isnull().sum().sum() > 0:
        raise ValueError(
            "Feature data contains missing values."
        )

    if y.isnull().sum() > 0:
        raise ValueError(
            "Target contains missing values."
        )

    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state
        )
    )

    print(
        "\nTraining Records:",
        len(X_train)
    )

    print(
        "Testing Records :",
        len(X_test)
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = LinearRegression()

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    r2 = r2_score(
        y_test,
        y_pred
    )

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    mse = mean_squared_error(
        y_test,
        y_pred
    )

    rmse = mse ** 0.5

    # --------------------------------------------------------
    # CROSS VALIDATION
    # --------------------------------------------------------

    cv_scores = cross_val_score(
        LinearRegression(),
        X,
        y,
        cv=cv,
        scoring="r2"
    )

    cv_mean = cv_scores.mean()

    # --------------------------------------------------------
    # COEFFICIENTS
    # --------------------------------------------------------

    coefficients = pd.DataFrame(
        {
            "Feature": feature_cols,
            "Coefficient": model.coef_
        }
    )

    coefficient_analysis = (
        coefficients.copy()
    )

    coefficient_analysis[
        "AbsoluteCoefficient"
    ] = (
        coefficient_analysis[
            "Coefficient"
        ].abs()
    )

    coefficient_analysis = (
        coefficient_analysis
        .sort_values(
            by="AbsoluteCoefficient",
            ascending=False
        )
    )

    # --------------------------------------------------------
    # NEW DATA
    # --------------------------------------------------------

    new_prediction = None

    if new_data is not None:

        new_df = prepare_new_features(
            new_data,
            feature_cols
        )

        new_prediction = (
            model.predict(new_df)
        )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("LINEAR REGRESSION RESULTS")
    print("=" * 60)

    print(
        "R2 Score       :",
        round(r2, 4)
    )

    print(
        "MAE            :",
        round(mae, 4)
    )

    print(
        "MSE            :",
        round(mse, 4)
    )

    print(
        "RMSE           :",
        round(rmse, 4)
    )

    print(
        "CV Mean R2     :",
        round(cv_mean, 4)
    )

    return {
        "Algorithm": "Linear Regression",
        "Problem_Type": "Regression",
        "Model": model,
        "Features": feature_cols,
        "Target": target_col,
        "Predictions": y_pred,
        "Actual": y_test,
        "R2_Score": r2,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "CV_Scores": cv_scores,
        "CV_Mean": cv_mean,
        "Coefficients": coefficients,
        "Coefficient_Analysis":
            coefficient_analysis,
        "Intercept": model.intercept_,
        "New_Prediction": new_prediction,
        "Score": r2
    }


# ============================================================
# 2. LOGISTIC REGRESSION
# ============================================================


def run_logistic_regression(
    df,
    target_col,
    feature_cols=None,
    test_size=0.20,
    random_state=42,
    max_iter=1000,
    new_data=None
):

    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION")
    print("=" * 60)

    data = df.copy()

    if feature_cols is None:

        feature_cols = get_feature_columns(
            data,
            target_col
        )

    else:

        feature_cols = list(
            feature_cols
        )

    if len(feature_cols) == 0:
        raise ValueError(
            "No feature columns available."
        )

    X = data[
        feature_cols
    ].copy()

    y = data[
        target_col
    ].copy()

    # --------------------------------------------------------
    # ENCODE FEATURES
    # --------------------------------------------------------

    X, feature_encoders = (
        encode_features(X)
    )

    # --------------------------------------------------------
    # ENCODE TARGET
    # --------------------------------------------------------

    target_encoder = None

    if (
        y.dtype == "object"
        or str(y.dtype) == "category"
        or y.dtype == "bool"
    ):

        target_encoder = LabelEncoder()

        y = target_encoder.fit_transform(
            y.astype(str)
        )

    if X.isnull().sum().sum() > 0:
        raise ValueError(
            "Features contain missing values."
        )

    if pd.isna(y).any():
        raise ValueError(
            "Target contains missing values."
        )

    # --------------------------------------------------------
    # SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (
        safe_train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            classification=True
        )
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = LogisticRegression(
        max_iter=max_iter
    )

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    # --------------------------------------------------------
    # NEW DATA
    # --------------------------------------------------------

    new_prediction = None
    new_probability = None
    displayed_prediction = None

    if new_data is not None:

        new_df = prepare_new_features(
            new_data,
            feature_cols,
            feature_encoders
        )

        new_prediction = (
            model.predict(new_df)
        )

        new_probability = (
            model.predict_proba(new_df)
        )

        if target_encoder is not None:

            displayed_prediction = (
                target_encoder.inverse_transform(
                    new_prediction
                )
            )

        else:

            displayed_prediction = (
                new_prediction
            )

    # --------------------------------------------------------
    # RETURN
    # --------------------------------------------------------

    print(
        "\nAccuracy :",
        round(accuracy, 4)
    )

    print(
        "Precision:",
        round(precision, 4)
    )

    print(
        "Recall   :",
        round(recall, 4)
    )

    print(
        "F1 Score :",
        round(f1, 4)
    )

    return {
        "Algorithm": "Logistic Regression",
        "Problem_Type": "Classification",
        "Model": model,
        "Features": feature_cols,
        "Target": target_col,
        "Feature_Encoders":
            feature_encoders,
        "Target_Encoder":
            target_encoder,
        "Predictions": y_pred,
        "Actual": y_test,
        "Probabilities": probabilities,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Confusion_Matrix": cm,
        "Classification_Report": report,
        "New_Prediction": new_prediction,
        "Displayed_Prediction":
            displayed_prediction,
        "New_Probability":
            new_probability,
        "Score": accuracy
    }


# ============================================================
# 3. NAIVE BAYES
# ============================================================


def run_naive_bayes(
    df,
    target_col,
    feature_cols=None,
    test_size=0.20,
    random_state=42,
    new_data=None
):

    print("\n" + "=" * 60)
    print("GAUSSIAN NAIVE BAYES")
    print("=" * 60)

    data = df.copy()

    if feature_cols is None:

        feature_cols = get_feature_columns(
            data,
            target_col
        )

    else:

        feature_cols = list(
            feature_cols
        )

    X = data[
        feature_cols
    ].copy()

    y = data[
        target_col
    ].copy()

    # --------------------------------------------------------
    # FIXED: DO NOT REMOVE TARGET BEFORE CHECKING IT
    # --------------------------------------------------------

    X, feature_encoders = (
        encode_features(X)
    )

    target_encoder = None

    if (
        y.dtype == "object"
        or str(y.dtype) == "category"
        or y.dtype == "bool"
    ):

        target_encoder = LabelEncoder()

        y = target_encoder.fit_transform(
            y.astype(str)
        )

    if X.isnull().sum().sum() > 0:
        raise ValueError(
            "Features contain missing values."
        )

    if pd.isna(y).any():
        raise ValueError(
            "Target contains missing values."
        )

    # --------------------------------------------------------
    # SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (
        safe_train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            classification=True
        )
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = GaussianNB()

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    # --------------------------------------------------------
    # NEW DATA
    # --------------------------------------------------------

    new_prediction = None
    new_probability = None
    displayed_prediction = None

    if new_data is not None:

        new_df = prepare_new_features(
            new_data,
            feature_cols,
            feature_encoders
        )

        new_prediction = (
            model.predict(new_df)
        )

        new_probability = (
            model.predict_proba(new_df)
        )

        if target_encoder is not None:

            displayed_prediction = (
                target_encoder.inverse_transform(
                    new_prediction
                )
            )

        else:

            displayed_prediction = (
                new_prediction
            )

    print(
        "\nAccuracy :",
        round(accuracy, 4)
    )

    print(
        "Precision:",
        round(precision, 4)
    )

    print(
        "Recall   :",
        round(recall, 4)
    )

    print(
        "F1 Score :",
        round(f1, 4)
    )

    return {
        "Algorithm": "Naive Bayes",
        "Problem_Type": "Classification",
        "Model": model,
        "Features": feature_cols,
        "Target": target_col,
        "Feature_Encoders":
            feature_encoders,
        "Target_Encoder":
            target_encoder,
        "Predictions": y_pred,
        "Actual": y_test,
        "Probabilities": probabilities,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Confusion_Matrix": cm,
        "Classification_Report": report,
        "New_Prediction": new_prediction,
        "Displayed_Prediction":
            displayed_prediction,
        "New_Probability":
            new_probability,
        "Score": accuracy
    }


# ============================================================
# 4. RANDOM FOREST
# ============================================================


def run_random_forest(
    df,
    target_col,
    feature_cols=None,
    test_size=0.20,
    random_state=42,
    n_estimators=100,
    new_data=None
):

    print("\n" + "=" * 60)
    print("RANDOM FOREST CLASSIFICATION")
    print("=" * 60)

    data = df.copy()

    if feature_cols is None:

        feature_cols = get_feature_columns(
            data,
            target_col
        )

    else:

        feature_cols = list(
            feature_cols
        )

    X = data[
        feature_cols
    ].copy()

    y = data[
        target_col
    ].copy()

    # --------------------------------------------------------
    # ENCODE
    # --------------------------------------------------------

    X, feature_encoders = (
        encode_features(X)
    )

    target_encoder = None

    if (
        y.dtype == "object"
        or str(y.dtype) == "category"
        or y.dtype == "bool"
    ):

        target_encoder = LabelEncoder()

        y = target_encoder.fit_transform(
            y.astype(str)
        )

    if X.isnull().sum().sum() > 0:
        raise ValueError(
            "Features contain missing values."
        )

    # --------------------------------------------------------
    # SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (
        safe_train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            classification=True
        )
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )

    model.fit(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

    probabilities = model.predict_proba(
        X_test
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    # --------------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------------

    feature_importance = pd.DataFrame(
        {
            "Feature": feature_cols,
            "Importance":
                model.feature_importances_
        }
    )

    feature_importance = (
        feature_importance
        .sort_values(
            by="Importance",
            ascending=False
        )
    )

    # --------------------------------------------------------
    # NEW DATA
    # --------------------------------------------------------

    new_prediction = None
    new_probability = None
    displayed_prediction = None

    if new_data is not None:

        new_df = prepare_new_features(
            new_data,
            feature_cols,
            feature_encoders
        )

        new_prediction = (
            model.predict(new_df)
        )

        new_probability = (
            model.predict_proba(new_df)
        )

        if target_encoder is not None:

            displayed_prediction = (
                target_encoder.inverse_transform(
                    new_prediction
                )
            )

        else:

            displayed_prediction = (
                new_prediction
            )

    print(
        "\nAccuracy :",
        round(accuracy, 4)
    )

    print(
        "Precision:",
        round(precision, 4)
    )

    print(
        "Recall   :",
        round(recall, 4)
    )

    print(
        "F1 Score :",
        round(f1, 4)
    )

    print("\nFeature Importance:")
    print(feature_importance)

    return {
        "Algorithm": "Random Forest",
        "Problem_Type": "Classification",
        "Model": model,
        "Features": feature_cols,
        "Target": target_col,
        "Feature_Encoders":
            feature_encoders,
        "Target_Encoder":
            target_encoder,
        "Predictions": y_pred,
        "Actual": y_test,
        "Probabilities": probabilities,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Confusion_Matrix": cm,
        "Classification_Report": report,
        "Feature_Importance":
            feature_importance,
        "New_Prediction":
            new_prediction,
        "Displayed_Prediction":
            displayed_prediction,
        "New_Probability":
            new_probability,
        "Score": accuracy
    }


# ============================================================
# 5. K-NEAREST NEIGHBORS
# ============================================================


def run_knn(
    df,
    target_col,
    feature_cols=None,
    test_size=0.20,
    random_state=42,
    k_values=(3, 5, 7, 9),
    new_data=None
):

    print("\n" + "=" * 60)
    print("K-NEAREST NEIGHBORS (KNN)")
    print("=" * 60)

    data = df.copy()

    if feature_cols is None:

        feature_cols = get_feature_columns(
            data,
            target_col
        )

    else:

        feature_cols = list(
            feature_cols
        )

    X = data[
        feature_cols
    ].copy()

    y = data[
        target_col
    ].copy()

    # --------------------------------------------------------
    # ENCODING
    # --------------------------------------------------------

    X, feature_encoders = (
        encode_features(X)
    )

    target_encoder = None

    if (
        y.dtype == "object"
        or str(y.dtype) == "category"
        or y.dtype == "bool"
    ):

        target_encoder = LabelEncoder()

        y = target_encoder.fit_transform(
            y.astype(str)
        )

    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = (
        safe_train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            classification=True
        )
    )

    # --------------------------------------------------------
    # SCALING
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = (
        scaler.fit_transform(
            X_train
        )
    )

    X_test_scaled = (
        scaler.transform(
            X_test
        )
    )

    # --------------------------------------------------------
    # CHOOSE K USING TRAINING DATA ONLY
    #
    # This avoids choosing K by repeatedly looking
    # at the final test set.
    # --------------------------------------------------------

    possible_k = []

    for k in k_values:

        if (
            isinstance(k, int)
            and k > 0
            and k <= len(X_train)
        ):

            possible_k.append(k)

    if not possible_k:

        possible_k = [1]

    # Create an inner validation split.
    best_k = possible_k[0]
    best_validation_accuracy = -1

    if len(X_train) >= 5:

        inner_X_train, inner_X_validation, \
            inner_y_train, inner_y_validation = (
                train_test_split(
                    X_train_scaled,
                    y_train,
                    test_size=0.20,
                    random_state=random_state,
                    stratify=(
                        y_train
                        if (
                            pd.Series(y_train)
                            .value_counts()
                            .min() >= 2
                        )
                        else None
                    )
                )
            )

        for k in possible_k:

            if k > len(inner_X_train):
                continue

            current_model = (
                KNeighborsClassifier(
                    n_neighbors=k
                )
            )

            current_model.fit(
                inner_X_train,
                inner_y_train
            )

            validation_prediction = (
                current_model.predict(
                    inner_X_validation
                )
            )

            validation_accuracy = (
                accuracy_score(
                    inner_y_validation,
                    validation_prediction
                )
            )

            if (
                validation_accuracy
                > best_validation_accuracy
            ):

                best_validation_accuracy = (
                    validation_accuracy
                )

                best_k = k

    # --------------------------------------------------------
    # FINAL MODEL
    # --------------------------------------------------------

    model = KNeighborsClassifier(
        n_neighbors=best_k
    )

    model.fit(
        X_train_scaled,
        y_train
    )

    y_pred = model.predict(
        X_test_scaled
    )

    probabilities = model.predict_proba(
        X_test_scaled
    )

    # --------------------------------------------------------
    # TEST METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    # --------------------------------------------------------
    # K COMPARISON
    # --------------------------------------------------------

    comparison = []

    for k in possible_k:

        if k > len(X_train):
            continue

        current_model = (
            KNeighborsClassifier(
                n_neighbors=k
            )
        )

        current_model.fit(
            X_train_scaled,
            y_train
        )

        prediction = (
            current_model.predict(
                X_test_scaled
            )
        )

        current_accuracy = (
            accuracy_score(
                y_test,
                prediction
            )
        )

        comparison.append(
            {
                "K": k,
                "Accuracy":
                    current_accuracy
            }
        )

    comparison_df = pd.DataFrame(
        comparison
    )

    # --------------------------------------------------------
    # NEW DATA
    # --------------------------------------------------------

    new_prediction = None
    new_probability = None
    displayed_prediction = None

    if new_data is not None:

        new_df = prepare_new_features(
            new_data,
            feature_cols,
            feature_encoders
        )

        new_scaled = (
            scaler.transform(
                new_df
            )
        )

        new_prediction = (
            model.predict(
                new_scaled
            )
        )

        new_probability = (
            model.predict_proba(
                new_scaled
            )
        )

        if target_encoder is not None:

            displayed_prediction = (
                target_encoder.inverse_transform(
                    new_prediction
                )
            )

        else:

            displayed_prediction = (
                new_prediction
            )

    print(
        "\nBest K:",
        best_k
    )

    print(
        "Accuracy:",
        round(accuracy, 4)
    )

    print(
        "Precision:",
        round(precision, 4)
    )

    print(
        "Recall:",
        round(recall, 4)
    )

    print(
        "F1 Score:",
        round(f1, 4)
    )

    return {
        "Algorithm": "KNN",
        "Problem_Type": "Classification",
        "Model": model,
        "Scaler": scaler,
        "Feature_Encoders":
            feature_encoders,
        "Target_Encoder":
            target_encoder,
        "Features": feature_cols,
        "Target": target_col,
        "Best_K": best_k,
        "K_Comparison":
            comparison_df,
        "Predictions": y_pred,
        "Actual": y_test,
        "Probabilities":
            probabilities,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Confusion_Matrix": cm,
        "Classification_Report": report,
        "New_Prediction":
            new_prediction,
        "Displayed_Prediction":
            displayed_prediction,
        "New_Probability":
            new_probability,
        "Score": accuracy
    }


# ============================================================
# 6. UNSUPERVISED LEARNING
# ============================================================


def run_unsupervised(
    df,
    feature_cols=None,
    max_k=10,
    dbscan_min_samples=None,
    new_data=None
):

    print("\n" + "=" * 60)
    print("UNSUPERVISED LEARNING")
    print("=" * 60)

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    data = df.copy()

    # --------------------------------------------------------
    # NUMERICAL FEATURES
    # --------------------------------------------------------

    if feature_cols is None:

        feature_cols = (
            data.select_dtypes(
                include="number"
            )
            .columns
            .tolist()
        )

    else:

        feature_cols = list(
            feature_cols
        )

        missing = [
            column
            for column in feature_cols
            if column not in data.columns
        ]

        if missing:

            raise ValueError(
                "Feature(s) not found: "
                + str(missing)
            )

    if len(feature_cols) == 0:

        raise ValueError(
            "No numerical features available."
        )

    X = data[
        feature_cols
    ].copy()

    if X.isnull().sum().sum() > 0:

        raise ValueError(
            "Unsupervised learning requires "
            "complete numerical data."
        )

    if len(X) < 3:

        raise ValueError(
            "At least 3 records are required."
        )

    # --------------------------------------------------------
    # SCALING
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_scaled = (
        scaler.fit_transform(X)
    )

    n_samples = len(X)

    max_k = min(
        max_k,
        n_samples - 1
    )

    if max_k < 2:

        raise ValueError(
            "Not enough records for clustering."
        )

    # ========================================================
    # K-MEANS / WCSS
    # ========================================================

    wcss = []

    print("\n" + "=" * 60)
    print("K-MEANS / ELBOW METHOD")
    print("=" * 60)

    for k in range(
        1,
        max_k + 1
    ):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(
            X_scaled
        )

        wcss.append(
            model.inertia_
        )

        print(
            f"K = {k:<3} "
            f"WCSS = {model.inertia_:.4f}"
        )

    # ========================================================
    # K-MEANS SILHOUETTE
    # ========================================================

    kmeans_scores = {}

    print("\n" + "=" * 60)
    print("K-MEANS SILHOUETTE SCORES")
    print("=" * 60)

    for k in range(
        2,
        max_k + 1
    ):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(
            X_scaled
        )

        score = silhouette_score(
            X_scaled,
            labels
        )

        kmeans_scores[k] = score

        print(
            f"K = {k:<3} "
            f"Silhouette = {score:.4f}"
        )

    best_k = max(
        kmeans_scores,
        key=kmeans_scores.get
    )

    # Final K-Means model
    kmeans = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10
    )

    kmeans_labels = (
        kmeans.fit_predict(
            X_scaled
        )
    )

    kmeans_score = (
        silhouette_score(
            X_scaled,
            kmeans_labels
        )
    )

    # ========================================================
    # CLUSTER CENTERS
    # ========================================================

    centers = (
        scaler.inverse_transform(
            kmeans.cluster_centers_
        )
    )

    centers_df = pd.DataFrame(
        centers,
        columns=feature_cols
    )

    # ========================================================
    # HIERARCHICAL CLUSTERING
    # ========================================================

    hierarchical = (
        AgglomerativeClustering(
            n_clusters=best_k
        )
    )

    hierarchical_labels = (
        hierarchical.fit_predict(
            X_scaled
        )
    )

    hierarchical_score = (
        silhouette_score(
            X_scaled,
            hierarchical_labels
        )
    )

    # ========================================================
    # DBSCAN
    # ========================================================

    if dbscan_min_samples is None:

        dbscan_min_samples = max(
            2,
            min(
                5,
                int(
                    np.sqrt(
                        n_samples
                    )
                )
            )
        )

    neighbors = NearestNeighbors(
        n_neighbors=dbscan_min_samples
    )

    neighbors.fit(
        X_scaled
    )

    distances, _ = (
        neighbors.kneighbors(
            X_scaled
        )
    )

    kth_distances = np.sort(
        distances[:, -1]
    )

    median_distance = np.median(
        kth_distances
    )

    eps_values = [
        median_distance * 0.5,
        median_distance * 0.75,
        median_distance,
        median_distance * 1.25,
        median_distance * 1.5
    ]

    best_dbscan = None
    best_dbscan_score = -1
    best_eps = None

    for eps in eps_values:

        if eps <= 0:
            continue

        candidate = DBSCAN(
            eps=float(eps),
            min_samples=dbscan_min_samples
        )

        labels = (
            candidate.fit_predict(
                X_scaled
            )
        )

        non_noise = labels != -1

        cluster_labels = set(
            labels[non_noise]
        )

        if len(cluster_labels) < 2:
            continue

        if non_noise.sum() < 3:
            continue

        score = silhouette_score(
            X_scaled[non_noise],
            labels[non_noise]
        )

        if score > best_dbscan_score:

            best_dbscan_score = score
            best_dbscan = candidate
            best_eps = float(eps)

    # If no valid DBSCAN model is found,
    # DBSCAN simply receives no competition score.
    dbscan_labels = None

    if best_dbscan is not None:

        dbscan_labels = (
            best_dbscan.fit_predict(
                X_scaled
            )
        )

    # ========================================================
    # RESULTS TABLE
    # ========================================================

    result = data.copy()

    result["KMeans_Cluster"] = (
        kmeans_labels
    )

    result[
        "Hierarchical_Cluster"
    ] = hierarchical_labels

    if dbscan_labels is not None:

        result[
            "DBSCAN_Cluster"
        ] = dbscan_labels

    # ========================================================
    # AUTO-BEST UNSUPERVISED MODEL
    # ========================================================

    competition = [
        {
            "Algorithm":
                "K-Means",
            "Silhouette":
                kmeans_score
        },
        {
            "Algorithm":
                "Hierarchical Clustering",
            "Silhouette":
                hierarchical_score
        }
    ]

    if (
        best_dbscan is not None
        and best_dbscan_score >= 0
    ):

        competition.append(
            {
                "Algorithm":
                    "DBSCAN",
                "Silhouette":
                    best_dbscan_score
            }
        )

    competition_df = pd.DataFrame(
        competition
    )

    best_unsupervised_row = (
        competition_df
        .sort_values(
            by="Silhouette",
            ascending=False
        )
        .iloc[0]
    )

    best_algorithm = (
        best_unsupervised_row[
            "Algorithm"
        ]
    )

    best_score = float(
        best_unsupervised_row[
            "Silhouette"
        ]
    )

    # ========================================================
    # NOISE
    # ========================================================

    if dbscan_labels is not None:

        noise = result[
            result[
                "DBSCAN_Cluster"
            ] == -1
        ].copy()

    else:

        noise = pd.DataFrame()

    # ========================================================
    # NEW DATA - K-MEANS
    # ========================================================

    new_prediction = None

    if new_data is not None:

        new_df = prepare_new_features(
            new_data,
            feature_cols
        )

        new_scaled = (
            scaler.transform(
                new_df
            )
        )

        new_prediction = (
            kmeans.predict(
                new_scaled
            )
        )

    # ========================================================
    # DISPLAY
    # ========================================================

    print("\n" + "=" * 60)
    print("UNSUPERVISED MODEL COMPETITION")
    print("=" * 60)

    print(
        competition_df
        .to_string(index=False)
    )

    print(
        "\nAUTO-BEST UNSUPERVISED MODEL:",
        best_algorithm
    )

    print(
        "WINNING SILHOUETTE SCORE:",
        round(best_score, 4)
    )

    print("\nK-Means Cluster Centers:")
    print(centers_df)

    if best_dbscan is not None:

        print(
            "\nDBSCAN eps:",
            round(best_eps, 4)
        )

        print(
            "DBSCAN min_samples:",
            dbscan_min_samples
        )

    # ========================================================
    # RETURN
    # ========================================================

    return {
        "Task": "Unsupervised",
        "Algorithm": best_algorithm,
        "Best_Score": best_score,
        "Score_Metric":
            "Silhouette Score",
        "Competition":
            competition_df,
        "Results": result,
        "Features": feature_cols,
        "Scaler": scaler,
        "KMeans_Model": kmeans,
        "KMeans_Centers":
            centers_df,
        "KMeans_Silhouette":
            kmeans_score,
        "Selected_K":
            best_k,
        "WCSS":
            wcss,
        "KMeans_Silhouette_Scores":
            kmeans_scores,
        "Hierarchical_Model":
            hierarchical,
        "Hierarchical_Silhouette":
            hierarchical_score,
        "DBSCAN_Model":
            best_dbscan,
        "DBSCAN_Silhouette":
            (
                best_dbscan_score
                if best_dbscan is not None
                else None
            ),
        "DBSCAN_eps":
            best_eps,
        "DBSCAN_min_samples":
            dbscan_min_samples,
        "DBSCAN_Noise":
            noise,
        "New_Prediction":
            new_prediction
    }


# ============================================================
# 7. Q-LEARNING
# ============================================================


def run_reinforcement(
    df,
    alpha=0.5,
    gamma=0.9,
    epsilon=0.1,
    episodes=100,
    random_state=42
):

    print("\n" + "=" * 60)
    print("REINFORCEMENT LEARNING - Q-LEARNING")
    print("=" * 60)

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:

        raise ValueError(
            "Dataset is empty."
        )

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
            "Q-Learning requires: "
            + str(required_columns)
            + "\nMissing: "
            + str(missing_columns)
        )

    data = df[
        required_columns
    ].copy()

    if data.empty:

        raise ValueError(
            "No RL transition records available."
        )

    # --------------------------------------------------------
    # REWARD VALIDATION
    # --------------------------------------------------------

    data["reward"] = pd.to_numeric(
        data["reward"],
        errors="coerce"
    )

    if data["reward"].isna().any():

        raise ValueError(
            "Reward column contains invalid values."
        )

    # --------------------------------------------------------
    # PARAMETER VALIDATION
    # --------------------------------------------------------

    alpha = float(alpha)
    gamma = float(gamma)
    epsilon = float(epsilon)
    episodes = int(episodes)

    if not 0 <= alpha <= 1:

        raise ValueError(
            "alpha must be between 0 and 1."
        )

    if not 0 <= gamma <= 1:

        raise ValueError(
            "gamma must be between 0 and 1."
        )

    if not 0 <= epsilon <= 1:

        raise ValueError(
            "epsilon must be between 0 and 1."
        )

    if episodes <= 0:

        raise ValueError(
            "episodes must be greater than 0."
        )

    # --------------------------------------------------------
    # RANDOM SEED
    # --------------------------------------------------------

    np.random.seed(
        random_state
    )

    # --------------------------------------------------------
    # IDENTIFY STATES / ACTIONS
    # --------------------------------------------------------

    states = pd.unique(
        pd.concat(
            [
                data["state"],
                data["next_state"]
            ],
            ignore_index=True
        )
    )

    actions = pd.unique(
        data["action"]
    )

    if len(states) == 0:

        raise ValueError(
            "No states found."
        )

    if len(actions) == 0:

        raise ValueError(
            "No actions found."
        )

    state_to_index = {
        state: index
        for index, state
        in enumerate(states)
    }

    action_to_index = {
        action: index
        for index, action
        in enumerate(actions)
    }

    # --------------------------------------------------------
    # Q-TABLE
    # --------------------------------------------------------

    Q = np.zeros(
        (
            len(states),
            len(actions)
        )
    )

    # --------------------------------------------------------
    # AVAILABLE ACTIONS
    # --------------------------------------------------------

    available_actions = {}

    for state in states:

        actions_for_state = (
            data.loc[
                data["state"] == state,
                "action"
            ]
            .drop_duplicates()
            .tolist()
        )

        available_actions[
            state
        ] = actions_for_state

    # --------------------------------------------------------
    # Q-LEARNING
    # --------------------------------------------------------

    for episode in range(
        episodes
    ):

        # Start from the first known state.
        state = states[0]

        for step in range(
            len(data)
        ):

            state_index = (
                state_to_index[
                    state
                ]
            )

            possible_actions = (
                available_actions.get(
                    state,
                    []
                )
            )

            if not possible_actions:

                break

            # Exploration
            if (
                np.random.random()
                < epsilon
            ):

                action = np.random.choice(
                    possible_actions
                )

            # Exploitation
            else:

                action = max(
                    possible_actions,
                    key=lambda a:
                    Q[
                        state_index,
                        action_to_index[a]
                    ]
                )

            action_index = (
                action_to_index[
                    action
                ]
            )

            # ------------------------------------------------
            # FIND OBSERVED TRANSITION
            # ------------------------------------------------

            transitions = data[
                (data["state"] == state)
                &
                (data["action"] == action)
            ]

            if transitions.empty:

                break

            transition = (
                transitions.sample(
                    n=1
                ).iloc[0]
            )

            next_state = (
                transition["next_state"]
            )

            reward = float(
                transition["reward"]
            )

            next_state_index = (
                state_to_index[
                    next_state
                ]
            )

            # ------------------------------------------------
            # Q-LEARNING UPDATE
            # ------------------------------------------------

            best_future_q = np.max(
                Q[next_state_index]
            )

            Q[
                state_index,
                action_index
            ] = (
                Q[
                    state_index,
                    action_index
                ]
                + alpha
                * (
                    reward
                    + gamma
                    * best_future_q
                    - Q[
                        state_index,
                        action_index
                    ]
                )
            )

            state = next_state

    # --------------------------------------------------------
    # Q-TABLE
    # --------------------------------------------------------

    q_table = pd.DataFrame(
        Q,
        index=states,
        columns=actions
    )

    q_table.index.name = "State"

    # --------------------------------------------------------
    # LEARNED POLICY
    # --------------------------------------------------------

    policy = []

    for state in states:

        state_index = (
            state_to_index[
                state
            ]
        )

        possible_actions = (
            available_actions.get(
                state,
                []
            )
        )

        if not possible_actions:

            continue

        best_action = max(
            possible_actions,
            key=lambda a:
            Q[
                state_index,
                action_to_index[a]
            ]
        )

        best_q_value = (
            Q[
                state_index,
                action_to_index[
                    best_action
                ]
            ]
        )

        policy.append(
            {
                "State": state,
                "Best Action":
                    best_action,
                "Q-Value":
                    best_q_value
            }
        )

    policy = pd.DataFrame(
        policy
    )

    # --------------------------------------------------------
    # ADD LEARNED ACTION
    # --------------------------------------------------------

    result = data.copy()

    if not policy.empty:

        policy_map = dict(
            zip(
                policy["State"],
                policy["Best Action"]
            )
        )

        result[
            "Learned_Best_Action"
        ] = result[
            "state"
        ].map(
            policy_map
        )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL Q-TABLE")
    print("=" * 60)

    print(q_table)

    print("\n" + "=" * 60)
    print("LEARNED POLICY")
    print("=" * 60)

    if policy.empty:

        print(
            "No policy could be generated."
        )

    else:

        print(
            policy.to_string(
                index=False
            )
        )

    # --------------------------------------------------------
    # RETURN
    # --------------------------------------------------------

    return {
        "Task":
            "Reinforcement",
        "Algorithm":
            "Q-Learning",
        "Q_Table":
            q_table,
        "Policy":
            policy,
        "Results":
            result,
        "States":
            states,
        "Actions":
            actions,
        "State_to_Index":
            state_to_index,
        "Action_to_Index":
            action_to_index,
        "Alpha":
            alpha,
        "Gamma":
            gamma,
        "Epsilon":
            epsilon,
        "Episodes":
            episodes
    }


# ============================================================
# 8. SUPERVISED AUTO-BEST ENGINE
# ============================================================


def run_supervised_auto_best(
    df,
    target_col,
    problem_type="auto",
    random_state=42,
    new_data=None
):

    if problem_type == "auto":

        problem_type = detect_problem_type(
            df,
            target_col
        )

    problem_type = (
        str(problem_type)
        .strip()
        .lower()
    )

    if problem_type not in [
        "classification",
        "regression"
    ]:

        raise ValueError(
            "problem_type must be "
            "'auto', 'classification', "
            "or 'regression'."
        )

    print("\n" + "=" * 70)
    print("             AUTO-BEST COMPETITION")
    print("=" * 70)

    print(
        "Detected Problem Type:",
        problem_type.upper()
    )

    # ========================================================
    # REGRESSION
    # ========================================================

    if problem_type == "regression":

        result = run_linear_regression(
            df,
            target_col,
            random_state=random_state,
            new_data=new_data
        )

        print("\n" + "=" * 70)
        print("AUTO-BEST WINNER")
        print("=" * 70)

        print(
            "Algorithm : Linear Regression"
        )

        print(
            "R2 Score  :",
            round(
                result["R2_Score"],
                4
            )
        )

        result["Auto_Best"] = True
        result["Winner"] = (
            "Linear Regression"
        )

        return result

    # ========================================================
    # CLASSIFICATION
    # ========================================================

    results = []

    print(
        "\n[SYSTEM] Classification competition started."
    )

    # --------------------------------------------------------
    # LOGISTIC REGRESSION
    # --------------------------------------------------------

    try:

        logistic_result = (
            run_logistic_regression(
                df,
                target_col,
                random_state=random_state,
                new_data=new_data
            )
        )

        results.append(
            logistic_result
        )

    except Exception as e:

        print(
            "\n[WARNING] Logistic Regression "
            "could not run:"
        )

        print(e)

    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    try:

        rf_result = run_random_forest(
            df,
            target_col,
            random_state=random_state,
            new_data=new_data
        )

        results.append(
            rf_result
        )

    except Exception as e:

        print(
            "\n[WARNING] Random Forest "
            "could not run:"
        )

        print(e)

    # --------------------------------------------------------
    # KNN
    # --------------------------------------------------------

    try:

        knn_result = run_knn(
            df,
            target_col,
            random_state=random_state,
            new_data=new_data
        )

        results.append(
            knn_result
        )

    except Exception as e:

        print(
            "\n[WARNING] KNN could not run:"
        )

        print(e)

    # --------------------------------------------------------
    # NAIVE BAYES
    # --------------------------------------------------------

    try:

        nb_result = run_naive_bayes(
            df,
            target_col,
            random_state=random_state,
            new_data=new_data
        )

        results.append(
            nb_result
        )

    except Exception as e:

        print(
            "\n[WARNING] Naive Bayes "
            "could not run:"
        )

        print(e)

    # --------------------------------------------------------
    # CHECK RESULTS
    # --------------------------------------------------------

    if not results:

        raise RuntimeError(
            "None of the classification "
            "algorithms could be executed."
        )

    # --------------------------------------------------------
    # COMPETITION TABLE
    # --------------------------------------------------------

    competition_rows = []

    for result in results:

        competition_rows.append(
            {
                "Algorithm":
                    result["Algorithm"],
                "Accuracy":
                    result["Accuracy"],
                "F1_Score":
                    result["F1_Score"]
            }
        )

    competition_df = pd.DataFrame(
        competition_rows
    )

    # Sort by Accuracy first,
    # F1 score is used as a tie-breaker.
    competition_df = (
        competition_df
        .sort_values(
            by=[
                "Accuracy",
                "F1_Score"
            ],
            ascending=[
                False,
                False
            ]
        )
        .reset_index(
            drop=True
        )
    )

    winner_name = (
        competition_df.iloc[0][
            "Algorithm"
        ]
    )

    winner_result = None

    for result in results:

        if (
            result["Algorithm"]
            == winner_name
        ):

            winner_result = result
            break

    # --------------------------------------------------------
    # FINAL COMPETITION REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("CLASSIFICATION COMPETITION RESULTS")
    print("=" * 70)

    print(
        competition_df.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("AUTO-BEST WINNER")
    print("=" * 70)

    print(
        "Algorithm :",
        winner_result["Algorithm"]
    )

    print(
        "Accuracy  :",
        round(
            winner_result["Accuracy"],
            4
        )
    )

    print(
        "F1 Score  :",
        round(
            winner_result["F1_Score"],
            4
        )
    )

    winner_result[
        "Auto_Best"
    ] = True

    winner_result[
        "Winner"
    ] = winner_result[
        "Algorithm"
    ]

    winner_result[
        "Competition"
    ] = competition_df

    winner_result[
        "All_Results"
    ] = results

    return winner_result


# ============================================================
# 9. MASTER AI ROUTER
# ============================================================


def run_engine(
    df,
    task_type="supervised",
    target_col=None,
    algo_selection="Auto-Best",
    problem_type="auto",
    new_data=None,
    random_state=42
):
    """
    Master AI Router.

    task_type:
        supervised
        unsupervised
        reinforcement

    algo_selection:
        Auto-Best
        Linear Regression
        Logistic Regression
        Naive Bayes
        Random Forest
        KNN

    problem_type:
        auto
        classification
        regression
    """

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "Master AI Router requires "
            "a Pandas DataFrame."
        )

    if df.empty:

        raise ValueError(
            "Dataset is empty."
        )

    task_type = (
        str(task_type)
        .strip()
        .lower()
    )

    algo_selection = (
        str(algo_selection)
        .strip()
    )

    # ========================================================
    # HEADER
    # ========================================================

    print("\n" + "=" * 70)
    print("                 MASTER AI ROUTER")
    print("=" * 70)

    print(
        "Learning Mode:",
        task_type.upper()
    )

    print(
        "Algorithm:",
        algo_selection
    )

    # ========================================================
    # SUPERVISED
    # ========================================================

    if task_type == "supervised":

        detected_target = detect_target_column(
            df,
            target_col
        )

        if detected_target is None:

            raise ValueError(
                "No target column could be detected.\n"
                "Please provide target_col explicitly."
            )

        print(
            "\nTarget Column:",
            detected_target
        )

        # ----------------------------------------------------
        # AUTO-BEST
        # ----------------------------------------------------

        if algo_selection.lower() == "auto-best":
            result = run_supervised_auto_best(
                df,
                detected_target,
                problem_type=problem_type,
                random_state=random_state,
                new_data=new_data
            )

        # ----------------------------------------------------
        # MANUAL ALGORITHM
        # ----------------------------------------------------

        elif algo_selection == "Linear Regression":
            result = run_linear_regression(
                df,
                detected_target,
                random_state=random_state,
                new_data=new_data
            )

        elif algo_selection == "Logistic Regression":
            result = run_logistic_regression(
                df,
                detected_target,
                random_state=random_state,
                new_data=new_data
            )

        elif algo_selection == "Naive Bayes":
            result = run_naive_bayes(
                df,
                detected_target,
                random_state=random_state,
                new_data=new_data
            )

        elif algo_selection == "Random Forest":
            result = run_random_forest(
                df,
                detected_target,
                random_state=random_state,
                new_data=new_data
            )

        elif algo_selection == "KNN":
            result = run_knn(
                df,
                detected_target,
                random_state=random_state,
                new_data=new_data
            )

        else:
            raise ValueError(
                f"Algorithm '{algo_selection}' "
                "is not recognized."
            )

        # Store the original training features
        # for the Prediction Interface.
        if "Features" in result:
            result["Training_Data"] = (
                df[result["Features"]].copy()
            )

        return result
    # ========================================================
    # UNSUPERVISED
    # ========================================================

    if task_type == "unsupervised":

        result = run_unsupervised(
            df,
            new_data=new_data
        )

        # Store the original training features
        # for Hierarchical and DBSCAN prediction.
        if "Features" in result:
            result["Training_Data"] = (
                df[result["Features"]].copy()
            )

        return result
    # ========================================================
    # REINFORCEMENT
    # ========================================================

    if task_type == "reinforcement":

        return run_reinforcement(
            df
        )

    # ========================================================
    # INVALID TASK
    # ========================================================

    raise ValueError(
        "Invalid task type. Use "
        "'supervised', 'unsupervised', "
        "or 'reinforcement'."
    )


# ============================================================
# 10. INTERACTIVE MAIN SYSTEM
# ============================================================


def select_learning_mode():
    """Displays the three ML learning modes."""

    print("\n" + "=" * 60)
    print("          SELECT MACHINE LEARNING MODE")
    print("=" * 60)

    print("[1] Supervised Learning")
    print("[2] Unsupervised Learning")
    print("[3] Reinforcement Learning")

    while True:

        choice = input(
            "\nEnter choice (1-3): "
        ).strip()

        if choice == "1":
            return "supervised"

        if choice == "2":
            return "unsupervised"

        if choice == "3":
            return "reinforcement"

        print(
            "[WARNING] Invalid choice."
        )


def select_supervised_algorithm():
    """Displays supervised algorithm choices."""

    print("\n" + "=" * 60)
    print("        SELECT SUPERVISED ALGORITHM")
    print("=" * 60)

    print("[1] Auto-Best")
    print("[2] Linear Regression")
    print("[3] Logistic Regression")
    print("[4] Naive Bayes")
    print("[5] Random Forest")
    print("[6] KNN")

    while True:

        choice = input(
            "\nEnter choice (1-6): "
        ).strip()

        if choice == "1":
            return "Auto-Best"

        if choice == "2":
            return "Linear Regression"

        if choice == "3":
            return "Logistic Regression"

        if choice == "4":
            return "Naive Bayes"

        if choice == "5":
            return "Random Forest"

        if choice == "6":
            return "KNN"

        print(
            "[WARNING] Invalid choice."
        )


def main():
    """
    Complete system execution:

    Data Cleaner
        TO
    Master AI Router
        TO
    ML algorithm
    """

    print("\n")
    print("=" * 70)
    print("         AUTO-ML ENGINE & DYNAMIC ETL PIPELINE")
    print("                  MASTER AI SYSTEM")
    print("=" * 70)

    # ========================================================
    # STEP 0: DATASET SELECTION — MODULE 1
    # ========================================================

    print("\n" + "=" * 70)
    print("              STARTING MODULE 1")
    print("=" * 70)

    data_manager.run_data_manager()

    # ========================================================
    # STEP 1: SELECT LEARNING MODE
    # ========================================================

    task_type = select_learning_mode()

    # ========================================================
    # STEP 2: TARGET INFORMATION
    # ========================================================

    target_col = None

    if task_type == "supervised":

        print("\n" + "=" * 60)
        print("            TARGET COLUMN")
        print("=" * 60)

        print(
            "Enter a target column name."
        )

        print(
            "Press ENTER to let the system "
            "detect it automatically."
        )

        user_target = input(
            "\nTarget column: "
        ).strip()

        if user_target:
            target_col = user_target

    # ========================================================
    # STEP 3: DATA CLEANING
    # ========================================================

    print("\n" + "=" * 70)
    print("              STARTING MODULE 2")
    print("=" * 70)

    cleaned_results = (
        data_cleaner.read_and_clean_data(
            task_type=task_type,
            target_col=target_col
        )
    )

    clean_data = (
        cleaned_results[
            "Cleaned_Data"
        ]
    )

    detected_target = (
        cleaned_results[
            "Target"
        ]
    )

    # ========================================================
    # STEP 4: SUPERVISED ALGORITHM SELECTION
    # ========================================================

    algorithm = "Auto-Best"

    if task_type == "supervised":

        algorithm = (
            select_supervised_algorithm()
        )

    # ========================================================
    # STEP 5: MASTER AI ROUTER
    # ========================================================

    print("\n" + "=" * 70)
    print("              STARTING MODULE 3")
    print("=" * 70)

    result = run_engine(
        clean_data,
        task_type=task_type,
        target_col=detected_target,
        algo_selection=algorithm
    )
    # ========================================================
    # STEP 5A: NEW DATA PREDICTION INTERFACE
    # ========================================================

    run_prediction_interface(
        result,
        result.get(
            "Algorithm",
            algorithm
        )
    )

    # ========================================================
    # STEP 6: FINAL SYSTEM SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("               FINAL SYSTEM RESULT")
    print("=" * 70)

    if task_type == "supervised":

        print(
            "Learning Type : Supervised"
        )

        print(
            "Target        :",
            detected_target
        )

        print(
            "Winner        :",
            result.get(
                "Winner",
                result.get(
                    "Algorithm",
                    algorithm
                )
            )
        )

        if (
            "Accuracy"
            in result
        ):

            print(
                "Accuracy      :",
                round(
                    result[
                        "Accuracy"
                    ],
                    4
                )
            )

        if (
            "R2_Score"
            in result
        ):

            print(
                "R2 Score      :",
                round(
                    result[
                        "R2_Score"
                    ],
                    4
                )
            )

    elif task_type == "unsupervised":

        print(
            "Learning Type : Unsupervised"
        )

        print(
            "Winner        :",
            result[
                "Algorithm"
            ]
        )

        print(
            "Silhouette    :",
            round(
                result[
                    "Best_Score"
                ],
                4
            )
        )

    else:

        print(
            "Learning Type : Reinforcement"
        )

        print(
            "Algorithm     : Q-Learning"
        )

    print("\n" + "=" * 70)
    print("              MASTER AI SYSTEM COMPLETED")
    print("=" * 70)


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as e:

        print("\n" + "=" * 70)
        print("                    SYSTEM ERROR")
        print("=" * 70)

        print(
            "[ERROR]",
            e
        )

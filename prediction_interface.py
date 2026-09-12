# ================================================================
# PREDICTION INTERFACE
# ================================================================
# Purpose:
#   Take NEW / UNSEEN data from the user and generate predictions
#   using models already trained by Master AI Router.
#
# Supported:
#   SUPERVISED:
#       1. Linear Regression
#       2. Logistic Regression
#       3. Naive Bayes
#       4. Random Forest
#       5. KNN
#
#   UNSUPERVISED:
#       6. K-Means
#       7. Hierarchical / Agglomerative Clustering
#       8. DBSCAN
#
#   REINFORCEMENT LEARNING:
#       9. Q-Learning
#
# IMPORTANT:
#   This module DOES NOT retrain models.
#   It reuses models, encoders and scalers produced by
#   Master AI Router.
# ================================================================


import numpy as np
import pandas as pd


# ================================================================
# 1. GENERAL INPUT HELPERS
# ================================================================

def _is_numeric_series(series):
    """
    Check whether a pandas Series is numeric.
    """
    return pd.api.types.is_numeric_dtype(series)


def _convert_value(value, column_name, training_data=None):
    """
    Convert user-entered value into an appropriate Python value.

    If the training data is available, its column dtype is used
    to decide whether the value should be numeric or categorical.
    """

    value = value.strip()

    if training_data is not None and column_name in training_data.columns:

        series = training_data[column_name]

        if _is_numeric_series(series):
            try:
                return float(value)
            except ValueError:
                raise ValueError(
                    f"'{column_name}' requires a numeric value."
                )

    # Try numeric conversion if possible.
    try:
        return float(value)
    except ValueError:
        return value


def _ask_for_one_row(feature_names, training_data=None):
    """
    Ask the user to enter one complete new observation.
    """

    print("\n" + "=" * 65)
    print("ENTER NEW DATA")
    print("=" * 65)

    new_row = {}

    for feature in feature_names:

        while True:

            try:
                value = input(f"Enter value for '{feature}': ")

                if value.strip() == "":
                    print("Value cannot be empty. Try again.")
                    continue

                new_row[feature] = _convert_value(
                    value,
                    feature,
                    training_data
                )

                break

            except ValueError as error:
                print(f"Error: {error}")

    return pd.DataFrame([new_row], columns=feature_names)


def _ask_for_multiple_rows(feature_names, training_data=None):
    """
    Ask the user whether one or multiple observations are required.
    """

    while True:

        choice = input(
            "\nDo you want to predict one row or multiple rows?\n"
            "1. One row\n"
            "2. Multiple rows\n"
            "Enter choice: "
        ).strip()

        if choice == "1":

            return _ask_for_one_row(
                feature_names,
                training_data
            )

        elif choice == "2":

            while True:

                try:
                    count = int(
                        input("How many rows do you want to enter? ")
                    )

                    if count <= 0:
                        print("Enter a positive number.")
                        continue

                    break

                except ValueError:
                    print("Please enter a valid integer.")

            rows = []

            for i in range(count):

                print("\n" + "-" * 65)
                print(f"ENTER DATA FOR ROW {i + 1}")
                print("-" * 65)

                row = {}

                for feature in feature_names:

                    while True:

                        try:
                            value = input(
                                f"Enter value for '{feature}': "
                            )

                            if value.strip() == "":
                                print(
                                    "Value cannot be empty. Try again."
                                )
                                continue

                            row[feature] = _convert_value(
                                value,
                                feature,
                                training_data
                            )

                            break

                        except ValueError as error:
                            print(f"Error: {error}")

                rows.append(row)

            return pd.DataFrame(
                rows,
                columns=feature_names
            )

        else:
            print("Invalid choice. Enter 1 or 2.")


# ================================================================
# 2. FEATURE ENCODING
# ================================================================

def _apply_feature_encoders(
    new_data,
    feature_encoders
):
    """
    Apply the SAME feature encoders used during training.

    For unseen categorical values:
        - Do not crash.
        - Encode them as -1.

    This allows the Prediction Interface to accept
    genuinely new data while keeping the original
    trained encoder unchanged.
    """

    encoded_data = new_data.copy()

    if not feature_encoders:
        return encoded_data

    for column, encoder in feature_encoders.items():

        if column not in encoded_data.columns:
            continue

        values = encoded_data[column].astype(str)

        known_classes = set(
            str(value)
            for value in encoder.classes_
        )

        encoded_values = []

        for value in values:

            if value in known_classes:

                # Use the original trained encoder
                encoded_value = encoder.transform(
                    [value]
                )[0]

            else:

                # NEW / unseen category
                # Keep the model running instead
                # of producing a prediction error.
                encoded_value = -1

            encoded_values.append(encoded_value)

        encoded_data[column] = encoded_values

    return encoded_data
# ================================================================
# 3. TARGET DECODING
# ================================================================

def _decode_target(predictions, target_encoder=None):
    """
    Convert encoded target predictions back to original labels.
    """

    predictions = np.asarray(predictions)

    if target_encoder is None:
        return predictions

    try:
        return target_encoder.inverse_transform(
            predictions.astype(int)
        )

    except Exception:
        return predictions


# ================================================================
# 4. LINEAR REGRESSION
# ================================================================

def predict_linear_regression(result):
    """
    Generate predictions using an already-trained
    Linear Regression model.
    """

    print("\n" + "=" * 65)
    print("LINEAR REGRESSION — NEW DATA PREDICTION")
    print("=" * 65)

    model = result.get("Model")
    feature_names = result.get("Features")

    if model is None:
        raise ValueError("Linear Regression model not found.")

    if not feature_names:
        raise ValueError("Linear Regression feature list not found.")

    training_data = result.get("Training_Data")

    new_data = _ask_for_multiple_rows(
        feature_names,
        training_data
    )

    predictions = model.predict(new_data)

    print("\n" + "=" * 65)
    print("PREDICTION RESULT")
    print("=" * 65)

    for i, prediction in enumerate(predictions, start=1):
        print(
            f"Row {i} → Predicted Value: "
            f"{prediction:.6f}"
        )

    return predictions


# ================================================================
# 5. LOGISTIC REGRESSION
# ================================================================

def predict_logistic_regression(result):
    """
    Generate classification predictions using an already-trained
    Logistic Regression model.
    """

    print("\n" + "=" * 65)
    print("LOGISTIC REGRESSION — NEW DATA PREDICTION")
    print("=" * 65)

    model = result.get("Model")
    feature_names = result.get("Features")
    feature_encoders = result.get("Feature_Encoders")
    target_encoder = result.get("Target_Encoder")

    if model is None:
        raise ValueError("Logistic Regression model not found.")

    if not feature_names:
        raise ValueError("Feature list not found.")

    training_data = result.get("Training_Data")

    new_data = _ask_for_multiple_rows(
        feature_names,
        training_data
    )

    encoded_data = _apply_feature_encoders(
        new_data,
        feature_encoders
    )

    predictions = model.predict(encoded_data)

    decoded_predictions = _decode_target(
        predictions,
        target_encoder
    )

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(
            encoded_data
        )

    print("\n" + "=" * 65)
    print("PREDICTION RESULT")
    print("=" * 65)

    for i, prediction in enumerate(
        decoded_predictions,
        start=1
    ):

        print(
            f"Row {i} → Predicted Class: {prediction}"
        )

        if probabilities is not None:

            probability = np.max(
                probabilities[i - 1]
            )

            print(
                f"         Confidence: "
                f"{probability * 100:.2f}%"
            )

    return {
        "Predictions": decoded_predictions,
        "Probabilities": probabilities
    }


# ================================================================
# 6. NAIVE BAYES
# ================================================================

def predict_naive_bayes(result):
    """
    Generate predictions using an already-trained
    Naive Bayes model.
    """

    print("\n" + "=" * 65)
    print("NAIVE BAYES — NEW DATA PREDICTION")
    print("=" * 65)

    model = result.get("Model")
    feature_names = result.get("Features")
    feature_encoders = result.get("Feature_Encoders")
    target_encoder = result.get("Target_Encoder")

    if model is None:
        raise ValueError("Naive Bayes model not found.")

    if not feature_names:
        raise ValueError("Feature list not found.")

    training_data = result.get("Training_Data")

    new_data = _ask_for_multiple_rows(
        feature_names,
        training_data
    )

    encoded_data = _apply_feature_encoders(
        new_data,
        feature_encoders
    )

    predictions = model.predict(encoded_data)

    decoded_predictions = _decode_target(
        predictions,
        target_encoder
    )

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(
            encoded_data
        )

    print("\n" + "=" * 65)
    print("PREDICTION RESULT")
    print("=" * 65)

    for i, prediction in enumerate(
        decoded_predictions,
        start=1
    ):

        print(
            f"Row {i} → Predicted Class: {prediction}"
        )

        if probabilities is not None:

            confidence = np.max(
                probabilities[i - 1]
            )

            print(
                f"         Confidence: "
                f"{confidence * 100:.2f}%"
            )

    return {
        "Predictions": decoded_predictions,
        "Probabilities": probabilities
    }


# ================================================================
# 7. RANDOM FOREST
# ================================================================

def predict_random_forest(result):
    """
    Generate predictions using an already-trained
    Random Forest model.
    """

    print("\n" + "=" * 65)
    print("RANDOM FOREST — NEW DATA PREDICTION")
    print("=" * 65)

    model = result.get("Model")
    feature_names = result.get("Features")
    feature_encoders = result.get("Feature_Encoders")
    target_encoder = result.get("Target_Encoder")

    if model is None:
        raise ValueError("Random Forest model not found.")

    if not feature_names:
        raise ValueError("Feature list not found.")

    training_data = result.get("Training_Data")

    new_data = _ask_for_multiple_rows(
        feature_names,
        training_data
    )

    encoded_data = _apply_feature_encoders(
        new_data,
        feature_encoders
    )

    predictions = model.predict(encoded_data)

    decoded_predictions = _decode_target(
        predictions,
        target_encoder
    )

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(
            encoded_data
        )

    print("\n" + "=" * 65)
    print("PREDICTION RESULT")
    print("=" * 65)

    for i, prediction in enumerate(
        decoded_predictions,
        start=1
    ):

        print(
            f"Row {i} → Predicted Class: {prediction}"
        )

        if probabilities is not None:

            confidence = np.max(
                probabilities[i - 1]
            )

            print(
                f"         Confidence: "
                f"{confidence * 100:.2f}%"
            )

    return {
        "Predictions": decoded_predictions,
        "Probabilities": probabilities
    }


# ================================================================
# 8. KNN
# ================================================================

def predict_knn(result):
    """
    Generate predictions using an already-trained KNN model.

    IMPORTANT:
        The SAME StandardScaler used during training is reused.
    """

    print("\n" + "=" * 65)
    print("KNN — NEW DATA PREDICTION")
    print("=" * 65)

    model = result.get("Model")
    scaler = result.get("Scaler")
    feature_names = result.get("Features")
    feature_encoders = result.get("Feature_Encoders")
    target_encoder = result.get("Target_Encoder")

    if model is None:
        raise ValueError("KNN model not found.")

    if scaler is None:
        raise ValueError("KNN scaler not found.")

    if not feature_names:
        raise ValueError("KNN feature list not found.")

    training_data = result.get("Training_Data")

    new_data = _ask_for_multiple_rows(
        feature_names,
        training_data
    )

    encoded_data = _apply_feature_encoders(
        new_data,
        feature_encoders
    )

    scaled_data = scaler.transform(
        encoded_data
    )

    predictions = model.predict(
        scaled_data
    )

    decoded_predictions = _decode_target(
        predictions,
        target_encoder
    )

    print("\n" + "=" * 65)
    print("PREDICTION RESULT")
    print("=" * 65)

    for i, prediction in enumerate(
        decoded_predictions,
        start=1
    ):

        print(
            f"Row {i} → Predicted Class: {prediction}"
        )

    return decoded_predictions


# ================================================================
# 9. K-MEANS
# ================================================================

def predict_kmeans(result):
    """
    Generate cluster assignments for new data using K-Means.

    K-Means has a native predict() method.
    """

    print("\n" + "=" * 65)
    print("K-MEANS — NEW DATA CLUSTER PREDICTION")
    print("=" * 65)

    model = result.get("KMeans_Model")
    scaler = result.get("Scaler")
    feature_names = result.get("Features")

    if model is None:
        raise ValueError("K-Means model not found.")

    if scaler is None:
        raise ValueError("K-Means scaler not found.")

    if not feature_names:
        raise ValueError("K-Means feature list not found.")

    training_data = result.get("Training_Data")

    new_data = _ask_for_multiple_rows(
        feature_names,
        training_data
    )

    scaled_data = scaler.transform(
        new_data
    )

    clusters = model.predict(
        scaled_data
    )

    print("\n" + "=" * 65)
    print("CLUSTER RESULT")
    print("=" * 65)

    for i, cluster in enumerate(
        clusters,
        start=1
    ):

        print(
            f"Row {i} → Cluster: {cluster}"
        )

    return clusters


# ================================================================
# 10. HIERARCHICAL / AGGLOMERATIVE CLUSTERING
# ================================================================

def predict_hierarchical(result):
    """
    Assign new observations to the nearest hierarchical-clustering
    centroid.

    AgglomerativeClustering does NOT provide a native predict()
    method in scikit-learn.

    Therefore this function uses an approximate nearest-centroid
    assignment based on the clusters learned during training.
    """

    print("\n" + "=" * 65)
    print("HIERARCHICAL CLUSTERING — NEW DATA")
    print("=" * 65)

    model = result.get("Hierarchical_Model")
    scaler = result.get("Scaler")
    feature_names = result.get("Features")
    training_data = result.get("Training_Data")

    if model is None:
        raise ValueError(
            "Hierarchical clustering model not found."
        )

    if scaler is None:
        raise ValueError(
            "Scaler not found."
        )

    if not feature_names:
        raise ValueError(
            "Feature list not found."
        )

    if training_data is None:
        raise ValueError(
            "Training data is required for "
            "hierarchical new-data assignment."
        )

    # ------------------------------------------------------------
    # Determine training labels
    # ------------------------------------------------------------

    labels = getattr(
        model,
        "labels_",
        None
    )

    if labels is None:
        raise ValueError(
            "Training cluster labels are not available."
        )

    training_features = training_data[
        feature_names
    ].copy()

    scaled_training = scaler.transform(
        training_features
    )

    # ------------------------------------------------------------
    # Calculate one centroid for every cluster
    # ------------------------------------------------------------

    unique_clusters = np.unique(labels)

    centroids = {}

    for cluster in unique_clusters:

        cluster_points = scaled_training[
            labels == cluster
        ]

        centroids[cluster] = np.mean(
            cluster_points,
            axis=0
        )

    # ------------------------------------------------------------
    # Ask user for new data
    # ------------------------------------------------------------

    new_data = _ask_for_multiple_rows(
        feature_names,
        training_data
    )

    scaled_new_data = scaler.transform(
        new_data
    )

    predictions = []

    for row in scaled_new_data:

        distances = {}

        for cluster, centroid in centroids.items():

            distance = np.linalg.norm(
                row - centroid
            )

            distances[cluster] = distance

        nearest_cluster = min(
            distances,
            key=distances.get
        )

        predictions.append(
            nearest_cluster
        )

    predictions = np.asarray(
        predictions
    )

    print("\n" + "=" * 65)
    print("CLUSTER RESULT")
    print("=" * 65)

    for i, cluster in enumerate(
        predictions,
        start=1
    ):

        print(
            f"Row {i} → Assigned Cluster: {cluster}"
        )

    return predictions


# ================================================================
# 11. DBSCAN
# ================================================================

def predict_dbscan(result):
    """
    Assign new observations to DBSCAN clusters.

    DBSCAN does NOT provide a native predict() method.

    This implementation:
        1. Finds the nearest core sample.
        2. Checks whether it is within eps.
        3. Assigns its cluster.
        4. Otherwise returns -1 (noise).
    """

    print("\n" + "=" * 65)
    print("DBSCAN — NEW DATA CLUSTER ASSIGNMENT")
    print("=" * 65)

    model = result.get("DBSCAN_Model")
    scaler = result.get("Scaler")
    feature_names = result.get("Features")
    training_data = result.get("Training_Data")

    if model is None:
        raise ValueError(
            "DBSCAN model not found."
        )

    if scaler is None:
        raise ValueError(
            "Scaler not found."
        )

    if not feature_names:
        raise ValueError(
            "Feature list not found."
        )

    if training_data is None:
        raise ValueError(
            "Training data is required for DBSCAN "
            "new-data assignment."
        )

    if not hasattr(model, "components_"):
        raise ValueError(
            "DBSCAN core samples are not available."
        )

    core_samples = model.components_

    if len(core_samples) == 0:
        raise ValueError(
            "DBSCAN found no core samples."
        )

    # DBSCAN labels corresponding to core samples.
    core_labels = model.labels_[
        model.core_sample_indices_
    ]

    eps = model.eps

    new_data = _ask_for_multiple_rows(
        feature_names,
        training_data
    )

    scaled_new_data = scaler.transform(
        new_data
    )

    predictions = []

    for row in scaled_new_data:

        distances = np.linalg.norm(
            core_samples - row,
            axis=1
        )

        nearest_index = np.argmin(
            distances
        )

        nearest_distance = distances[
            nearest_index
        ]

        if nearest_distance <= eps:

            cluster = core_labels[
                nearest_index
            ]

        else:

            cluster = -1

        predictions.append(cluster)

    predictions = np.asarray(
        predictions
    )

    print("\n" + "=" * 65)
    print("DBSCAN RESULT")
    print("=" * 65)

    for i, cluster in enumerate(
        predictions,
        start=1
    ):

        if cluster == -1:
            print(
                f"Row {i} → Noise (-1)"
            )
        else:
            print(
                f"Row {i} → Cluster: {cluster}"
            )

    return predictions


# ================================================================
# 12. Q-LEARNING
# ================================================================

def predict_q_learning(result):
    """
    Use an already-trained Q-table to choose the best action
    for a user-provided state.

    Q-Learning prediction is interpreted as:

        STATE → BEST ACTION

    It is NOT a conventional supervised prediction.
    """

    print("\n" + "=" * 65)
    print("Q-LEARNING — BEST ACTION")
    print("=" * 65)

    q_table = result.get("Q_Table")
    state_to_index = result.get("State_to_Index")
    actions = result.get("Actions")

    if q_table is None:
        raise ValueError(
            "Q-table not found."
        )

    if state_to_index is None:
        raise ValueError(
            "State-to-index mapping not found."
        )

    if actions is None:
        raise ValueError(
            "Action list not found."
        )

    print("\nAvailable states:")

    for state in state_to_index.keys():
        print(f"  {state}")

    state_input = input(
        "\nEnter the state for prediction: "
    ).strip()

    # ------------------------------------------------------------
    # Try exact state match first
    # ------------------------------------------------------------

    state = None

    for known_state in state_to_index.keys():

        if str(known_state) == state_input:
            state = known_state
            break

    if state is None:

        print(
            "\nERROR: The entered state was not found "
            "in the trained Q-table."
        )

        print(
            "Please enter one of the available states."
        )

        return None

    state_index = state_to_index[
        state
    ]

    q_values = np.asarray(
    q_table.iloc[state_index].values
    )
    best_action_index = int(
        np.argmax(q_values)
    )

    best_action = actions[
        best_action_index
    ]

    best_q_value = q_values[
        best_action_index
    ]

    print("\n" + "=" * 65)
    print("Q-LEARNING RESULT")
    print("=" * 65)

    print(f"State      : {state}")
    print(f"Best Action: {best_action}")
    print(f"Q-Value    : {best_q_value:.6f}")

    print("\nAll Q-values:")

    for i, action in enumerate(actions):

        print(
            f"  {action} → {q_values[i]:.6f}"
        )

    return {
        "State": state,
        "Best_Action": best_action,
        "Q_Value": best_q_value,
        "All_Q_Values": dict(
            zip(actions, q_values)
        )
    }


# ================================================================
# 13. MAIN PREDICTION DISPATCHER
# ================================================================

def run_prediction_interface(
    result,
    algorithm_name
):
    """
    Main entry point.

    Example:

        run_prediction_interface(
            result,
            "Random Forest"
        )
    """

    if result is None:
        raise ValueError(
            "Model result is empty."
        )

    if not algorithm_name:
        raise ValueError(
            "Algorithm name is required."
        )

    algorithm = algorithm_name.strip().lower()

    try:

        # --------------------------------------------------------
        # SUPERVISED
        # --------------------------------------------------------

        if algorithm in [
            "linear regression",
            "linear_regression",
            "linear"
        ]:

            return predict_linear_regression(
                result
            )

        elif algorithm in [
            "logistic regression",
            "logistic_regression",
            "logistic"
        ]:

            return predict_logistic_regression(
                result
            )

        elif algorithm in [
            "naive bayes",
            "naive_bayes",
            "naivebayes"
        ]:

            return predict_naive_bayes(
                result
            )

        elif algorithm in [
            "random forest",
            "random_forest",
            "randomforest"
        ]:

            return predict_random_forest(
                result
            )

        elif algorithm in [
            "knn",
            "k-nearest neighbors",
            "k nearest neighbors"
        ]:

            return predict_knn(
                result
            )

        # --------------------------------------------------------
        # UNSUPERVISED
        # --------------------------------------------------------

        elif algorithm in [
            "kmeans",
            "k-means",
            "k means"
        ]:

            return predict_kmeans(
                result
            )

        elif algorithm in [
            "hierarchical",
            "hierarchical clustering",
            "agglomerative",
            "agglomerative clustering"
        ]:

            return predict_hierarchical(
                result
            )

        elif algorithm in [
            "dbscan"
        ]:

            return predict_dbscan(
                result
            )

        # --------------------------------------------------------
        # REINFORCEMENT LEARNING
        # --------------------------------------------------------

        elif algorithm in [
            "q-learning",
            "q learning",
            "qlearning"
        ]:

            return predict_q_learning(
                result
            )

        else:

            raise ValueError(
                f"Unsupported algorithm: "
                f"{algorithm_name}"
            )

    except Exception as error:

        print("\n" + "=" * 65)
        print("PREDICTION ERROR")
        print("=" * 65)

        print(f"\n{error}")

        return None


# ================================================================
# 14. INTERACTIVE ALGORITHM MENU
# ================================================================

def prediction_menu(results):
    """
    Interactive menu for selecting a trained model.

    `results` should be a dictionary containing trained
    algorithm results.

    Example:

        results = {
            "Linear Regression": linear_result,
            "Logistic Regression": logistic_result,
            ...
        }
    """

    if not results:
        print(
            "\nNo trained models are available."
        )
        return

    algorithms = list(
        results.keys()
    )

    print("\n" + "=" * 70)
    print("MASTER AI — NEW DATA PREDICTION INTERFACE")
    print("=" * 70)

    for index, algorithm in enumerate(
        algorithms,
        start=1
    ):

        print(
            f"{index}. {algorithm}"
        )

    print(
        f"{len(algorithms) + 1}. Exit"
    )

    while True:

        choice = input(
            "\nSelect algorithm: "
        ).strip()

        try:

            choice = int(choice)

        except ValueError:

            print(
                "Please enter a valid number."
            )
            continue

        if choice == len(algorithms) + 1:

            print(
                "\nPrediction interface closed."
            )
            return

        if choice < 1 or choice > len(algorithms):

            print(
                "Invalid choice."
            )
            continue

        algorithm_name = algorithms[
            choice - 1
        ]

        result = results[
            algorithm_name
        ]

        run_prediction_interface(
            result,
            algorithm_name
        )

        again = input(
            "\nDo you want another prediction? "
            "(yes/no): "
        ).strip().lower()

        if again not in [
            "yes",
            "y"
        ]:

            print(
                "\nPrediction interface closed."
            )
            break


# ================================================================
# 15. OPTIONAL DIRECT TESTING
# ================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("PREDICTION INTERFACE MODULE")
    print("=" * 70)

    print(
        "\nThis module is designed to be imported "
        "and used by your main project."
    )

    print(
        "\nExample:"
    )

    print(
        """
from prediction_interface import run_prediction_interface

run_prediction_interface(
    trained_result,
    "Random Forest"
)
        """
    )

    print(
        "\nNo model was trained automatically."
    )

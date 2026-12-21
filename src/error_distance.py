
from pathlib import Path
import pandas as pd
import numpy as np

#this first funcitn is for the results that were saved in a csv file
#and hold an id_code, true_lable and predicted_label
def error_distance_decomposition(results_csv, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_csv)

    # Calculate distance between true and predicted severity
    df["error_distance"] = abs(
        df["true_label"] - df["predicted_label"]
    )

    # Identify correct and incorrect predictions
    df["correct"] = (
        df["true_label"] == df["predicted_label"]
    )

    total = len(df)
    errors = df[~df["correct"]]

    # Count errors at each distance
    distances = [1, 2, 3, 4]

    summary = []

    for distance in distances:
        count = (errors["error_distance"] == distance).sum()

        summary.append({
            "error_distance": distance,
            "error_count": count,
            "percentage_of_errors": (
                count / len(errors) * 100 if len(errors) else 0
            ),
            "percentage_of_all_samples": count / total * 100
        })

    summary_df = pd.DataFrame(summary)

    # Overall statistics
    mae = df["error_distance"].mean()

    adjacent_rate = (
        (errors["error_distance"] == 1).sum() / len(errors)
        if len(errors) else 0
    )

    large_error_rate = (
        (errors["error_distance"] >= 2).sum() / len(errors)
        if len(errors) else 0
    )

    print("\nERROR DISTANCE DECOMPOSITION")
    print(summary_df.to_string(index=False))

    print("\nOVERALL RESULTS")
    print("Total samples:", total)
    print("Correct predictions:", df["correct"].sum())
    print("Incorrect predictions:", len(errors))
    print("Mean absolute ordinal error:", mae)
    print("Adjacent error rate:", adjacent_rate)
    print("2+ grade error rate:", large_error_rate)

    # Save results
    summary_df.to_csv(
        output_dir / "error_distance_decomposition.csv",
        index=False
    )

    df.to_csv(
        output_dir / "predictions_with_error_distance.csv",
        index=False
    )

    return summary_df


#this function will use files that contain the matrices
import numpy as np

def analyze_confusion_matrix(cm):
    cm = np.array(cm)

    grades = np.arange(cm.shape[0])

    distances = np.abs(
        grades[:, None] - grades[None, :]
    )

    total = cm.sum()
    errors = total - np.trace(cm)

    print("Total samples:", total)
    print("Total errors:", errors)

    for distance in range(1, len(grades)):
        count = cm[distances == distance].sum()

        percentage = (
            count / errors * 100 if errors else 0
        )

        print(
            f"Distance {distance}: "
            f"{count} errors ({percentage:.2f}%)"
        )

    mae = (cm * distances).sum() / total

    print("Mean absolute ordinal error:", mae)


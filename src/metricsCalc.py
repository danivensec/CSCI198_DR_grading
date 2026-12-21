import pandas as pd
import numpy as np

from sklearn.metrics import (
    cohen_kappa_score,
    accuracy_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error
)



#Load Condition A predictions 
#this file only holds the result for condition A 

df = pd.read_csv(
    "/content/drive/MyDrive/dr_grading_colab/outputs/condition_a_validation_predictions_second_run.csv"
)

y_true = df["true_label"]
y_pred = df["predicted_label"]

print("Number of predictions:", len(df))


#QWK
qwk = cohen_kappa_score(
    y_true,
    y_pred,
    weights="quadratic"
)

print("\nQWK:", round(qwk, 4))


#Accuracy
accuracy = accuracy_score(
    y_true,
    y_pred
)

print("Accuracy:", round(accuracy, 4))

condition_a_distance = np.mean(
    np.abs(y_true - y_pred)
)




#Macro F1
macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro"
)

print("Macro F1:", round(macro_f1, 4))


#Confusion matrix

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4]
)

print("\nConfusion Matrix:")
print(cm)


#Random baseline
np.random.seed(42)

n = len(y_true)

random_predictions = np.random.randint(
    0,
    5,
    size=n
)

random_qwk = cohen_kappa_score(
    y_true,
    random_predictions,
    weights="quadratic"
)

random_accuracy = accuracy_score(
    y_true,
    random_predictions
)

random_macro_f1 = f1_score(
    y_true,
    random_predictions,
    average="macro"
)

print("\nRandom Baseline:")
print("QWK:", round(random_qwk, 4))
print("Accuracy:", round(random_accuracy, 4))
print("Macro F1:", round(random_macro_f1, 4))



#Majority-class baseline
majority_class = y_true.value_counts().idxmax()

majority_predictions = np.full(
    n,
    majority_class
)

majority_qwk = cohen_kappa_score(
    y_true,
    majority_predictions,
    weights="quadratic"
)

majority_accuracy = accuracy_score(
    y_true,
    majority_predictions
)

majority_macro_f1 = f1_score(
    y_true,
    majority_predictions,
    average="macro"
)
majority_distance = np.mean(
    np.abs(y_true - majority_predictions)
)

def adjacent_error_rate(y_true, y_pred):
    """
    Calculate the percentage of incorrect predictions
    that are exactly one severity level away from the true class.
    """

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Only look at incorrect predictions
    incorrect = y_true != y_pred

    # Calculate distance between true and predicted class
    distance = np.abs(y_true - y_pred)

    # Adjacent errors have a distance of exactly 1
    adjacent_errors = (distance == 1) & incorrect

    # Total number of incorrect predictions
    total_errors = np.sum(incorrect)

    # Avoid division by zero
    if total_errors == 0:
        return 0.0

    return np.sum(adjacent_errors) / total_errors

adj_rate = adjacent_error_rate(y_true, y_pred)

mae = mean_absolute_error(y_true, y_pred)



print("\nMajority-Class Baseline:")
print("Majority class:", majority_class)
print("QWK:", round(majority_qwk, 4))
print("Accuracy:", round(majority_accuracy, 4))
print("Macro F1:", round(majority_macro_f1, 4))
print("Majority Distance:", round(majority_distance,4))
print("Adjcent Error Rate:", round(adj_rate,4))
print("MAE:", mae)
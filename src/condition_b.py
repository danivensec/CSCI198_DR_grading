from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .feature_extraction import extract_embeddings
from .metrics import evaluate_predictions

def run_condition_b(train_csv, val_csv, image_dir, output_dir, max_iter=2000):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train, y_train, id_train = extract_embeddings(
        train_csv, image_dir, output_dir / "train_embeddings.npz"
    )
    X_val, y_val, id_val = extract_embeddings(
        val_csv, image_dir, output_dir / "val_embeddings.npz"
    )
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=max_iter, class_weight="balanced", multi_class="auto")
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    result = pd.DataFrame({"id_code": id_val, "true_label": y_val, "predicted_label": preds})
    result.to_csv(output_dir / "condition_b_validation_predictions.csv", index=False)
    evaluate_predictions(y_val, preds)
    return clf, result
####
### functions for the conditon b run that will use for split_csv

def load_saved_embeddings(npz_path):
    data = np.load(npz_path)

    X = data["embeddings"]
    y = data["labels"]
    ids = data["id_codes"]

    print(f"Loaded embeddings {X.shape} from {npz_path}")

    return X, y, ids


def run_condition_b_test(train_csv, test_csv, image_dir, output_dir, train_npz,max_iter=2000):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # load  original training embeddings
    X_train, y_train, id_train = load_saved_embeddings(train_npz)

    #  extract new test embeddings
    X_test, y_test, id_test = extract_embeddings(
        test_csv,
        image_dir,
        output_dir / "test_embeddings.npz"
    )

    #create the same classifier used in validation
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=max_iter,class_weight="balanced",multi_class="auto")
    )

    # train using original training embeddings ONLY
    clf.fit(X_train, y_train)

    # generating test predictions
    preds = clf.predict(X_test)

    # save fitted classifier
    import joblib

    joblib.dump(
        clf,
        output_dir / "condition_b_logistic_regression.pkl"
    )

    # save test predictions
    result = pd.DataFrame({
        "id_code": id_test,
        "true_label": y_test,
        "predicted_label": preds
    })

    result.to_csv(
        output_dir / "condition_b_test_predictions.csv",
        index=False
    )

    #evaluate test predictions
    evaluate_predictions(y_test, preds)

    return clf, result
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score,
)


def build_models():
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    }
    return models


def confusion_counts(y_true, y_pred, n_test):
    """Return {'tn','fp','fn','tp'}; raise AssertionError if the total is not n_test."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    assert cm.sum() == n_test, f"confusion matrix total {cm.sum()} != n_test {n_test}"
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}


def compute_metrics(y_true, y_score, y_pred, n_test=None):
    """Pit-class PR-AUC, precision, recall, F1 and confusion counts."""
    y_true = np.asarray(y_true)
    if n_test is None:
        n_test = len(y_true)
    return {
        'pr_auc': float(average_precision_score(y_true, y_score)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'confusion': confusion_counts(y_true, y_pred, n_test),
    }


def choose_baseline_threshold(train_tyre_life, y_train):
    """TyreLife threshold (predict pit when TyreLife >= t) that maximises F1 on training rows only."""
    scores = np.asarray(train_tyre_life, dtype=float)
    precision, recall, thresholds = precision_recall_curve(np.asarray(y_train), scores)
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)
    return float(thresholds[int(np.argmax(f1))])


def evaluate_baseline(train_tyre_life, y_train, test_tyre_life, y_test, n_test=None):
    threshold = choose_baseline_threshold(train_tyre_life, y_train)
    score = np.asarray(test_tyre_life, dtype=float)
    y_pred = (score >= threshold).astype(int)
    out = compute_metrics(y_test, score, y_pred, n_test)
    out = {'threshold': threshold, **out}
    return out, y_pred, score


def run(processed_path='processed_data.pkl', metrics_path='metrics.json',
        results_path='model_results.pkl', best_model_path='best_model.pkl'):
    data = joblib.load(processed_path)
    X_train, X_test = data['X_train_bal'], data['X_test_scaled']
    y_train, y_test = data['y_train_bal'], np.asarray(data['y_test'])
    n_train, n_test = int(data['n_train']), int(data['n_test'])

    results = {}
    model_metrics = {}
    for name, model in build_models().items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        m = compute_metrics(y_test, y_proba, y_pred, n_test)
        model_metrics[name] = m
        results[name] = {'model': model, 'y_pred': y_pred, 'y_proba': y_proba, **m}
        print(f"{name} - PR-AUC: {m['pr_auc']:.4f}  P: {m['precision']:.4f}  "
              f"R: {m['recall']:.4f}  F1: {m['f1']:.4f}  confusion: {m['confusion']}")

    base, base_pred, base_score = evaluate_baseline(
        data['train_tyre_life'], data['y_train'],
        data['test_meta']['TyreLife'], y_test, n_test)
    results['Tyre-age baseline'] = {'y_pred': base_pred, 'y_proba': base_score, **base}
    print(f"\nTyre-age baseline (TyreLife >= {base['threshold']}) - PR-AUC: {base['pr_auc']:.4f}  "
          f"P: {base['precision']:.4f}  R: {base['recall']:.4f}  F1: {base['f1']:.4f}  "
          f"confusion: {base['confusion']}")

    metrics = {
        'n_train': n_train,
        'n_test': n_test,
        'prevalence_test': float(np.mean(y_test)),
        'models': model_metrics,
        'baseline': base,
    }
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    joblib.dump(results, results_path)
    joblib.dump(results['XGBoost']['model'], best_model_path)
    print(f"\nn_test = {n_test}; wrote {metrics_path} and {results_path}. Best model (XGBoost) saved.")
    return metrics


if __name__ == '__main__':
    run()

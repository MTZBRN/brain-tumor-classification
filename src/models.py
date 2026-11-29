"""Cross-validate the three existing classifiers on the training partition."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

if __package__:
    from .evaluate import RESULTS, ROOT, SEED, metrics, plot_matrix, plt, save_figure, write_json
else:
    from evaluate import RESULTS, ROOT, SEED, metrics, plot_matrix, plt, save_figure, write_json


def train_and_evaluate():
    frame = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
    X = frame.drop(columns=["filename", "label"])
    y = frame["label"]
    if y.nunique() != 3 or X.shape[1] != 15:
        raise ValueError("Expected three classes and the 15 features from preprocessor.py")
    train, test = train_test_split(frame.index, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    candidates = {
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=SEED), {}),
        "KNN": (make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)), {}),
        "SVM": (make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [1, 0.1, 0.01, 0.001]})
    }
    fitted, scores, parameters = {}, {}, {}
    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(estimator, grid, cv=cv, scoring="f1_macro", error_score="raise")
        search.fit(X.loc[train], y.loc[train])
        fitted[name] = search.best_estimator_
        scores[name] = search.best_score_
        parameters[name] = search.best_params_
    winner = max(scores, key=scores.get)
    folder = RESULTS / "traditional"
    labels = sorted(y.unique())
    reports = {}
    for name, estimator in fitted.items():
        guesses = estimator.predict(X.loc[test])
        reports[name] = metrics(y.loc[test], guesses, labels, list(map(str, labels)))
        plot_matrix(reports[name], f"Three-class {name} · held-out test images",
                    folder / f"confusion_{name.lower().replace(' ', '_')}.png")
    write_json(folder / "metrics.json", dict(selected_model=winner, seed=SEED, training_images=len(train),
               test_images=len(test), cv_macro_f1=scores, best_parameters=parameters, test=reports))
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(scores.keys(), scores.values(), color="#397498")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(ylim=(0, 1.05), ylabel="Mean validation macro F1", title="Three-class model selection · 3-fold CV")
    save_figure(fig, folder / "model_comparison.png")
    importance = pd.Series(fitted["Random Forest"].feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(importance.index, importance.values, color="#397498")
    ax.set(xlabel="Mean decrease in impurity (fraction)", title="Three-class Random Forest · feature importance")
    save_figure(fig, folder / "feature_importance.png")
    print(f"Selected {winner} by training CV. Test metrics: {folder / 'metrics.json'}")


if __name__ == "__main__":
    train_and_evaluate()

"""2016 US election: predict which candidate won each county with decision trees."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import tree
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

from helper import plot_boundary

HERE = Path(__file__).parent
FIGURES = HERE / "figures"
FEATURES = ["minority", "density", "hispanic", "obesity", "female", "income",
            "bachelor", "inactivity"]
TARGET = "won"  # 1 = Trump won the county, 0 = Clinton


def load_data():
    """Read both files and fill missing values with the TRAINING medians (no test leakage)."""
    train = pd.read_csv(HERE / "election_train.csv")
    test = pd.read_csv(HERE / "election_test.csv")
    medians = train[FEATURES].median()
    train[FEATURES] = train[FEATURES].fillna(medians)
    test[FEATURES] = test[FEATURES].fillna(medians)
    return train, test


def evaluate(train, test, depths=(2, 3, 5, 10, 15)):
    """Cross-validate on the training data; the test column is for reporting only."""
    rows = []
    for depth in depths:
        model = DecisionTreeClassifier(max_depth=depth, random_state=0)
        cv = cross_val_score(model, train[FEATURES], train[TARGET], cv=5).mean()
        model.fit(train[FEATURES], train[TARGET])
        rows.append({"max_depth": depth,
                     "train": model.score(train[FEATURES], train[TARGET]),
                     "cross_val": cv,
                     "test": model.score(test[FEATURES], test[TARGET])})
    return pd.DataFrame(rows)


def save(name):
    FIGURES.mkdir(exist_ok=True)
    plt.savefig(FIGURES / name, dpi=110, bbox_inches="tight")
    plt.close()


def main():
    train, test = load_data()

    for value, label in ((1, "Trump"), (0, "Clinton")):
        part = train[train[TARGET] == value]
        plt.scatter(part["minority"], part["bachelor"], marker=".", s=50, alpha=0.4, label=label)
    plt.xlabel("minority (%)")
    plt.ylabel("bachelor's degree (%)")
    plt.legend()
    save("counties.png")

    pair = ["minority", "bachelor"]
    shallow = DecisionTreeClassifier(max_depth=2, random_state=0).fit(train[pair], train[TARGET])
    deep = DecisionTreeClassifier(max_depth=10, random_state=0).fit(train[pair], train[TARGET])
    plot_boundary(train, shallow, deep)
    save("decision_boundaries.png")

    results = evaluate(train, test)
    baseline = (test[TARGET] == train[TARGET].mode()[0]).mean()
    print(f"Baseline (always predict the most common winner): {baseline:.4f}")
    print(results.to_string(index=False, float_format="%.4f"))

    best = int(results.loc[results["cross_val"].idxmax(), "max_depth"])
    model = DecisionTreeClassifier(max_depth=best, random_state=0).fit(train[FEATURES], train[TARGET])
    print(f"Chosen depth (by cross-validation): {best}, "
          f"test accuracy {model.score(test[FEATURES], test[TARGET]):.4f}")

    plt.figure(figsize=(18, 9))
    tree.plot_tree(model, max_depth=3, feature_names=FEATURES,
                   class_names=["Clinton", "Trump"], filled=True, fontsize=8)
    save("tree.png")


if __name__ == "__main__":
    main()

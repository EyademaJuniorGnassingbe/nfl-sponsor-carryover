import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

deals_last = pd.read_csv("/Users/eyademagnassingbe/Downloads/NFL brand deals doc(Last 12 months) - Sheet1 (1).csv", dtype=str, usecols=range(5))
deals_next = pd.read_csv("/Users/eyademagnassingbe/NFLBRANDNETWORK/CLUSTERINGNFLBRANDS/NFL_brand_deals_2026-2027.xlsx - 2026-2027.csv", dtype=str)

next_pairs = set(zip(deals_next["BRANDS"], deals_next["TEAM"]))
teams_per_brand = deals_last.groupby("BRANDS")["TEAM"].nunique()

feature_name_map = {}
deal_feature_map = {}

for i, row in deals_last.iterrows():
    features = {
        "team: " + str(row["TEAM"]),
        "category: " + str(row["CATEGORIES"]),
        "subcategory: " + str(row["SUBCATEGORIES"]),
        "years active: " + str(row["YEARS ACTIVE"]),
        "teams: " + str(min(teams_per_brand[row["BRANDS"]], 4)),
    }
    for f in features:
        feature_name_map[f] = f

    deal_feature_map[i] = {
        "deal": str(row["BRANDS"]) + " - " + str(row["TEAM"]),
        "features": features,
        "outcome": ["carried over"] if (row["BRANDS"], row["TEAM"]) in next_pairs else ["ended"],
    }

all_deal_ids = np.array(list(deal_feature_map.keys()))
training_ids, testing_ids = train_test_split(all_deal_ids, test_size=0.2, random_state=31337)

print(training_ids.shape, testing_ids.shape)

feature_to_index = {feature: i for i, feature in enumerate(feature_name_map.keys())}

def build_matrix(deal_ids):
    matrix_sparse = lil_matrix((len(deal_ids), len(feature_to_index)), dtype=bool)
    for row, deal_id in enumerate(deal_ids):
        for feature in deal_feature_map[deal_id]["features"]:
            matrix_sparse[row, feature_to_index[feature]] = 1
    return matrix_sparse.tocsr()

train_rows = [(deal_id, outcome) for deal_id in training_ids for outcome in deal_feature_map[deal_id]["outcome"]]
X_train = build_matrix([deal_id for deal_id, _ in train_rows])
y_train = [outcome for _, outcome in train_rows]

X_train_deals = build_matrix(training_ids)
X_test = build_matrix(testing_ids)
y_test = [deal_feature_map[deal_id]["outcome"] for deal_id in testing_ids]

print(X_train.shape, X_test.shape)

def outcome_accuracy(model, X, deal_ids):
    predicted_outcomes = model.predict(X)
    correct_outcomes = [
        1 if predicted_outcome in deal_feature_map[deal_id]["outcome"] else 0
        for predicted_outcome, deal_id in zip(predicted_outcomes, deal_ids)
    ]
    return sum(correct_outcomes) / len(correct_outcomes)

tree_rows = []

for depth in range(1, 11):
    model = DecisionTreeClassifier(max_depth=depth, random_state=31337)
    model.fit(X_train, y_train)

    tree_rows.append({
        "max_depth": depth,
        "train_accuracy": outcome_accuracy(model, X_train_deals, training_ids),
        "test_accuracy": outcome_accuracy(model, X_test, testing_ids),
    })

tree_df = pd.DataFrame(tree_rows)
print(tree_df)

model = DecisionTreeClassifier(max_depth=7, random_state=31337)
model.fit(X_train, y_train)
predicted_outcomes = model.predict(X_test)
actual_outcomes = [deal_feature_map[deal_id]["outcome"][0] for deal_id in testing_ids]

tp = sum(1 for p, a in zip(predicted_outcomes, actual_outcomes) if p == "ended" and a == "ended")
fp = sum(1 for p, a in zip(predicted_outcomes, actual_outcomes) if p == "ended" and a != "ended")
fn = sum(1 for p, a in zip(predicted_outcomes, actual_outcomes) if p != "ended" and a == "ended")

precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

print(f"ended deals - precision: {precision:.3f}, recall: {recall:.3f}, f1: {f1:.3f}")

confidence = model.predict_proba(X_test).max(axis=1)
wrong = [(c, deal_id, p, a) for c, deal_id, p, a in zip(confidence, testing_ids, predicted_outcomes, actual_outcomes) if p != a]
wrong.sort(reverse=True)

for c, deal_id, p, a in wrong[:5]:
    print(f"{deal_feature_map[deal_id]['deal']} | predicted: {p} ({c:.0%}) | actual: {a} | {sorted(deal_feature_map[deal_id]['features'])}")

tree_df.plot(x="max_depth", y=["train_accuracy", "test_accuracy"], marker="o", ylabel="accuracy")
plt.show()

deals_last["carried_over"] = [(b, t) in next_pairs for b, t in zip(deals_last["BRANDS"], deals_last["TEAM"])]
years_rate = deals_last.groupby("YEARS ACTIVE")["carried_over"].mean().reindex(["New", "1", "2", "3", "4", "5", "6", "7", "7+"])
print(years_rate)
print(deals_last.groupby(deals_last["BRANDS"].map(teams_per_brand).clip(upper=4))["carried_over"].mean())
print(deals_last.groupby("CATEGORIES")["carried_over"].mean().sort_values())

years_rate.plot(kind="bar", xlabel="years active", ylabel="share carried over", rot=0)
plt.show()
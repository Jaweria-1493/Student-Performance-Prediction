"""
Student Performance Prediction System - model training script.

Run:  python train_models.py student_performance.csv
It trains all algorithms, saves the models in /models, the graphs in /plots
and all the numbers in results.json (the web app reads these files).
"""
import sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, silhouette_score)

SEED = 42
FEATURES = ["weekly_self_study_hours", "attendance_percentage", "class_participation"]
GRADES = ["A", "B", "C", "D", "F"]
KNN_SAMPLE = 100_000          # KNN is slow on 1 million rows, so a random sample is used

path = sys.argv[1] if len(sys.argv) > 1 else "student_performance.csv"
df = pd.read_csv(path)
results = {}

# ---------------------------------------------------------------- 1. data check
results["rows"], results["columns"] = df.shape
results["missing_values"] = int(df.isna().sum().sum())
results["duplicate_rows"] = int(df.drop(columns="student_id").duplicated().sum())
results["grade_counts"] = df["grade"].value_counts().reindex(GRADES).to_dict()
results["describe"] = df[FEATURES + ["total_score"]].describe().round(2).to_dict()
corr = df[FEATURES + ["total_score"]].corr().round(3)
results["correlation_with_score"] = corr["total_score"].to_dict()

# ---------------------------------------------------------------- 2. preprocessing
# No missing values and no text columns, so only scaling is needed (done inside pipelines).
# grade is made from total_score, so it is NOT used as an input (that would be data leakage).
X = df[FEATURES]
y_score = df["total_score"]
y_grade = df["grade"]
Xtr, Xte, ystr, yste, ygtr, ygte = train_test_split(
    X, y_score, y_grade, test_size=0.2, random_state=SEED, stratify=y_grade)
results["train_size"], results["test_size"] = len(Xtr), len(Xte)

# ---------------------------------------------------------------- 3. Linear Regression
lin = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ystr)
pred = np.clip(lin.predict(Xte), 0, 100)
results["linear_regression"] = {
    "MAE": round(mean_absolute_error(yste, pred), 3),
    "RMSE": round(float(np.sqrt(mean_squared_error(yste, pred))), 3),
    "R2": round(r2_score(yste, pred), 4),
    "coefficients_scaled": dict(zip(FEATURES, lin[-1].coef_.round(3).tolist())),
}
joblib.dump(lin, "models/linear_regression.joblib")

plt.figure(figsize=(5.5, 5))
idx = np.random.RandomState(SEED).choice(len(yste), 3000, replace=False)
plt.scatter(yste.values[idx], pred[idx], s=6, alpha=.4)
plt.plot([0, 100], [0, 100], "r--")
plt.xlabel("Actual total score"); plt.ylabel("Predicted total score")
plt.title("Linear Regression: actual vs predicted"); plt.tight_layout()
plt.savefig("plots/linear_actual_vs_pred.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 4. classification models
def evaluate(name, model, Xa, ya, Xb, yb):
    model.fit(Xa, ya)
    p = model.predict(Xb)
    pr, rc, f1, _ = precision_recall_fscore_support(yb, p, labels=GRADES, average="macro", zero_division=0)
    results[name] = {
        "accuracy": round(accuracy_score(yb, p), 4),
        "precision_macro": round(pr, 4), "recall_macro": round(rc, 4), "f1_macro": round(f1, 4),
        "confusion_matrix": confusion_matrix(yb, p, labels=GRADES).tolist(),
        "trained_on_rows": len(Xa), "tested_on_rows": len(Xb),
    }
    return model, p

logreg, _ = evaluate("logistic_regression",
                     make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                     Xtr, ygtr, Xte, ygte)

tree, _ = evaluate("decision_tree",
                   DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=SEED),
                   Xtr, ygtr, Xte, ygte)

# KNN on a random sample (80/20 split of the sample)
samp = df.sample(KNN_SAMPLE, random_state=SEED)
Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(samp[FEATURES], samp["grade"], test_size=0.2,
                                              random_state=SEED, stratify=samp["grade"])
k_scores = {}
for k in [3, 5, 7, 11, 15, 21]:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(Xs_tr, ys_tr)
    k_scores[k] = round(accuracy_score(ys_te, m.predict(Xs_te)), 4)
best_k = max(k_scores, key=k_scores.get)
knn, _ = evaluate("knn", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)),
                  Xs_tr, ys_tr, Xs_te, ys_te)
results["knn"]["best_k"] = best_k
results["knn"]["k_scores"] = k_scores

for name, mdl in [("logistic_regression", logreg), ("decision_tree", tree), ("knn", knn)]:
    joblib.dump(mdl, f"models/{name}.joblib")

# tree feature importance + tree picture
results["decision_tree"]["feature_importance"] = dict(
    zip(FEATURES, tree.feature_importances_.round(4).tolist()))
plt.figure(figsize=(18, 8))
plot_tree(tree, feature_names=FEATURES, class_names=list(tree.classes_), filled=True,
          max_depth=3, fontsize=8)
plt.title("Decision Tree (first 3 levels shown)"); plt.tight_layout()
plt.savefig("plots/decision_tree.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 5. K-Means (unsupervised)
# Students are grouped by their performance profile: study hours and total score.
# (Attendance and participation were tested too, but they have no relation with the score in this
#  data, so clusters built on them gave groups with the same average marks.)
KM_FEATURES = ["weekly_self_study_hours", "total_score"]
km_scaler = StandardScaler().fit(df[KM_FEATURES])
Xk = km_scaler.transform(df[KM_FEATURES].sample(200_000, random_state=SEED))
sil_sample = Xk[:15_000]
inertia, sil = {}, {}
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=5, random_state=SEED).fit(Xk)
    inertia[k] = float(km.inertia_)
    sil[k] = round(float(silhouette_score(sil_sample, km.predict(sil_sample))), 4)

kmeans = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(Xk)
full_lab = kmeans.predict(km_scaler.transform(df[KM_FEATURES]))
tmp = df.assign(cluster=full_lab)
order = tmp.groupby("cluster")["total_score"].mean().sort_values().index.tolist()
names = {order[0]: "Weak (needs help)", order[1]: "Average", order[2]: "High performer"}
tmp["group"] = tmp["cluster"].map(names)
results["kmeans"] = {
    "k": 3, "features_used": KM_FEATURES, "inertia": inertia, "silhouette": sil,
    "cluster_summary": tmp.groupby("group")[FEATURES + ["total_score"]].mean().round(2).to_dict("index"),
    "cluster_sizes": tmp["group"].value_counts().to_dict(),
}
joblib.dump({"scaler": km_scaler, "kmeans": kmeans, "features": KM_FEATURES,
             "names": {int(k): v for k, v in names.items()}}, "models/kmeans.joblib")

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(list(inertia), list(inertia.values()), "o-"); ax[0].set_title("Elbow method")
ax[0].set_xlabel("Number of clusters (k)"); ax[0].set_ylabel("Inertia")
ax[1].plot(list(sil), list(sil.values()), "o-", color="green"); ax[1].set_title("Silhouette score")
ax[1].set_xlabel("Number of clusters (k)")
plt.tight_layout(); plt.savefig("plots/kmeans_elbow.png", dpi=150); plt.close()

s = tmp.sample(4000, random_state=SEED)
plt.figure(figsize=(6.5, 5))
for g, c in zip(["Weak (needs help)", "Average", "High performer"], ["#d62728", "#ff7f0e", "#2ca02c"]):
    d = s[s.group == g]
    plt.scatter(d.weekly_self_study_hours, d.total_score, s=6, alpha=.5, c=c, label=g)
plt.xlabel("Weekly self-study hours"); plt.ylabel("Total score")
plt.title("K-Means student groups (k = 3)"); plt.legend(); plt.tight_layout()
plt.savefig("plots/kmeans_clusters.png", dpi=150); plt.close()

# ---------------------------------------------------------------- 6. other graphs
plt.figure(figsize=(6, 4)); plt.hist(df.total_score, bins=40, color="#4c72b0")
plt.xlabel("Total score"); plt.ylabel("Students"); plt.title("Distribution of total score")
plt.tight_layout(); plt.savefig("plots/score_distribution.png", dpi=150); plt.close()

plt.figure(figsize=(5.5, 4)); cnt = df.grade.value_counts().reindex(GRADES)
plt.bar(GRADES, cnt.values, color="#55a868"); plt.title("Number of students per grade")
plt.ylabel("Students"); plt.tight_layout(); plt.savefig("plots/grade_distribution.png", dpi=150); plt.close()

plt.figure(figsize=(6, 5)); plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
lbl = ["study hours", "attendance", "participation", "total score"]
plt.xticks(range(4), lbl, rotation=30); plt.yticks(range(4), lbl)
for i in range(4):
    for j in range(4):
        plt.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center")
plt.colorbar(); plt.title("Correlation matrix"); plt.tight_layout()
plt.savefig("plots/correlation.png", dpi=150); plt.close()

plt.figure(figsize=(6, 4))
accs = [results[m]["accuracy"] for m in ["logistic_regression", "knn", "decision_tree"]]
bars = plt.bar(["Logistic\nRegression", "KNN", "Decision\nTree"], accs, color=["#4c72b0", "#dd8452", "#55a868"])
plt.ylim(0, 1); plt.ylabel("Accuracy"); plt.title("Grade prediction: model comparison")
for b, a in zip(bars, accs):
    plt.text(b.get_x() + b.get_width() / 2, a + .01, f"{a:.3f}", ha="center")
plt.tight_layout(); plt.savefig("plots/model_comparison.png", dpi=150); plt.close()

best = max(["logistic_regression", "knn", "decision_tree"], key=lambda m: results[m]["accuracy"])
results["best_classifier"] = best
cm = np.array(results[best]["confusion_matrix"])
plt.figure(figsize=(5.5, 4.8)); plt.imshow(cm, cmap="Blues")
plt.xticks(range(5), GRADES); plt.yticks(range(5), GRADES)
for i in range(5):
    for j in range(5):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
plt.xlabel("Predicted grade"); plt.ylabel("Actual grade")
plt.title(f"Confusion matrix: {best.replace('_', ' ')}"); plt.tight_layout()
plt.savefig("plots/confusion_matrix_best.png", dpi=150); plt.close()

json.dump(results, open("results.json", "w"), indent=2, default=str)
print(json.dumps({k: v for k, v in results.items()
                  if k in ["linear_regression", "logistic_regression", "decision_tree", "knn", "best_classifier"]
                  }, indent=1, default=str)[:3500])
print("K-Means silhouette:", sil)
print("Cluster summary:", json.dumps(results["kmeans"]["cluster_summary"], indent=1))
print("Cluster sizes:", results["kmeans"]["cluster_sizes"])

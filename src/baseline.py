"""TF-IDF (words and character n-grams) with logistic regression."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_union

from common import load, metrics, save_run

train_x, train_y = load("train")
valid_x, valid_y = load("valid")
test_x, _ = load("test")

vec = make_union(
    TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True),
    TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5,
                    max_features=150_000, sublinear_tf=True),
)
train_m = vec.fit_transform(train_x)
clf = LogisticRegression(C=3.0, max_iter=200, solver="liblinear").fit(train_m, train_y)
valid_p = clf.predict_proba(vec.transform(valid_x))[:, 1]
test_p = clf.predict_proba(vec.transform(test_x))[:, 1]
info = {"model": "tfidf+logreg", "valid": metrics(valid_y, valid_p)}
print("RESULT", info)
save_run("tfidf", valid_p, test_p, info)

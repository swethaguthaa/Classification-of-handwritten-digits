from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def evaluate(name, model, x_train, x_test, y_train, y_test):
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"{name} accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(classification_report(y_test, predictions))


def main():
    digits = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data, digits.target, test_size=0.25, random_state=42, stratify=digits.target
    )
    logistic = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000)),
        ]
    )
    forest = RandomForestClassifier(n_estimators=200, random_state=42)
    evaluate("Logistic regression", logistic, x_train, x_test, y_train, y_test)
    evaluate("Random forest", forest, x_train, x_test, y_train, y_test)


if __name__ == "__main__":
    main()


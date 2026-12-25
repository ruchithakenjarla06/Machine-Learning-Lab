import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
 
# same data as the main program
rng = np.random.default_rng(42)
n = 200
df = pd.DataFrame({"area": rng.integers(500, 3500, n),
                   "bedrooms": rng.integers(1, 6, n),
                   "age": rng.integers(0, 40, n)})

df["price"] = (50*df["area"] + 8000*df["bedrooms"] - 1500*df["age"] + 20000
               + rng.normal(0, 15000, n))

X = df[["area", "bedrooms", "age"]]; y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                    random_state=1)

# 1. Linear, Ridge and Lasso with scaling
models = {"Linear": LinearRegression(), "Ridge (alpha=10)": Ridge(alpha=10),
          "Lasso (alpha=100)": Lasso(alpha=100)}
for name, m in models.items():
    pipe = make_pipeline(StandardScaler(), m).fit(X_train, y_train)
    print(f"{name:20s} test R2 = {pipe.score(X_test, y_test):.3f}")

# 2. 5-fold cross-validation
cv = cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2")
print("5-fold R2:", cv.round(3), "mean", cv.mean().round(3))

# 3. Standardized coefficients show which feature matters most
sc = StandardScaler().fit(X_train)
lr = LinearRegression().fit(sc.transform(X_train), y_train)
for name, c in zip(X.columns, lr.coef_):
    print(f"standardized coef {name:9s}: {c:10.2f}")

# 4. Correlation matrix
print(df.corr().round(2))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#synthetic
rng = np.random.default_rng(42)
n=200
df= pd.DataFrame({
    "area":     rng.integers(500,3500,n),
    "bedrooms": rng.integers(1,6,n),
    "age":      rng.integers(0,40,n),
    })
df["price"] = (50*df["area"]+8000*df["bedrooms"]
               -1500*df["age"]+20000
               +rng.normal(0,15000,n))
x= df[["area","bedrooms","age"]]
y= df["price"]

x_train, x_test, y_train, y_test = train_test_split(
    x,y,test_size=0.2,random_state=1)
model = LinearRegression()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)

print("Intercept   :",round(model.intercept_,2))
for name, c in zip(x.columns,model.coef_):
    print(f"coef {name:9s}:{c:.2f}")
print("MAE    :",round(mean_absolute_error(y_test,y_pred),2))
print("RMSE   :",round(np.sqrt(mean_squared_error(y_test,y_pred)),2))
print("R2     :",round(r2_score(y_test,y_pred),3))

new_house= pd.DataFrame({"area":[1800],"bedrooms":[3],"age":[10]})
print("Predicted price:",round(model.predict(new_house)[0]))

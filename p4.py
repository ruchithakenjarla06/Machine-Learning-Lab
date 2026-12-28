import numpy as np
import matplotlib.pyplot as plt
x=np.array([1,2,3,4,5])
y=np.array([6,2,8,1,9])
#least squares from scratch
x_mean,y_mean=x.mean(),y.mean()
b1=np.sum((x-x_mean)*(y-y_mean))/np.sum((x-x_mean)**2)
b0=y_mean-b1*x_mean
y_pred=b0+b1*x
ss_res=np.sum((y-y_pred)**2)
ss_tot=np.sum((y-y_mean)**2)
r2=1-ss_res/ss_tot
print(f"Slope(b1):{b1:.2f}")
print(f"Intercept(b0):{b0:.2f}")
print(f"R-Squared::{r2:.2f}")
print(f"Prediction for x=6:{b0+b1*6:.2f}")
plt.scatter(x,y,color="blue",label="Data")
plt.plot(x,y_pred,color="red",label="Regression line")
plt.title("Simple Linear Regression")
plt.show()
#check with scikit-learn
from sklearn.linear_model import LinearRegression
model=LinearRegression().fit(x.reshape(-1,1),y)
print("Sklearn:",model.coef_[0],model.intercept_)

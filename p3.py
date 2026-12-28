import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# create a dataframe
df=pd.DataFrame({
    "Name":["Asha","ravi","Meena","Kiran","Sunil","Priya"],
    "Dept":["CSE","ECE","CSE","ECE","CSE","ECE"],
    "Marks":[82,67,91,np.nan,74,88],
    "Hours":[6,4,8,5,5,7]
    })
print(df.head())
print(df.info())
print(df.describe())
#missing values
print("Missing:\n",df.isnull().sum())
df["Marks"]=df["Marks"].fillna(df["Marks"].mean())
#filtering and grouping
print(df[df["Marks"]>80])
print(df.groupby("Dept")["Marks"].mean())
#matportlib:4 plots in one figure
fig,ax=plt.subplots(2,2,figsize=(10,8))
ax[0,0].plot(df["Name"],df["Marks"],marker="o")
ax[0,0].set_title("Line plot")
ax[0,1].bar(df["Name"],df["Hours"],color="orange")
ax[0,1].set_title("Bar chart:study hours")
ax[1,0].hist(df["Marks"],bins=4,edgecolor="black")
ax[1,0].set_title("Histogram of marks")
ax[1,1].scatter(df["Hours"],df["Marks"],color="green")
ax[1,1].set_xlabel("Hours")
ax[1,1].set_ylabel("Marks")
ax[1,1].set_title("Sactter:hours vs marks")
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,confusion_matrix

X,y=load_iris(return_X_y=True)
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.3,random_state=42,stratify=y)
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)    # use training statistics only
ks=range(1,21)
scores=[]
for k in ks:
    knn=KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train,y_train)
    scores.append(accuracy_score(y_test,knn.predict(X_test)))
best_k=ks[scores.index(max(scores))]
print("Best k:",best_k,"with accuracy",round(max(scores),3))

plt.plot(ks,scores,marker="o")
plt.xlabel("k");plt.ylabel("Test accuracy")
plt.title("Accuracy vs k");plt.xticks(ks);plt.show()

final=KNeighborsClassifier(n_neighbors=best_k).fit(X_train,y_train)
print("confusion matrix:\n",confusion_matrix(y_test,final.predict(X_test)))

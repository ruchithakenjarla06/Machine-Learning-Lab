import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score,classification_report
iris=load_iris()
x_train,x_test,y_train,y_test=train_test_split(
    iris.data,iris.target,test_size=0.3,random_state=42,stratify=iris.target)
#default
dt=DecisionTreeClassifier(random_state=42).fit(x_train,y_train)
print("Default train acc:",dt.score(x_train,y_train))
print("Default test acc:",accuracy_score(y_test,dt.predict(x_test)))

param_grid={
    "criterion":["gini","entropy"],
    "max_depth":[2, 3, 4, 5, None],
    "min_samples_split":[2,5,10],
    "min_samples_leaf":[1,2,4],
    }
grid=GridSearchCV(DecisionTreeClassifier(random_state=42),param_grid,cv=5,scoring="accuracy")
grid.fit(x_train,y_train)
print("best parameters:",grid.best_params_)
print("best CV accuracy:",round(grid.best_score_,3))
best=grid.best_estimator_
y_pred=best.predict(x_test)
print("Tuned test accuracy :",round(accuracy_score(y_test,y_pred),3))
print(classification_report(y_test,y_pred,target_names=iris.target_names))
plt.figure(figsize=(12,7))
plot_tree(best,feature_names=iris.feature_names,
class_names=iris.target_names,filled=True)
plt.show()

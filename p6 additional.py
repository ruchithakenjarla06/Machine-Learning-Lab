from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text
iris=load_iris()
x_train,x_test,y_train,y_test=train_test_split(
    iris.data,iris.target,test_size=0.3,random_state=42,stratify=iris.target)
print("depth train test cv")
for d in range(1,9):
    t=DecisionTreeClassifier(max_depth=d,random_state=42).fit(x_train,y_train)
    cv=cross_val_score(DecisionTreeClassifier(max_depth=d,random_state=42),x_train,y_train,cv=5).mean()
    print(f"{d:5d}{t.score(x_train,y_train):.3f}{t.score(x_test,y_test):.3f}{cv:.3f}")
    best=DecisionTreeClassifier(max_depth=3,random_state=42).fit(x_train,y_train)
    for name,imp in zip(iris.feature_names,best.feature_importances_):
        print(f"{name:20s}{imp:.3f}")
        print(export_text(best,feature_names=iris.feature_names))

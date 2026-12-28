import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
x,y=load_iris(return_x_y=True)
x_train,x_test,y_train,y_test=train_test_split(
    x,y,test_size=0.3,random_state=42,stratify=y)
print("Scaled vs Unscaled (k=5)")
for scale in (True,False):
    m =(make_pipeline(StandardScaler(),KNeighborsClassifier(5))if scale
       else KNeighborsClassifier(5))
    m.fit(x_train,y_train)
    print("scaled" if scale else "raw" , round(m.score(x_test,y_test),3))
print("Metric/weights(k=5,scaled)")
for metric in ("euclidean","manhattan"):
               for w in("uniform","distance"):
               m = make_pipeline(StandardScaler(),
                                 KNeighborsClassifier(5,metric=metric,weights=w))
               m.fit(x_train,y_train)
               print(f"{metric:10s}{w:9s}{m.score(x_test,y_test):.3f}")
print("k cv-accuracy(5-fold on training data)")
for k in (1,3,5,7,9,11,15,21):
               cv=cross_val_score(make_pipeline(StandardScaler(),KNeighborsClassifier(k)),x_train,y_train,cv=5).mean()
               print(f"{k:2d}{cv:.3f}")
               

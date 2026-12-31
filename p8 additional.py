import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score,recall_score,f1_score,accuracy_score

data=load_breast_cancer()
X_train,X_test,y_train,y_test=train_test_split(
    data.data,data.target,test_size=0.25,random_state=7,stratify=data.target)
sc=StandardScaler()
Xtr=sc.fit_transform(X_train)
Xte=sc.transform(X_test)
model=LogisticRegression(max_iter=1000).fit(Xtr,y_train)
prob=model.predict_proba(Xte)[:,1]

#1.Effect
print("Threshold accuracy precision recall F1")
for t in (0.3,0.5,0.7,0.9):
    p=(prob >=t).astype(int)
    print(f"{t:8.1f} {accuracy_score(y_test,p):8.3f} {precision_score(y_test,p):9.3f}"
          f"{recall_score(y_test,p):6.3f} {f1_score(y_test,p):6.3f}")

    #2. effect
    print("C test acc")
    for C in (0.001,0.01,0.1,1,10,100):
        m=LogisticRegression(C=C,max_iter=5000).fit(Xtr,y_train)
        print(f"{C:<6} {m.score(Xte,y_test):.3f}")
        
        #3. five features wirh the largest coefficients
        idx=np.argsort(np.abs(model.coef_[0]))[::-1][:5]
        for i in idx:
            print(f"{data.feature_names[i]:25s} {model.coef_[0][i]:7.2f}")

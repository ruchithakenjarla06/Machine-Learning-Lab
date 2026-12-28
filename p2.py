import statistics as st
import math
import numpy as np
from scipy import stats,optimize,integrate
data=[10,30,50,70,100]
#1.statistics
print("Statistics:",st.mean(data),st.median(data),st.mode(data),round(st.stdev(data),2))
#2.math
print ("math:",math.sqrt(16),math.factorial(5),round(math.log(100,10),2),round(math.pi,4))
#3.numpy
a=np.array([[1,2],[3,4]])
b=np.array([[5,6],[7,8]])
print("Add:\n",a+b)
print("Matrix product:\n",a@b)
print("Transpose:\n",a.T)
print("Inverse:\n",np.linalg.inv(a))
print("Mean/Std:",np.mean(data),round(np.std(data),2))
print("Reshape:",np.arange(12).reshape(3,4).shape)

#4.Scipy
z=stats.zscore(data)
print("Z-scores:",np.round(z,2))
print("Normal pdf at 0:",round(stats.norm.pdf(0),4))
t,p=stats.ttest_1samp(data,popmean=25)
print(f"t-test:t={t:.3f},p={p:.3f}")
res=optimize.minimize(lambda x:(x-3)**2,x0=0)
print("Minimum of (x-3)^2 at x=",round(res.x[0],3))
area,_=integrate.quad(lambda x:x**2,0,3)
print("Integrate of x^2 from 0 to 3=",round(area,3))

3.34

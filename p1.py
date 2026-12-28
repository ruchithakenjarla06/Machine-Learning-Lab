import math
from collections import Counter
data=[16,12,8,11,9,11,2,13,3,7]
n=len(data)
#Mean
mean=sum(data)/n
#Median
s=sorted(data)
mid=n//2
median =s[mid]if n%2 else (s[mid -1]+s[mid])/2
#Mode (handles multiple modes)
counts =Counter(data)
max_count=max(counts.values())
modes=[k for k,v in counts.items() if v==max_count]
#sample variance and standard derivation
variance=sum((x-mean)**2 for x in data)/(n-1)
std_dev=math.sqrt(variance)
print("Data:",data)
print("Mean:",mean)
print("Median:",median)
print("Mode:",modes)
print(f"Variance:{variance:.2f}")
print(f"Std Dev:{std_dev:.2f}")
print(n)


import numpy as np, os
from sklearn.model_selection import train_test_split
p=os.path.dirname(os.path.abspath(__file__))
y=np.load(os.path.join(p,'train_y.npy')); x=np.load(os.path.join(p,'train_x.npy')); _,v=train_test_split(np.arange(len(y)),test_size=.15,random_state=42)
a=np.load(os.path.join(p,'validation_1.npy')); b=np.load(os.path.join(p,'validation_2.npy')); err=np.abs(.3*a+.7*b-y[v]); print('total',err.mean())
for j in range(0,96,24): print('steps',j+1,j+24,round(float(err[:,j:j+24].mean()),6))
switch=(x[v,1:,4]!=0).sum(axis=1); print('mode changes',np.unique(switch,return_counts=True));
for low,high in [(0,0),(1,2),(3,168)]:
    mask=(switch>=low)&(switch<=high)
    if mask.any(): print('switches',low,high,'n',mask.sum(),'mae',float(err[mask].mean()))

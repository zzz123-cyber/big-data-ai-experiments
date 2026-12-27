import numpy as np,os
from sklearn.model_selection import train_test_split
r=os.path.dirname(os.path.abspath(__file__)); y=np.load(os.path.join(r,'train_y.npy'));_,v=train_test_split(np.arange(len(y)),test_size=.15,random_state=42); y=y[v]
old=.3*np.load(os.path.join(r,'validation_1.npy'))+.7*np.load(os.path.join(r,'validation_2.npy'))
bi=np.load(os.path.join(r,'bigru_features_val.npy')); t=np.load(os.path.join(r,'tcn_features_val.npy')); new=.75*old+.05*bi+.2*t
d=np.mean(np.abs(old-y)-np.abs(new-y),axis=1); rng=np.random.default_rng(813); vals=np.array([d[rng.integers(0,len(d),size=len(d))].mean() for _ in range(5000)]);print('improvement',d.mean(),'95pct bootstrap CI',np.quantile(vals,[.025,.975]));print('old vs new per segment')
for i in range(0,96,24): print(i+1,i+24,float(np.abs(old[:,i:i+24]-y[:,i:i+24]).mean()),float(np.abs(new[:,i:i+24]-y[:,i:i+24]).mean()))

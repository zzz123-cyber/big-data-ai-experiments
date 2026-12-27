import os,json,numpy as np
D=os.path.dirname(os.path.abspath(__file__));W=os.path.join(os.path.dirname(D),'model_work');x=np.load(os.path.join(W,'train_x.npy'));y=np.load(os.path.join(W,'train_y.npy'));p=np.load(os.path.join(D,'all_oof.npz'))['base'];err=np.abs(p-y).mean(1)
mode=(x[:,1:,4]!=0).sum(1);feats={'mean_load':x[:,:,0].mean(1),'load_volatility':np.abs(np.diff(x[:,:,0],axis=1)).mean(1),'cooling_volatility':np.abs(np.diff(x[:,:,1],axis=1)).mean(1),'mode_count':mode,'target_mean':y.mean(1),'environment_mean':x[:,:,3].mean(1)}
result={'overall':float(err.mean()),'groups':{}}
for name,f in feats.items():
 q=np.quantile(f,[.25,.75]);lo=f<=q[0];hi=f>=q[1];result['groups'][name]={'low_n':int(lo.sum()),'high_n':int(hi.sum()),'low_mae':float(err[lo].mean()),'high_mae':float(err[hi].mean()),'low_threshold':float(q[0]),'high_threshold':float(q[1])}
print(json.dumps(result,indent=2))
with open(os.path.join(D,'oof_difficulty.json'),'w') as f:json.dump(result,f,indent=2)

import numpy as np,os,json
from sklearn.model_selection import train_test_split
p=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));w=os.path.join(p,'model_work'); x=np.load(os.path.join(w,'train_x.npy')); y=np.load(os.path.join(w,'train_y.npy'));_,v=train_test_split(np.arange(len(y)),test_size=.15,random_state=42)
old=.3*np.load(os.path.join(w,'validation_1.npy'))+.7*np.load(os.path.join(w,'validation_2.npy')); v3=.75*old+.05*np.load(os.path.join(w,'bigru_features_val.npy'))+.2*np.load(os.path.join(w,'tcn_features_val.npy')); pred=.85*v3+.15*np.load(os.path.join(w,'gru_features_val.npy')); err=np.abs(pred-y[v]).mean(1); z=x[v];
features={'load_mean':z[:,:,0].mean(1),'load_change':np.abs(np.diff(z[:,:,0],axis=1)).mean(1),'cooling_change':np.abs(np.diff(z[:,:,1],axis=1)).mean(1),'mode_commands':(z[:,1:,4]!=0).sum(1),'aux_mean':z[:,:,5].mean(1),'env_mean':z[:,:,3].mean(1)}
output={'mae':float(err.mean()),'groups':{}}
for name,f in features.items():
    q=np.quantile(f,[.25,.75]);lo=f<=q[0];hi=f>=q[1]; output['groups'][name]={'low_n':int(lo.sum()),'low_mae':float(err[lo].mean()),'high_n':int(hi.sum()),'high_mae':float(err[hi].mean()),'quartiles':[float(q[0]),float(q[1])]}
print(json.dumps(output,indent=2))
with open(os.path.join(p,'nested_cv','error_analysis.json'),'w') as file:json.dump(output,file,indent=2)

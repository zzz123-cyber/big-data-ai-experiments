import os,json,csv,math
import numpy as np,torch
from sklearn.model_selection import KFold,train_test_split
D=os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(D,'nested_experiment.py'),encoding='utf8') as f:source=f.read().split("if '--smoke' in sys.argv:")[0]
exec(compile(source,os.path.join(D,'nested_experiment.py'),'exec'),globals())
with open(os.path.join(D,'summary.json')) as f:reports=json.load(f)['folds']
predictions=[]
for fi,(outertrain,outerval) in enumerate(KFold(n_splits=3,shuffle=True,random_state=2026).split(y),1):
    train,inner=train_test_split(outertrain,test_size=.15,random_state=42+fi);ym=float(y[train].mean());ys=float(y[train].std()); weights=reports[fi-1]['base_weights'];outs=[]
    for (name,ctor,dim,seed,lr),w in zip(configs[:5],weights):
        if w<1e-7:continue
        z=x6 if dim==6 else x27;zt=t6 if dim==6 else t27;mu=z[train].mean((0,1));sd=z[train].std((0,1));sd[sd<1e-6]=1
        m=ctor().cuda();m.load_state_dict(torch.load(os.path.join(D,f'fold{fi}_{name}.pt'),weights_only=True));outs.append(w*predict(m,(zt-mu)/sd,ys,ym));del m;torch.cuda.empty_cache()
    predictions.append(sum(outs));print('assembled fold',fi,flush=True)
result=np.mean(predictions,axis=0)
with open(os.path.join(W,'sample_submission.csv'),encoding='utf-8-sig',newline='') as f:header=next(csv.reader(f))
with open(os.path.join(os.path.dirname(D),'submission_cv.csv'),'w',encoding='utf8',newline='') as f:
    writer=csv.writer(f);writer.writerow(header)
    for i,row in enumerate(result):writer.writerow([i]+[f'{v:.5f}' for v in row])
z=np.load(os.path.join(D,'all_oof.npz'));o=z['base'];oth=z['thermal'];oaug=z['aug'];diff=np.mean(np.abs(oaug-y)-np.abs(o-y),axis=1);rng=np.random.default_rng(41);ci=np.quantile([diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(3000)],[.025,.975]); print('OOF MAE base',float(np.abs(o-y).mean()),'aug',float(np.abs(oaug-y).mean()),'thermal',float(np.abs(oth-y).mean()),'aug-minus-base CI',ci.tolist())
for a in range(0,96,24):print('steps',a+1,a+24,'base',float(np.abs(o[:,a:a+24]-y[:,a:a+24]).mean()))

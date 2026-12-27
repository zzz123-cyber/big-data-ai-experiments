import os,json,csv,time
import numpy as np,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
D=os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(D,'nested_experiment.py'),encoding='utf8') as f:src=f.read().split("if '--smoke' in sys.argv:")[0]
exec(compile(src,os.path.join(D,'nested_experiment.py'),'exec'),globals())
with open(os.path.join(D,'summary.json')) as f:folds=json.load(f)['folds']
weights=np.mean([f['base_weights'] for f in folds],axis=0);weights=weights/weights.sum();epochs=[int(np.median([f['models'][i]['epoch'] for f in folds])) for i in range(5)]
ym=float(y.mean());ys=float(y.std());yn=(y-ym)/ys;norms={}
for dim,z,t in [(6,x6,t6),(27,x27,t27)]:
    mu=z.mean((0,1));sd=z.std((0,1));sd[sd<1e-6]=1;norms[dim]=((z-mu)/sd,(t-mu)/sd);np.savez(os.path.join(D,f'full_norm_{dim}.npz'),mu=mu,sd=sd,ym=ym,ys=ys)
outputs=[];metadata=[]
for i,(name,ctor,dim,seed,lr) in enumerate(configs[:5]):
    torch.manual_seed(seed+700);torch.cuda.manual_seed_all(seed+700);np.random.seed(seed+700);z,zt=norms[dim];model=ctor().cuda();batch=128 if name in ('bigru','tcn') else 256
    train=DataLoader(TensorDataset(torch.from_numpy(z),torch.from_numpy(yn)),batch_size=batch,shuffle=True);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.0001);total=epochs[i];start=time.time()
    for ep in range(1,total+1):
        if ep==int(total*.55) or ep==int(total*.8):
            for group in opt.param_groups:group['lr']*=.5
        model.train();loss_sum=0;n=0
        for a,b in train:
            a=a.cuda();b=b.cuda();opt.zero_grad();loss=nn.functional.l1_loss(model(a),b);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();loss_sum+=loss.item()*len(a);n+=len(a)
        if ep==1 or ep%10==0 or ep==total:print('FULL',name,'epoch',ep,'/',total,'train_mae',round(loss_sum/n*ys,4),'sec',round(time.time()-start),flush=True)
    torch.save(model.state_dict(),os.path.join(D,'full_'+name+'.pt'));outputs.append(weights[i]*predict(model,zt,ys,ym));metadata.append({'model':name,'epochs':total,'weight':float(weights[i]),'seed':seed+700});print('FULL DONE',metadata[-1],flush=True);del model;torch.cuda.empty_cache()
result=np.sum(outputs,axis=0);assert result.shape==(3389,96) and np.isfinite(result).all()
with open(os.path.join(W,'sample_submission.csv'),encoding='utf-8-sig',newline='') as f:header=next(csv.reader(f))
with open(os.path.join(os.path.dirname(D),'submission_full_data.csv'),'w',encoding='utf8',newline='') as f:
    wr=csv.writer(f);wr.writerow(header)
    for i,row in enumerate(result):wr.writerow([i]+[f'{v:.5f}' for v in row])
with open(os.path.join(D,'full_training.json'),'w') as f:json.dump({'method':'all training data; epochs and ensemble weights derived from three nested folds; no final validation','models':metadata},f,indent=2)
print('FULL ALL DONE',flush=True)

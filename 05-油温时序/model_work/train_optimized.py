import os,time,csv,json,sys
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.model_selection import train_test_split
root=os.path.dirname(os.path.abspath(__file__)); torch.set_num_threads(4)
x=np.load(os.path.join(root,'train_x.npy')); y=np.load(os.path.join(root,'train_y.npy')); xt=np.load(os.path.join(root,'test_x.npy'))
def mode_fill(x):
    x=x.copy(); mode=x[:,0,4].copy()
    for t in range(168):
        mode=np.where(x[:,t,4]!=0,x[:,t,4],mode); x[:,t,4]=mode
    return x
x=mode_fill(x); xt=mode_fill(xt)
tr,va=train_test_split(np.arange(len(x)),test_size=.15,random_state=42)
mu=x[tr].mean((0,1)); sd=x[tr].std((0,1)); sd[sd<1e-6]=1
ym=y[tr].mean(); ys=y[tr].std()
x=(x-mu)/sd; xt=(xt-mu)/sd; yn=(y-ym)/ys
class Net(nn.Module):
    def __init__(self,hidden,extra):
        super().__init__(); self.extra=extra; nf=12 if extra else 6
        self.gru=nn.GRU(nf,hidden,2,batch_first=True)
        self.head=nn.Sequential(nn.Linear(hidden+nf,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,x):
        if self.extra:
            a=x[:,:,:]; x=torch.cat([a,a[:,:,[0,1,2,3,5]]**2,(a[:,:,0]*a[:,:,4]).unsqueeze(-1)],2)
        h,_=self.gru(x); return self.head(torch.cat([h[:,72:,:],x[:,72:,:]],2)).squeeze(-1)
def get_preds(model,data):
    model.eval(); result=[]
    with torch.no_grad():
        for (a,) in DataLoader(TensorDataset(torch.from_numpy(data)),batch_size=256): result.append(model(a.cuda()).cpu().numpy()*ys+ym)
    return np.concatenate(result)
trainx=torch.from_numpy(x[tr]); trainy=torch.from_numpy(yn[tr]); validx=torch.from_numpy(x[va]); validy=torch.from_numpy(yn[va]);
val=DataLoader(TensorDataset(validx,validy),batch_size=256)
results=[]
for run,(hidden,extra,seed) in enumerate([(128,True,41),(96,False,73)],1):
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model=Net(hidden,extra).cuda(); train=DataLoader(TensorDataset(trainx,trainy),batch_size=256,shuffle=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=7)
    best=1e9; bestep=0; start=time.time(); bestfile=os.path.join(root,f'model_{run}.pt')
    for epoch in range(1,161):
        model.train()
        for a,b in train:
            a=a.cuda(); b=b.cuda(); opt.zero_grad(); p=model(a); loss=nn.functional.l1_loss(p,b); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1); opt.step()
        model.eval(); total=0; count=0
        with torch.no_grad():
            for a,b in val:
                p=model(a.cuda()).cpu(); total+=(p-b).abs().sum().item(); count+=b.numel()
        score=total/count*float(ys); sched.step(score)
        if score<best-.0002:
            best=score; bestep=epoch; torch.save(model.state_dict(),bestfile)
        if epoch%5==0 or epoch==1: print(f'run {run} epoch {epoch} validation {score:.5f} best {best:.5f} epoch {bestep} elapsed {time.time()-start:.0f}s',flush=True)
        if epoch-bestep>=25: break
    model.load_state_dict(torch.load(bestfile,weights_only=True))
    vp=get_preds(model,x[va]); tp=get_preds(model,xt)
    np.save(os.path.join(root,f'validation_{run}.npy'),vp); np.save(os.path.join(root,f'test_pred_{run}.npy'),tp)
    results.append({'run':run,'hidden':hidden,'extra':extra,'seed':seed,'epoch':bestep,'mae':float(np.mean(np.abs(vp-y[va])))})
    print('RUN DONE',results[-1],flush=True)
    del model; torch.cuda.empty_cache()
vp1=np.load(os.path.join(root,'validation_1.npy')); vp2=np.load(os.path.join(root,'validation_2.npy'))
tp1=np.load(os.path.join(root,'test_pred_1.npy')); tp2=np.load(os.path.join(root,'test_pred_2.npy'))
choices=[]
for w in np.linspace(0,1,21): choices.append((float(np.mean(np.abs(w*vp1+(1-w)*vp2-y[va]))),float(w)))
score,w=min(choices); out=w*tp1+(1-w)*tp2
print('BEST COMBINATION',score,'weight_model1',w,flush=True)
with open(os.path.join(root,'sample_submission.csv'),encoding='utf-8-sig',newline='') as f: header=next(csv.reader(f))
assert out.shape==(3389,96) and np.isfinite(out).all()
output=os.path.join(os.path.dirname(root),'submission_optimized.csv')
with open(output,'w',encoding='utf-8',newline='') as f:
    writer=csv.writer(f); writer.writerow(header)
    for i,row in enumerate(out): writer.writerow([i]+[f'{v:.5f}' for v in row])
with open(os.path.join(root,'metrics.json'),'w',encoding='utf-8') as f: json.dump({'models':results,'ensemble_mae':score,'model1_weight':w,'validation_size':len(va),'baseline_previous_mae':.6293},f,indent=2)
print('DONE',output,flush=True)

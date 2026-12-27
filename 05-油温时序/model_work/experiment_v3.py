import os,time,csv,json
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.model_selection import train_test_split
R=os.path.dirname(os.path.abspath(__file__)); torch.set_num_threads(4)
x0=np.load(os.path.join(R,'train_x.npy')); y=np.load(os.path.join(R,'train_y.npy')); xt0=np.load(os.path.join(R,'test_x.npy'))
tr,va=train_test_split(np.arange(len(y)),test_size=.15,random_state=42)
def features(raw):
    x=raw.copy(); mode=x[:,0,4].copy(); age=np.zeros(len(x),np.float32); ages=np.zeros((len(x),168,1),np.float32)
    for t in range(168):
        change=x[:,t,4]!=0
        mode=np.where(change,x[:,t,4],mode); age=np.where(change,0,age+1); x[:,t,4]=mode; ages[:,t,0]=np.minimum(age,168)/168
    vals=x[:,:,[0,1,2,3,5]]; sums=np.concatenate([np.zeros((len(x),1,5),np.float32),np.cumsum(vals,axis=1)],1)
    positions=np.arange(1,169); rolling=[]
    for w in (6,12,24,48):
        starts=np.maximum(0,positions-w); rolling.append((sums[:,positions,:]-sums[:,starts,:]) / np.minimum(positions,w)[None,:,None])
    return np.concatenate([x,*rolling,ages],axis=2).astype('float32')
x=features(x0); xt=features(xt0); del x0,xt0
mu=x[tr].mean((0,1)); sd=x[tr].std((0,1)); sd[sd<1e-6]=1
x=(x-mu)/sd; xt=(xt-mu)/sd; ym=float(y[tr].mean()); ys=float(y[tr].std()); yn=(y-ym)/ys
np.savez(os.path.join(R,'new_normalization.npz'),mu=mu,sd=sd,ym=ym,ys=ys)
class BiGRU(nn.Module):
    def __init__(self):
        super().__init__(); self.rnn=nn.GRU(27,96,2,batch_first=True,bidirectional=True); self.head=nn.Sequential(nn.Linear(192+27,128),nn.SiLU(),nn.Linear(128,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,x):
        h,_=self.rnn(x); return self.head(torch.cat([h[:,72:,:],x[:,72:,:]],2)).squeeze(-1)
class CausalBlock(nn.Module):
    def __init__(self,c,d):
        super().__init__(); self.conv=nn.Conv1d(c,c,5,dilation=d); self.pad=4*d; self.norm=nn.GroupNorm(1,c); self.act=nn.SiLU()
    def forward(self,x):
        z=self.conv(nn.functional.pad(x,(self.pad,0))); return self.act(x+self.norm(z))
class TCN(nn.Module):
    def __init__(self):
        super().__init__(); self.start=nn.Conv1d(27,64,1); self.layers=nn.Sequential(*[CausalBlock(64,2**i) for i in range(6)]); self.head=nn.Sequential(nn.Linear(91,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,x):
        h=self.layers(self.start(x.transpose(1,2))).transpose(1,2); return self.head(torch.cat([h[:,72:,:],x[:,72:,:]],2)).squeeze(-1)
def preds(model,z):
    model.eval(); out=[]
    with torch.no_grad():
        for (a,) in DataLoader(TensorDataset(torch.from_numpy(z)),batch_size=128): out.append(model(a.cuda()).cpu().numpy()*ys+ym)
    return np.concatenate(out)
configs=[('bigru_features',BiGRU,123),('tcn_features',TCN,456)]; report=[]
for name,ctor,seed in configs:
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    m=ctor().cuda(); train=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(yn[tr])),batch_size=128,shuffle=True); val=DataLoader(TensorDataset(torch.from_numpy(x[va]),torch.from_numpy(yn[va])),batch_size=128)
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0001); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=6)
    best=1e9; bestep=0; start=time.time()
    for ep in range(1,131):
        m.train()
        for a,b in train:
            a=a.cuda(); b=b.cuda(); opt.zero_grad(); loss=nn.functional.l1_loss(m(a),b); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1); opt.step()
        m.eval(); total=0; n=0
        with torch.no_grad():
            for a,b in val: total+=(m(a.cuda()).cpu()-b).abs().sum().item(); n+=b.numel()
        score=total/n*ys; sched.step(score)
        if score<best-.0003:
            best=score; bestep=ep; torch.save(m.state_dict(),os.path.join(R,name+'.pt'))
        if ep==1 or ep%5==0: print(name,'epoch',ep,'mae',round(score,5),'best',round(best,5),'bestep',bestep,'sec',round(time.time()-start),flush=True)
        if ep-bestep>=20: break
    m.load_state_dict(torch.load(os.path.join(R,name+'.pt'),weights_only=True)); v=preds(m,x[va]); test=preds(m,xt)
    np.save(os.path.join(R,name+'_val.npy'),v); np.save(os.path.join(R,name+'_test.npy'),test)
    report.append({'model':name,'epoch':bestep,'mae':float(np.abs(v-y[va]).mean())}); print('DONE MODEL',report[-1],flush=True)
    del m; torch.cuda.empty_cache()
oldv=.3*np.load(os.path.join(R,'validation_1.npy'))+.7*np.load(os.path.join(R,'validation_2.npy'))
oldt=.3*np.load(os.path.join(R,'test_pred_1.npy'))+.7*np.load(os.path.join(R,'test_pred_2.npy'))
allv=[oldv]+[np.load(os.path.join(R,n+'_val.npy')) for n,_,_ in configs]
allt=[oldt]+[np.load(os.path.join(R,n+'_test.npy')) for n,_,_ in configs]
options=[]
for i in range(21):
    for j in range(21-i):
        w=np.array([i,j,20-i-j],float)/20; pred=sum(v*t for v,t in zip(allv,w)); options.append((float(np.abs(pred-y[va]).mean()),w))
score,w=min(options,key=lambda z:z[0]); test=sum(t*p for t,p in zip(w,allt)); print('ENSEMBLE',score,w,flush=True)
with open(os.path.join(R,'sample_submission.csv'),encoding='utf-8-sig',newline='') as f: header=next(csv.reader(f))
assert test.shape==(3389,96) and np.isfinite(test).all()
with open(os.path.join(os.path.dirname(R),'submission_v3.csv'),'w',encoding='utf8',newline='') as f:
    writer=csv.writer(f); writer.writerow(header)
    for i,row in enumerate(test): writer.writerow([i]+[f'{v:.5f}' for v in row])
with open(os.path.join(R,'experiments_v3.json'),'w',encoding='utf8') as f: json.dump({'models':report,'mae':score,'weights_existing_bigru_tcn':w.tolist(),'validation':2051,'same_validation_reused':True},f,indent=2)
print('ALL COMPLETE',flush=True)

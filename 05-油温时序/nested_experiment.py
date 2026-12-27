import os,time,csv,json,sys
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.model_selection import KFold,train_test_split
D=os.path.dirname(os.path.abspath(__file__)); W=os.path.join(os.path.dirname(D),'model_work'); torch.set_num_threads(4)
raw=np.load(os.path.join(W,'train_x.npy')); test=np.load(os.path.join(W,'test_x.npy')); y=np.load(os.path.join(W,'train_y.npy'))
def feature(raw,extra):
    x=raw.copy();mode=x[:,0,4].copy();age=np.zeros(len(x),np.float32);ages=np.zeros((len(x),168,1),np.float32)
    for t in range(168):
        ch=x[:,t,4]!=0;mode=np.where(ch,x[:,t,4],mode);age=np.where(ch,0,age+1);x[:,t,4]=mode;ages[:,t,0]=np.minimum(age,168)/168
    if not extra:return x
    vals=x[:,:,[0,1,2,3,5]];sums=np.concatenate([np.zeros((len(x),1,5),np.float32),np.cumsum(vals,axis=1)],1);pos=np.arange(1,169);roll=[]
    for w in (6,12,24,48):
        st=np.maximum(0,pos-w);roll.append((sums[:,pos,:]-sums[:,st,:])/np.minimum(pos,w)[None,:,None])
    return np.concatenate([x,*roll,ages],2).astype('float32')
x6=feature(raw,False);x27=feature(raw,True);t6=feature(test,False);t27=feature(test,True);del raw,test
class GRU(nn.Module):
    def __init__(self,n=6,h=96,extra=False,bi=False,oldhead=False):
        super().__init__();self.extra=extra;self.gru=nn.GRU(12 if extra else n,h,2,batch_first=True,bidirectional=bi);self.head=nn.Sequential(nn.Linear(h*(2 if bi else 1)+(12 if extra else n),128 if not oldhead else 96),nn.SiLU(),nn.Linear(128 if not oldhead else 96,64 if not oldhead else 48),nn.SiLU(),nn.Linear(64 if not oldhead else 48,1))
    def forward(self,x):
        if self.extra:x=torch.cat([x,x[:,:,[0,1,2,3,5]]**2,(x[:,:,0]*x[:,:,4]).unsqueeze(-1)],2)
        h,_=self.gru(x);return self.head(torch.cat([h[:,72:,:],x[:,72:,:]],2)).squeeze(-1)
class Block(nn.Module):
    def __init__(self,d):
        super().__init__();self.conv=nn.Conv1d(64,64,5,dilation=d);self.pad=4*d;self.norm=nn.GroupNorm(1,64);self.act=nn.SiLU()
    def forward(self,x):return self.act(x+self.norm(self.conv(nn.functional.pad(x,(self.pad,0)))))
class TCN(nn.Module):
    def __init__(self):
        super().__init__();self.start=nn.Conv1d(27,64,1);self.layers=nn.Sequential(*[Block(2**i) for i in range(6)]);self.head=nn.Sequential(nn.Linear(91,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,x):
        h=self.layers(self.start(x.transpose(1,2))).transpose(1,2);return self.head(torch.cat([h[:,72:,:],x[:,72:,:]],2)).squeeze(-1)
class Thermal(nn.Module):
    def __init__(self):
        super().__init__();self.drive=nn.Sequential(nn.Linear(6,48),nn.SiLU(),nn.Linear(48,12));self.initial=nn.Sequential(nn.Linear(6,24),nn.SiLU(),nn.Linear(24,12));self.decay=nn.Parameter(torch.linspace(-1.,3.,12));self.head=nn.Sequential(nn.Linear(18,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):
        q=self.drive(x).transpose(1,2);alpha=.5+.499*torch.sigmoid(self.decay);age=torch.arange(168,device=x.device,dtype=x.dtype);p=alpha[:,None]**age[None,:];kernel=((1-alpha)[:,None]*p).flip(1).unsqueeze(1)
        h=nn.functional.conv1d(nn.functional.pad(q,(167,0)),kernel,groups=12);init=self.initial(x[:,0,:]);h=h+init[:,:,None]*alpha[None,:,None]**(age[None,None,:]+1)
        h=h.transpose(1,2);return self.head(torch.cat([h[:,72:,:],x[:,72:,:]],2)).squeeze(-1)
configs=[('gru_extra',lambda:GRU(h=128,extra=True),6,41,.002),('gru',lambda:GRU(),6,73,.002),('bigru',lambda:GRU(n=27,bi=True,oldhead=True),27,123,.0015),('tcn',TCN,27,456,.0015),('gru_features',lambda:GRU(n=27),27,73,.002),('thermal',Thermal,6,888,.0015)]
def predict(m,a,ys,ym):
    m.eval();out=[]
    with torch.no_grad():
        for (z,) in DataLoader(TensorDataset(torch.from_numpy(a)),batch_size=128):out.append(m(z.cuda()).cpu().numpy()*ys+ym)
    return np.concatenate(out)
def choose_weights(pred,target,count,seed):
    rng=np.random.default_rng(seed);n=pred.shape[0];cand=[np.eye(n)[i] for i in range(n)]+[np.ones(n)/n]
    for k in range(count):cand.append(rng.dirichlet(np.full(n,.7)))
    best=(float('inf'),None)
    for w in cand:
        v=np.tensordot(w,pred,axes=1);s=float(np.mean(np.abs(v-target)))
        if s<best[0]:best=(s,w)
    return best
if '--smoke' in sys.argv:
    for name,ctor,n,seed,lr in configs:
        m=ctor().cuda();z=torch.randn(4,168,n,device='cuda');v=m(z);v.abs().mean().backward();print(name,v.shape,flush=True);del m
    sys.exit(0)
oof_base=np.empty_like(y);oof_thermal=np.empty_like(y);oof_aug=np.empty_like(y);ysave=[];fold_reports=[]
kf=KFold(n_splits=3,shuffle=True,random_state=2026)
for fold,(outertrain,outerval) in enumerate(kf.split(y),1):
    train,inner=train_test_split(outertrain,test_size=.15,random_state=42+fold);ym=float(y[train].mean());ys=float(y[train].std());yn=(y-ym)/ys
    norms={}
    for dim,z,t in [(6,x6,t6),(27,x27,t27)]:
        mu=z[train].mean((0,1));sd=z[train].std((0,1));sd[sd<1e-6]=1;norms[dim]=((z-mu)/sd,(t-mu)/sd)
    inners=[];outers=[];tests=[];modelreports=[]
    for name,ctor,dim,seed,lr in configs:
        print('START fold',fold,'model',name,flush=True);torch.manual_seed(seed+fold);torch.cuda.manual_seed_all(seed+fold);np.random.seed(seed+fold);z,zt=norms[dim]
        m=ctor().cuda();opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.0001);sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=5)
        batch=128 if name in ('bigru','tcn','thermal') else 256
        dl=DataLoader(TensorDataset(torch.from_numpy(z[train]),torch.from_numpy(yn[train])),batch_size=batch,shuffle=True);vl=DataLoader(TensorDataset(torch.from_numpy(z[inner]),torch.from_numpy(yn[inner])),batch_size=128)
        best=1e9;bestep=0;start=time.time();checkpoint=os.path.join(D,f'fold{fold}_{name}.pt')
        for ep in range(1,101):
            m.train()
            for a,b in dl:
                a=a.cuda();b=b.cuda();opt.zero_grad();loss=nn.functional.l1_loss(m(a),b);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            m.eval();s=0;n=0
            with torch.no_grad():
                for a,b in vl:s+=(m(a.cuda()).cpu()-b).abs().sum().item();n+=b.numel()
            score=s/n*ys;sch.step(score)
            if score<best-.0005:best=score;bestep=ep;torch.save(m.state_dict(),checkpoint)
            if ep==1 or ep%10==0:print('fold',fold,name,'epoch',ep,'inner',round(score,4),'best',round(best,4),'at',bestep,'sec',round(time.time()-start),flush=True)
            if ep-bestep>=15:break
        m.load_state_dict(torch.load(checkpoint,weights_only=True));inn=predict(m,z[inner],ys,ym);out=predict(m,z[outerval],ys,ym);tp=predict(m,zt,ys,ym)
        inners.append(inn);outers.append(out);tests.append(tp);modelreports.append({'name':name,'epoch':bestep,'inner_mae':float(np.abs(inn-y[inner]).mean()),'outer_mae':float(np.abs(out-y[outerval]).mean())});print('END fold',fold,modelreports[-1],flush=True)
        del m;torch.cuda.empty_cache()
    inners=np.stack(inners);outers=np.stack(outers);tests=np.stack(tests)
    bs,bw=choose_weights(inners[:5],y[inner],80,fold);ascore,aw=choose_weights(inners,y[inner],120,fold)
    base=np.tensordot(bw,outers[:5],axes=1);aug=np.tensordot(aw,outers,axes=1);oof_base[outerval]=base;oof_aug[outerval]=aug;oof_thermal[outerval]=outers[5]
    ysave.append(np.tensordot(aw,tests,axes=1));report={'fold':fold,'train':len(train),'inner':len(inner),'outer':len(outerval),'models':modelreports,'base_weights':bw.tolist(),'augmented_weights':aw.tolist(),'base_inner':bs,'aug_inner':ascore,'base_outer':float(np.abs(base-y[outerval]).mean()),'thermal_outer':float(np.abs(outers[5]-y[outerval]).mean()),'aug_outer':float(np.abs(aug-y[outerval]).mean())};fold_reports.append(report)
    print('FOLD COMPLETE',json.dumps(report),flush=True)
    with open(os.path.join(D,'fold_reports.json'),'w') as f:json.dump(fold_reports,f,indent=2)
    np.savez_compressed(os.path.join(D,f'fold{fold}_oof.npz'),indices=outerval,base=base,thermal=outers[5],aug=aug,test=np.tensordot(aw,tests,axes=1))
np.savez_compressed(os.path.join(D,'all_oof.npz'),base=oof_base,thermal=oof_thermal,aug=oof_aug)
result=np.mean(ysave,axis=0); summary={'folds':fold_reports,'base_oof_mae':float(np.abs(oof_base-y).mean()),'thermal_oof_mae':float(np.abs(oof_thermal-y).mean()),'aug_oof_mae':float(np.abs(oof_aug-y).mean())}
with open(os.path.join(D,'summary.json'),'w') as f:json.dump(summary,f,indent=2)
with open(os.path.join(W,'sample_submission.csv'),encoding='utf-8-sig',newline='') as f:header=next(csv.reader(f))
with open(os.path.join(os.path.dirname(D),'submission_nested_cv.csv'),'w',encoding='utf8',newline='') as f:
    wr=csv.writer(f);wr.writerow(header)
    for i,row in enumerate(result):wr.writerow([i]+[f'{a:.5f}' for a in row])
print('ALL DONE base',summary['base_oof_mae'],'thermal',summary['thermal_oof_mae'],'aug',summary['aug_oof_mae'],flush=True)

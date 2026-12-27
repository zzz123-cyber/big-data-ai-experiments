import os,time,csv,json
import numpy as np,torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.model_selection import train_test_split
R=os.path.dirname(os.path.abspath(__file__));torch.set_num_threads(4)
raw=np.load(os.path.join(R,'train_x.npy'));test=np.load(os.path.join(R,'test_x.npy')); y=np.load(os.path.join(R,'train_y.npy')); tr,va=train_test_split(np.arange(len(y)),test_size=.15,random_state=42)
def features(raw):
    x=raw.copy();mode=x[:,0,4].copy();age=np.zeros(len(x),np.float32);ages=np.zeros((len(x),168,1),np.float32)
    for t in range(168):
        ch=x[:,t,4]!=0;mode=np.where(ch,x[:,t,4],mode);age=np.where(ch,0,age+1);x[:,t,4]=mode;ages[:,t,0]=np.minimum(age,168)/168
    vals=x[:,:,[0,1,2,3,5]]; sums=np.concatenate([np.zeros((len(x),1,5),np.float32),np.cumsum(vals,axis=1)],1);pos=np.arange(1,169);roll=[]
    for w in (6,12,24,48):
        st=np.maximum(0,pos-w);roll.append((sums[:,pos,:]-sums[:,st,:])/np.minimum(pos,w)[None,:,None])
    return np.concatenate([x,*roll,ages],2).astype('float32')
x=features(raw);xt=features(test);mu=x[tr].mean((0,1));sd=x[tr].std((0,1));sd[sd<1e-6]=1;x=(x-mu)/sd;xt=(xt-mu)/sd;ym=float(y[tr].mean());ys=float(y[tr].std());yn=(y-ym)/ys
class Net(nn.Module):
    def __init__(self):
        super().__init__();self.gru=nn.GRU(27,96,2,batch_first=True);self.head=nn.Sequential(nn.Linear(123,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,x):
        h,_=self.gru(x);return self.head(torch.cat([h[:,72:,:],x[:,72:,:]],2)).squeeze(-1)
torch.manual_seed(73);torch.cuda.manual_seed_all(73);m=Net().cuda();opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001);sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=7)
train=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(yn[tr])),batch_size=256,shuffle=True);val=DataLoader(TensorDataset(torch.from_numpy(x[va]),torch.from_numpy(yn[va])),batch_size=256);best=1e9;be=0;start=time.time()
for ep in range(1,131):
    m.train()
    for a,b in train:
        a=a.cuda();b=b.cuda();opt.zero_grad();loss=nn.functional.l1_loss(m(a),b);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    m.eval();s=0;n=0
    with torch.no_grad():
        for a,b in val:s+=(m(a.cuda()).cpu()-b).abs().sum().item();n+=b.numel()
    score=s/n*ys;sch.step(score)
    if score<best-.0003:best=score;be=ep;torch.save(m.state_dict(),os.path.join(R,'gru_features.pt'))
    if ep==1 or ep%5==0:print('gru_features epoch',ep,'mae',round(score,5),'best',round(best,5),'bestep',be,'sec',round(time.time()-start),flush=True)
    if ep-be>=20:break
m.load_state_dict(torch.load(os.path.join(R,'gru_features.pt'),weights_only=True));m.eval()
def pred(a):
    out=[]
    with torch.no_grad():
        for (z,) in DataLoader(TensorDataset(torch.from_numpy(a)),batch_size=256):out.append(m(z.cuda()).cpu().numpy()*ys+ym)
    return np.concatenate(out)
v=pred(x[va]);p=pred(xt);np.save(os.path.join(R,'gru_features_val.npy'),v);np.save(os.path.join(R,'gru_features_test.npy'),p)
old=.3*np.load(os.path.join(R,'validation_1.npy'))+.7*np.load(os.path.join(R,'validation_2.npy'));oldtest=.3*np.load(os.path.join(R,'test_pred_1.npy'))+.7*np.load(os.path.join(R,'test_pred_2.npy'))
v3=.75*old+.05*np.load(os.path.join(R,'bigru_features_val.npy'))+.2*np.load(os.path.join(R,'tcn_features_val.npy'))
p3=.75*oldtest+.05*np.load(os.path.join(R,'bigru_features_test.npy'))+.2*np.load(os.path.join(R,'tcn_features_test.npy'))
opts=[(float(np.abs((1-w)*v3+w*v-y[va]).mean()),float(w)) for w in np.linspace(0,.5,11)];score,w=min(opts);result=(1-w)*p3+w*p
with open(os.path.join(R,'sample_submission.csv'),encoding='utf-8-sig',newline='') as f:head=next(csv.reader(f))
with open(os.path.join(os.path.dirname(R),'submission_v4.csv'),'w',encoding='utf8',newline='') as f:
    writer=csv.writer(f);writer.writerow(head)
    for i,row in enumerate(result):writer.writerow([i]+[f'{x:.5f}' for x in row])
with open(os.path.join(R,'gru_features_results.json'),'w',encoding='utf8') as f:json.dump({'single_mae':float(np.abs(v-y[va]).mean()),'best_epoch':be,'new_ensemble_mae':score,'weight_gru_features':w},f,indent=2)
print('DONE single',best,'ensemble',score,'weight',w,flush=True)

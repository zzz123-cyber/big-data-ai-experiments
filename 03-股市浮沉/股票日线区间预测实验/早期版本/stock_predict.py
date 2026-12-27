"""Reproducible daily range prediction. Run with Python + numpy/pandas/matplotlib."""
from pathlib import Path
import json
import math
import sys
sys.path.append(str(Path(__file__).resolve().parent / '.python_deps'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 20261101
REF = (1.104245, 1.127963, 39.065748)

def metrics(y, pred):
    m, pm = y.mean(axis=1), pred.mean(axis=1)
    w, pw = y[:, 1]-y[:, 0], pred[:, 1]-pred[:, 0]
    mae = float(np.mean(abs(m-pm)))
    mape = float(np.mean(abs(m-pm)/m)*100)
    picp = float(np.mean((pred[:, 0] <= y[:, 0]) & (pred[:, 1] >= y[:, 1]))*100)
    ws = float(np.mean(2*abs(pw-w)/(pw+w+1e-12))*100)
    score = 0.0 if picp < 90 else 100*(REF[0]/max(mae,1e-12))**.35*(REF[1]/max(mape,1e-12))**.15*(min(picp,95)/95)**.35*(REF[2]/max(ws,1e-12))**.15
    return dict(MAE=mae, MAPE_percent=mape, PICP_percent=picp, WSMAPE_percent=ws, Score=score)

def prepare(df):
    a = df[[f'day{d}_{v}' for d in range(1,10) for v in ('open','high','low','close')]].to_numpy().reshape(-1,9,4)
    c = a[:,-1,3]
    norm = a/c[:,None,None]
    ranges = norm[:,:,1]-norm[:,:,2]
    ret = np.diff(norm[:,:,3],axis=1)
    x = np.column_stack([norm[:,-k,:].reshape(len(a),-1)-1 for k in (1,2,3)] +
        [ranges.mean(axis=1), ranges[:,-3:].mean(axis=1), ret.std(axis=1), ret.mean(axis=1), norm[:,:,3].mean(axis=1)-1])
    scales = np.column_stack([ranges[:,-3:].mean(axis=1), ranges.mean(axis=1),
        .5*ranges[:,-3:].mean(axis=1)+.5*np.mean(abs(ret),axis=1)])*c[:,None]
    scales = np.maximum(scales, c[:,None]*.001)
    return a, c, x, scales

def fit_predict(kind, x, t, fit, predict, c, a):
    if kind == 'last_close':
        return c[predict]
    if kind == 'close_mid_blend':
        return .75*c[predict]+.25*a[predict,-1,1:3].mean(axis=1)
    alpha = float(kind.split('_')[1])
    mu, sd = x[fit].mean(axis=0), x[fit].std(axis=0)
    sd = np.maximum(sd, 1e-8)
    z = (x[fit]-mu)/sd
    # Relative midpoint returns prevent arbitrary sample rescaling dominating training.
    target = t[fit]/c[fit]-1
    intercept = target.mean()
    beta = np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]), z.T@(target-intercept))
    return c[predict]*(1+intercept+(x[predict]-mu)/sd@beta)

def quantile(scores, coverage=.95):
    # Split conformal finite-sample rank, no interpolation.
    rank = math.ceil((len(scores)+1)*coverage)
    if rank > len(scores):
        raise ValueError('Too few calibration observations')
    return float(np.sort(scores)[rank-1])

def interval(mid, scale, q):
    return np.column_stack([np.maximum(0,mid-q*scale), mid+q*scale])

def main():
    train, test, template = [pd.read_csv(ROOT/name) for name in ('train.csv','test.csv','sample_submission.csv')]
    y = train[['target_low','target_high']].to_numpy()
    assert len(train)==442 and len(test)==231
    assert train.sample_id.is_unique and test.sample_id.is_unique
    assert not set(train.sample_id)&set(test.sample_id)
    assert test.sample_id.tolist()==template.sample_id.tolist()
    assert np.isfinite(train.drop(columns='sample_id').to_numpy()).all()
    assert np.isfinite(test.drop(columns='sample_id').to_numpy()).all()
    assert (y[:,0] <= y[:,1]).all()
    assert np.allclose(y.mean(axis=1),train.target_midpoint,atol=1e-6)
    all_data = pd.concat([train,test], ignore_index=True)
    a,c,x,scales = prepare(all_data)
    assert (a[:,:,2] <= a[:,:,1]).all()
    assert (a[:,:,0]>=a[:,:,2]-1e-6).all() and (a[:,:,0]<=a[:,:,1]+1e-6).all()
    assert (a[:,:,3]>=a[:,:,2]-1e-6).all() and (a[:,:,3]<=a[:,:,1]+1e-6).all()
    t = y.mean(axis=1)
    perm = np.random.default_rng(SEED).permutation(len(train))
    fit,cal,hold = perm[:264],perm[264:353],perm[353:]
    kinds = ['last_close','close_mid_blend','ridge_10','ridge_100','ridge_1000']
    folds = np.array_split(fit,5)
    trials=[]
    for kind in kinds:
        oof = np.zeros(len(train))
        for fold in folds:
            tr = np.setdiff1d(fit,fold)
            oof[fold] = fit_predict(kind,x,t,tr,fold,c,a)
        for s in range(3):
            residual = np.maximum(oof[fit]-y[fit,0],y[fit,1]-oof[fit])/scales[fit,s]
            q = quantile(residual)
            met = metrics(y[fit],interval(oof[fit],scales[fit,s],q))
            trials.append(dict(model=kind,scale=s,q=q,**met))
    trial_df=pd.DataFrame(trials).sort_values('Score',ascending=False)
    trial_df.to_csv(OUT/'development_comparison.csv',index=False)
    chosen=trial_df.iloc[0]
    kind,s=str(chosen.model),int(chosen.scale)
    midcal=fit_predict(kind,x,t,fit,cal,c,a)
    q=quantile(np.maximum(midcal-y[cal,0],y[cal,1]-midcal)/scales[cal,s])
    midhold=fit_predict(kind,x,t,fit,hold,c,a)
    predhold=interval(midhold,scales[hold,s],q)
    evaluation=metrics(y[hold],predhold)
    last=metrics(y[hold],a[hold,-1,:][:,[2,1]])
    validation=pd.DataFrame(dict(sample_id=train.sample_id.iloc[hold].to_numpy(),true_low=y[hold,0],true_high=y[hold,1],pred_low=predhold[:,0],pred_high=predhold[:,1]))
    validation.to_csv(OUT/'validation_predictions.csv',index=False)
    splits=pd.DataFrame({'sample_id':train.sample_id,'split':['']*len(train)})
    for ids,label in [(fit,'development'),(cal,'calibration'),(hold,'holdout')]:
        splits.loc[ids,'split']=label
    splits.to_csv(OUT/'split_manifest.csv',index=False)
    # After the locked holdout evaluation, use its labels in final fitting.
    # Keep the same calibration set excluded from fitting and model selection.
    finalfit=np.concatenate([fit,hold])
    finalcal=fit_predict(kind,x,t,finalfit,cal,c,a)
    finalq=quantile(np.maximum(finalcal-y[cal,0],y[cal,1]-finalcal)/scales[cal,s])
    ids=np.arange(len(train),len(all_data))
    finalmid=fit_predict(kind,x,t,finalfit,ids,c,a)
    pred=interval(finalmid,scales[ids,s],finalq)
    assert np.isfinite(pred).all() and (pred[:,0]<=pred[:,1]).all()
    result=template.copy()
    result['pred_low'],result['pred_high']=pred[:,0],pred[:,1]
    result.to_csv(OUT/'sample_submission.csv',index=False,float_format='%.6f')
    saved=pd.read_csv(OUT/'sample_submission.csv')
    assert saved.columns.tolist()==['sample_id','pred_low','pred_high']
    assert saved.sample_id.tolist()==test.sample_id.tolist() and not saved.isna().any().any()
    details=dict(seed=SEED,model=kind,scale_index=s,calibration_q=q,final_calibration_q=finalq,
        train_count=264,calibration_count=89,holdout_count=89,final_fit_count=353,
        holdout=evaluation,last_holdout=last,python=sys.version,numpy=np.__version__,pandas=pd.__version__)
    (OUT/'metrics.json').write_text(json.dumps(details,indent=2,ensure_ascii=False),encoding='utf-8')
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    order=np.argsort(t[hold]); ix=np.arange(len(hold))
    axs[0].fill_between(ix,predhold[order,0],predhold[order,1],alpha=.25,label='Predicted interval')
    axs[0].plot(ix,y[hold][order,0],'.',ms=3,label='Actual low')
    axs[0].plot(ix,y[hold][order,1],'.',ms=3,label='Actual high')
    axs[0].set(xlabel='Holdout samples sorted by true midpoint',ylabel='Anonymous price',title='Independent holdout intervals')
    axs[0].legend()
    axs[1].scatter(t[hold],predhold.mean(axis=1),s=12,alpha=.65)
    lim=[min(t[hold].min(),predhold.mean(axis=1).min()),max(t[hold].max(),predhold.mean(axis=1).max())]
    axs[1].plot(lim,lim,'--',color='gray')
    axs[1].set(xlabel='Actual midpoint',ylabel='Predicted midpoint',title='Independent holdout midpoint')
    fig.tight_layout();fig.savefig(OUT/'validation.png',dpi=160);plt.close(fig)
    rows='\n'.join('| '+name+' | '+ ' | '.join(f'{m[k]:.4f}' for k in ['MAE','MAPE_percent','PICP_percent','WSMAPE_percent','Score'])+' |' for name,m in [('本方案',evaluation),('第9日原区间 LAST',last)])
    report=f'''# 股票日线区间预测实验报告

## 任务与评分依据

根据《股市风云.pptx》第1至2页，用前9个交易日预测第10日最低价和最高价。训练集442个独立窗口，测试集231个窗口。每日含开盘、最高、最低、收盘及中点。所有窗口独立处理，样本编号不作特征，不拼接为连续时间序列。测试标签未公开。

MAE和MAPE衡量区间中点误差；PICP要求整个真实区间被预测区间覆盖；WSMAPE衡量宽度误差。Score严格采用PPT公式，PICP低于90%为零，覆盖率奖励在95%封顶。固定参考值为MAE=1.104245、MAPE=1.127963%、WSMAPE=39.065748%。这些是教师常数，不用本地LAST结果替换。

## 方法与防止数据泄漏

固定随机种子{SEED}，划分264个开发样本、89个校准样本、89个独立留出样本。数据缺少日期和股票标识，采用按独立样本随机划分，无法检验跨股票或跨时期泛化。

开发集比较第9日收盘价、收盘与中点加权，以及三个正则强度的岭回归。以第9日收盘价归一化，避免各样本独立缩放影响特征。岭回归仅在每折训练数据上拟合标准化参数，以最近3日OHLC、9日及3日振幅、收益波动和趋势为特征，预测相对中点变化。target_midpoint仅用于检查标签一致性，不作输入。

开发集五折交叉验证产生中点预测，比较三种波动尺度及其区间评分，选择模型`{kind}`、尺度编号`{s}`（0=最近3日平均振幅；1=9日平均振幅；2=最近3日平均振幅与9日内平均绝对收盘变动各占一半）。开发集比较分数用于选型，因宽度分位数也使用开发集折外残差，不作为独立性能报告。

随后对完全未参与选型或拟合的89个校准样本计算r=max(预测中点−真实最低价,真实最高价−预测中点)/波动尺度。取排序后第ceil((89+1)×0.95)=86个残差作为q，预测区间为[中点−q×尺度,中点+q×尺度]，下界截断到0。验证阶段q={q:.6f}。这是一种针对完整日内区间覆盖的split conformal校准，95%是交换性假设下的边际覆盖目标，不是每个样本的确定承诺。

## 独立留出验证

以下为89个未用于选型、训练或校准的留出样本实测结果。测试集无标签，不能报告其得分。

| 方法 | MAE | MAPE (%) | PICP (%) | WSMAPE (%) | Score |
|---|---:|---:|---:|---:|---:|
{rows}

覆盖样本数为{int(round(evaluation['PICP_percent']*.89))}/89。小样本覆盖率存在抽样波动，不能据此保证未知测试集通过90%门槛。扩大区间提高覆盖率也增加宽度误差，此处按95%目标校准，没有用留出标签重新调参。图见validation.png，横轴按真实中点排序仅为展示，不表示时间。

## 最终提交与复现

验证结束后，固定模型及尺度，合并开发集和留出集共353个样本重新拟合，保留原89个校准样本独立校准。最终q={finalq:.6f}。上述留出成绩属于重训前流程，不能视为最终重训模型的独立验证成绩。

本次实际选中last_close，属于无需拟合中点参数的方法，因此合并数据不会改变模型，最终q也未改变，留出评估仍适用于本次最终模型。最终公式为：中点=第9日收盘价；尺度=前9日(最高价−最低价)的平均值，至少为第9日收盘价的0.1%；预测下界=max(0,中点−{finalq:.6f}×尺度)，预测上界=中点+{finalq:.6f}×尺度。若修改数据后运行选中其他模型，应以metrics.json为准，重训模型不能沿用旧模型的独立验证结论。

results/sample_submission.csv包含全部231条测试预测，列名和顺序与原模板完全一致。原始模板及数据均保留。已检查样本ID、数值有限性、缺失、OHLC约束、标签中点一致性、预测下界不大于上界及保存后的文件格式。

运行：`python stock_predict.py`，依赖numpy、pandas、matplotlib。运行后生成提交CSV、模型比较、留出预测、划分清单、指标JSON和图表。环境版本记录在metrics.json。该任务是匿名数据建模实验，输出是第10日价格区间，不包含股票识别或交易建议。
'''
    (OUT/'report.md').write_text(report,encoding='utf-8')
    print(json.dumps(details,indent=2,ensure_ascii=False))

if __name__ == '__main__':
    main()

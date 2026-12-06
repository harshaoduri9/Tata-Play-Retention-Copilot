"""Subscriber segmentation, next-cycle spend regression and risk ranking."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,r2_score,mean_absolute_error,mean_squared_error
from sklearn.model_selection import train_test_split,GridSearchCV,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,Ridge,Lasso
import joblib
ROOT=Path(__file__).resolve().parent.parent
CLUSTER_COLS=['tenure_months','hours_watched_per_week','monthly_recharge_inr']
SPEND_FEATURES=['monthly_recharge_inr','tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d']

def run():
    """Fit clusters and regressors, then write segment and top-15 risk CSV outputs."""
    out=ROOT/'outputs'; out.mkdir(exist_ok=True); partc=out/'part_c'; partc.mkdir(exist_ok=True); s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); scores=pd.read_csv(out/'test_scores.csv')
    scaler=StandardScaler(); Z=scaler.fit_transform(s[CLUSTER_COLS]); curves=[]; km_by={}
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(Z); km_by[k]=km
        curves.append({'k':k,'inertia':float(km.inertia_),'silhouette':float(silhouette_score(Z,km.labels_))})
    k=4; km=km_by[k]; seg=s[['subscriber_id']].copy(); seg['cluster']=km.labels_
    profiles=s.join(seg.cluster).groupby('cluster').agg(size=('subscriber_id','size'),mean_tenure=('tenure_months','mean'),mean_hours=('hours_watched_per_week','mean'),mean_monthly_recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean')).reset_index()
    at_risk=int(profiles.loc[profiles.churn_rate.idxmax(),'cluster']); premium=int(profiles.loc[profiles.mean_monthly_recharge.idxmax(),'cluster'])
    names={row.cluster:('At-Risk — New & Unsettled' if row.cluster==at_risk else ('Premium — High Value Viewers' if row.cluster==premium else f"Established Segment {int(row.cluster)}")) for row in profiles.itertuples()}
    seg['segment_name']=seg.cluster.map(names); seg[['subscriber_id','segment_id','segment_name']]=seg[['subscriber_id','cluster','segment_name']]; seg[['subscriber_id','segment_id','segment_name']].to_csv(out/'segments.csv',index=False); seg[['subscriber_id','segment_id','segment_name']].to_csv(partc/'segments.csv',index=False)
    new=np.array([[4,15,520]]); zn=scaler.transform(new); dist=np.linalg.norm(km.cluster_centers_-zn,axis=1); nearest=int(np.argmin(dist)); predict=int(km.predict(zn)[0]); assert nearest==predict
    corr=s[['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched']].corr()
    pairs=[{'left':a,'right':b,'correlation':float(corr.loc[a,b])} for i,a in enumerate(corr.columns) for b in corr.columns[i+1:] if abs(corr.loc[a,b])>.9]
    stays=s[s.churned.eq(0)].dropna(subset=['next_cycle_recharge_inr']).copy(); X=stays[SPEND_FEATURES]; y=stays.next_cycle_recharge_inr
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    def pipe(est): return Pipeline([('scale',StandardScaler()),('model',est)])
    linear=pipe(LinearRegression()).fit(Xtr,ytr)
    ridge_grid=GridSearchCV(pipe(Ridge()),{'model__alpha':[.001,.01,.1,.5,1,2,3,10,30,100]},cv=5,scoring='r2',n_jobs=-1).fit(Xtr,ytr)
    lasso_grid=GridSearchCV(pipe(Lasso(max_iter=10000)),{'model__alpha':[.001,.01,.1,.5,1,2,3,10,30,100]},cv=5,scoring='r2',n_jobs=-1).fit(Xtr,ytr)
    linear_cv=cross_val_score(pipe(LinearRegression()),Xtr,ytr,cv=5,scoring='r2')
    regs={'linear':(linear,None,float(np.mean(linear_cv))),'ridge':(ridge_grid.best_estimator_,ridge_grid.best_params_,ridge_grid.best_score_),'lasso':(lasso_grid.best_estimator_,lasso_grid.best_params_,lasso_grid.best_score_)}
    reg_results={}
    for label,(model,params,cvscore) in regs.items():
        pred=model.predict(Xte); reg_results[label]={'params':params,'cv_r2':None if cvscore is None else float(cvscore),'test_r2':float(r2_score(yte,pred)),'mae':float(mean_absolute_error(yte,pred)),'rmse':float(np.sqrt(mean_squared_error(yte,pred)))}
    lasso=lasso_grid.best_estimator_.named_steps['model']; zeros=[f for f,v in zip(SPEND_FEATURES,lasso.coef_) if v==0]
    # Stability coefficient of standardized hours coefficient over the required 80% subsamples.
    coefs={'linear':[],'ridge30':[]}
    for seed in range(5):
        xs=Xtr.sample(frac=.8,random_state=seed); ys=ytr.loc[xs.index]
        for label,est in [('linear',LinearRegression()),('ridge30',Ridge(alpha=30))]:
            fit=pipe(est).fit(xs,ys); coefs[label].append(float(fit.named_steps['model'].coef_[SPEND_FEATURES.index('hours_watched_per_week')]))
    stability={key:{'values':vals,'population_std':float(np.std(vals,ddof=0))} for key,vals in coefs.items()}
    best_ridge=ridge_grid.best_estimator_; joblib.dump(best_ridge,out/'spend_model.joblib'); joblib.dump(best_ridge,partc/'spend_model.joblib')
    # Part B held-out IDs: predict spend using the spend model, merge segment and risk probabilities.
    score_ids=scores[['subscriber_id','churn_probability','churned']].copy(); requested=s[s.subscriber_id.isin(score_ids.subscriber_id)].set_index('subscriber_id').loc[score_ids.subscriber_id]
    spend=best_ridge.predict(requested[SPEND_FEATURES]); risk=score_ids.copy(); risk['predicted_next_recharge_inr']=spend; risk['revenue_at_risk_inr']=risk.churn_probability*risk.predicted_next_recharge_inr
    risk=risk.merge(seg[['subscriber_id','segment_name']],on='subscriber_id').sort_values('revenue_at_risk_inr',ascending=False).head(15)
    risk[['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']].to_csv(out/'retention_priority.csv',index=False); risk[['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']].to_csv(partc/'retention_priority.csv',index=False)
    summary={'kmeans':curves,'chosen_k':k,'profiles':profiles.to_dict('records'),'segment_names':{str(a):b for a,b in names.items()},'new_assignment':{'scaled':zn.tolist()[0],'distances':dist.tolist(),'nearest_cluster':nearest,'predicted_cluster':predict,'nearest_name':names[nearest]},'correlation':corr.to_dict(),'high_correlations':pairs,'spend_split':{'train':len(Xtr),'test':len(Xte)},'regressions':reg_results,'lasso_zero':zeros,'stability':stability,'priority':{'rows':len(risk),'risk_sum':float(risk.revenue_at_risk_inr.sum()),'actual_churners':int(risk.churned.sum()),'records':risk.to_dict('records')}}
    print('Part C K=4 segments',len(seg),'top15 churned',int(risk.churned.sum()),'risk',round(risk.revenue_at_risk_inr.sum()))
if __name__=='__main__':run()

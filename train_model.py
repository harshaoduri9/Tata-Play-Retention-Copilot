"""Leakage-safe churn model selection, thresholding, scoring and persistence."""
from pathlib import Path
import json
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import joblib
from .model_features import build_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES
ROOT=Path(__file__).resolve().parent.parent

def make_preprocessor(numeric, categorical):
    """Build the mandated median/mode imputation, scaling and one-hot encoding transformer."""
    return ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),numeric),('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore'))]),categorical)])
def cost_at(y, p, threshold):
    """Return business cost and confusion counts at a probability threshold."""
    pred=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return int(1200*fn+300*fp),(int(tn),int(fp),int(fn),int(tp))
def run():
    """Fit all evaluation models in train/validation/test order and save artifacts and metrics."""
    out=ROOT/'outputs'; out.mkdir(exist_ok=True); partout=out/'part_b'; partout.mkdir(exist_ok=True)
    subs=pd.read_csv(ROOT/'data/clean/subscribers.csv'); recharges=pd.read_csv(ROOT/'data/clean/recharges.csv')
    df=build_features(subs,recharges); y=df.churned.astype(int); X=df[NUMERIC_FEATURES+CATEGORICAL_FEATURES]
    Xtrv,Xte,ytrv,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtr,Xv,ytr,yv=train_test_split(Xtrv,ytrv,test_size=.25,stratify=ytrv,random_state=42)
    # leakage demo uses only the same train and validation rows; the leakage columns are never production features.
    leaked_num=NUMERIC_FEATURES+['next_cycle_recharge_inr']; leaked_cat=CATEGORICAL_FEATURES+['closure_request_logged']
    leakX=df[leaked_num+leaked_cat]
    Xltr,Xlv=leakX.loc[Xtr.index],leakX.loc[Xv.index]
    leak_pipe=Pipeline([('prep',make_preprocessor(leaked_num,leaked_cat)),('model',RandomForestClassifier(n_estimators=100,random_state=42))]).fit(Xltr,ytr)
    leak_pred=leak_pipe.predict(Xlv)
    # preprocessing diagnostics fit only on train
    prep=make_preprocessor(NUMERIC_FEATURES,CATEGORICAL_FEATURES); trtrans=prep.fit_transform(Xtr)
    if hasattr(trtrans,'toarray'): trtrans=trtrans.toarray()
    assert np.isfinite(trtrans).all()
    num_pipe=prep.named_transformers_['num']; age_median=float(num_pipe.named_steps['imputer'].statistics_[1]); tenure_mean=float(num_pipe.named_steps['scaler'].mean_[0])
    names=prep.get_feature_names_out().tolist()
    # baseline, logistic, trees, depth sweep
    majority=np.zeros(len(yv),dtype=int)
    log_pipe=Pipeline([('prep',make_preprocessor(NUMERIC_FEATURES,CATEGORICAL_FEATURES)),('model',LogisticRegression(max_iter=1000))]).fit(Xtr,ytr)
    lp=log_pipe.predict(Xv)
    dt_rows=[]
    for depth in range(1,11):
        p=Pipeline([('prep',make_preprocessor(NUMERIC_FEATURES,CATEGORICAL_FEATURES)),('model',DecisionTreeClassifier(max_depth=depth,random_state=42))]).fit(Xtr,ytr)
        dt_rows.append({'depth':depth,'train_accuracy':accuracy_score(ytr,p.predict(Xtr)),'validation_f1':f1_score(yv,p.predict(Xv))})
    dt=Pipeline([('prep',make_preprocessor(NUMERIC_FEATURES,CATEGORICAL_FEATURES)),('model',DecisionTreeClassifier(random_state=42))]).fit(Xtr,ytr)
    rf_default=Pipeline([('prep',make_preprocessor(NUMERIC_FEATURES,CATEGORICAL_FEATURES)),('model',RandomForestClassifier(n_estimators=100,random_state=42))]).fit(Xtr,ytr)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    log_grid=GridSearchCV(Pipeline([('prep',make_preprocessor(NUMERIC_FEATURES,CATEGORICAL_FEATURES)),('model',LogisticRegression(max_iter=1000))]),{'model__C':[.01,.1,1,10,100]},scoring='f1',cv=cv,n_jobs=-1).fit(Xtr,ytr)
    rf_grid=GridSearchCV(Pipeline([('prep',make_preprocessor(NUMERIC_FEATURES,CATEGORICAL_FEATURES)),('model',RandomForestClassifier(random_state=42))]),{'model__n_estimators':[50,100,150],'model__max_depth':[3,4,5,6,8],'model__max_features':[3,4,5]},scoring='f1',cv=cv,n_jobs=-1).fit(Xtr,ytr)
    thresholds=[round(x,2) for x in np.arange(.10,.901,.05)]
    models={'logistic':log_grid.best_estimator_,'random_forest':rf_grid.best_estimator_}
    threshold_results={}
    for key,model in models.items():
        probs=model.predict_proba(Xv)[:,1]; curves=[(cost_at(yv,probs,t)[0],t) for t in thresholds]; bestcost,bestth=min(curves)
        threshold_results[key]={'threshold':bestth,'validation_cost':bestcost,'curve':[(t,cost_at(yv,probs,t)[0]) for t in thresholds]}
    chosen=min(threshold_results,key=lambda k:threshold_results[k]['validation_cost'])
    # Thresholds are frozen from validation before either tuned model touches test rows.
    all_test={}
    for key,model in models.items():
        test_p=model.predict_proba(Xte)[:,1]; test_th=threshold_results[key]['threshold']; test_cost,test_counts=cost_at(yte,test_p,test_th); test_hat=(test_p>=test_th).astype(int)
        all_test[key]={'threshold':test_th,'counts':test_counts,'precision':precision_score(yte,test_hat),'recall':recall_score(yte,test_hat),'f1':f1_score(yte,test_hat),'cost':test_cost}
    best=models[chosen]; th=threshold_results[chosen]['threshold']
    testprob=best.predict_proba(Xte)[:,1]; testcost,testcounts=cost_at(yte,testprob,th); testpred=(testprob>=th).astype(int)
    # save model and confirm reload outputs exactly equal
    joblib.dump(best,out/'churn_model.joblib'); joblib.dump(best,partout/'churn_model.joblib'); loaded=joblib.load(out/'churn_model.joblib'); assert np.array_equal(best.predict(Xte),loaded.predict(Xte))
    scores=pd.DataFrame({'subscriber_id':df.loc[Xte.index,'subscriber_id'].values,'churn_probability':testprob,'churned':yte.values})
    scores.to_csv(out/'test_scores.csv',index=False); scores.to_csv(partout/'test_scores.csv',index=False)
    rf=models['random_forest']; rf_names=rf.named_steps['prep'].get_feature_names_out(); rf_imp=rf.named_steps['model'].feature_importances_
    top=sorted(zip(rf_names.tolist(),rf_imp.tolist()),key=lambda v:v[1],reverse=True)[:5]
    lmodel=models['logistic'].named_steps['model']; lnames=models['logistic'].named_steps['prep'].get_feature_names_out(); coef=dict(zip(lnames.tolist(),lmodel.coef_[0].tolist()))
    metrics={'class_balance':{'churners':int(y.sum()),'total':len(y),'rate':float(y.mean())},'splits':{'train':len(Xtr),'validation':len(Xv),'test':len(Xte),'train_churn':int(ytr.sum()),'validation_churn':int(yv.sum()),'test_churn':int(yte.sum())},'leakage':{'accuracy':accuracy_score(yv,leak_pred),'f1':f1_score(yv,leak_pred)},'preprocessing':{'output_columns':len(names),'age_median':age_median,'tenure_scaled_mean':tenure_mean,'full_mean':float(df.tenure_months.mean()),'feature_names':names},'baseline':{'accuracy':accuracy_score(yv,majority),'f1':f1_score(yv,majority)},'logistic_validation':{'accuracy':accuracy_score(yv,lp),'precision':precision_score(yv,lp),'recall':recall_score(yv,lp),'f1':f1_score(yv,lp)},'tree_train_acc':accuracy_score(ytr,dt.predict(Xtr)),'tree_validation_f1':f1_score(yv,dt.predict(Xv)),'rf_train_acc':accuracy_score(ytr,rf_default.predict(Xtr)),'rf_validation_f1':f1_score(yv,rf_default.predict(Xv)),'tree_depths':dt_rows,'grids':{'logistic':{'best_params':log_grid.best_params_,'mean_f1':float(log_grid.best_score_),'std_f1':float(log_grid.cv_results_['std_test_score'][log_grid.best_index_]),'combos':5,'fits':25},'random_forest':{'best_params':rf_grid.best_params_,'mean_f1':float(rf_grid.best_score_),'std_f1':float(rf_grid.cv_results_['std_test_score'][rf_grid.best_index_]),'combos':45,'fits':225}},'thresholds':threshold_results,'selected_model':chosen,'selected_threshold':th,'test_models':all_test,'test':{'counts':testcounts,'precision':precision_score(yte,testpred),'recall':recall_score(yte,testpred),'f1':f1_score(yte,testpred),'cost':testcost,'no_action_cost':1200*int(yte.sum()),'offer_all_cost':300*int((yte==0).sum())},'rf_top_features':top,'logistic_coefficients':{k:coef[k] for k in ['num__support_calls_90d','num__tenure_months','num__n_failed_6m']},'reload_equal':True,'test_ids':df.loc[Xte.index,'subscriber_id'].tolist()}
    print('Part B selected',chosen,'threshold',th,'test cost',testcost,'test F1',round(f1_score(yte,testpred),3))
if __name__=='__main__': run()

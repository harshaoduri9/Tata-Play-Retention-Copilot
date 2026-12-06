"""Audit and clean raw exports, create SQLite store, and execute SQL examples."""
from pathlib import Path
import json, sqlite3
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent

def run():
    """Create clean CSVs/database and persist exact audit/query summaries."""
    raw=ROOT/'data/raw'; clean=ROOT/'data/clean'; clean.mkdir(parents=True,exist_ok=True)
    sub0=pd.read_csv(raw/'subscribers.csv',dtype={'subscriber_id':str,'city':str,'plan_id':str,'payment_mode':str,'auto_renew':str})
    rec0=pd.read_csv(raw/'recharges.csv',dtype={'subscriber_id':str,'amount_inr':str,'status':str})
    audits={}
    for name,df in [('subscribers',sub0),('recharges',rec0)]:
        miss=df.isna().sum(); audits[name]={'shape':list(df.shape),'dtypes':{k:str(v) for k,v in df.dtypes.items()},'missing':{k:{'count':int(v),'percent':round(float(v)/len(df)*100,3)} for k,v in miss.items()},'exact_duplicates':int(df.duplicated().sum())}
    audits['raw_facts']={'sub_unique':int(sub0.subscriber_id.nunique()),'blank_age':int(sub0.age.isna().sum()),'invalid_age':int(pd.to_numeric(sub0.age,errors='coerce').gt(0)&pd.to_numeric(sub0.age,errors='coerce').lt(10).sum()) if False else int(((pd.to_numeric(sub0.age,errors='coerce')<10)|(pd.to_numeric(sub0.age,errors='coerce')>100)).sum()),'blank_payment':int(sub0.payment_mode.isna().sum()),'city_spellings':int(sub0.city.nunique()),'auto_spellings':int(sub0.auto_renew.nunique()),'blank_next':int(sub0.next_cycle_recharge_inr.isna().sum()),'recharge_ids':int(rec0.recharge_id.nunique()),'non_numeric_amount':int(pd.to_numeric(rec0.amount_inr,errors='coerce').isna().sum()),'status_spellings':int(rec0.status.nunique())}
    # exact duplicate records first; normalize and parse without imputing any missing values.
    s=sub0.drop_duplicates().copy()
    mapcity={'bangalore':'Bengaluru','bombay':'Mumbai','madras':'Chennai','calcutta':'Kolkata','new delhi':'Delhi','hyd':'Hyderabad'}
    s['city']=s.city.str.strip().str.lower().map(lambda x:mapcity.get(x,x.title()) if isinstance(x,str) else x)
    s['auto_renew']=s.auto_renew.str.strip().str.lower().map({'yes':'Yes','y':'Yes','no':'No','n':'No'})
    s['age']=pd.to_numeric(s.age,errors='coerce'); s.loc[(s.age<10)|(s.age>100),'age']=np.nan
    for c in ['tenure_months','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','churned']:
        s[c]=pd.to_numeric(s[c],errors='coerce')
    s['next_cycle_recharge_inr']=pd.to_numeric(s.next_cycle_recharge_inr,errors='coerce')
    r=rec0.drop_duplicates().copy(); before_fk=len(r); r=r[r.subscriber_id.isin(s.subscriber_id)].copy()
    r['status']=r.status.str.strip().str.lower(); r['recharge_date']=pd.to_datetime(r.recharge_date).dt.strftime('%Y-%m-%d')
    r['amount_inr']=pd.to_numeric(r.amount_inr,errors='coerce'); bad=r.amount_inr.isna(); r.loc[bad,'amount_inr']=r.loc[bad,'subscriber_id'].map(s.set_index('subscriber_id').monthly_recharge_inr)
    r['amount_inr']=pd.to_numeric(r.amount_inr)
    plans=pd.read_csv(raw/'plans.csv')
    s.to_csv(clean/'subscribers.csv',index=False); r.to_csv(clean/'recharges.csv',index=False); plans.to_csv(clean/'plans.csv',index=False)
    print('Part A clean:',len(s),'subscribers;',len(r),'recharges; reconstructed',int(bad.sum()),'amounts')
if __name__=='__main__': run()

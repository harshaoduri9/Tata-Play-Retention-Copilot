"""One-shot builder for policy-grounded retention briefs for the priority cohort."""
from pathlib import Path
import json,sqlite3
import numpy as np,pandas as pd,joblib
from pydantic import ValidationError
from langchain_core.output_parsers import PydanticOutputParser
from part_b.model_features import build_features
from part_d.rag_system import RetentionBrief,build_collection,retrieve,_context
from part_d.llm_client import call_llm
import mock_llm
ROOT=Path(__file__).resolve().parent.parent

def build_brief(subscriber_id,collection=None,threshold=0.32):
    """Read subscriber facts from SQLite, rescore, retrieve policy and validate its retention brief."""
    db=ROOT/'data/tataplay.db'
    with sqlite3.connect(db) as con:
        subs=pd.read_sql_query('SELECT * FROM subscribers',con)
        recharges=pd.read_sql_query('SELECT * FROM recharges',con)
        row=pd.read_sql_query('SELECT subscriber_id, tenure_months FROM subscribers WHERE subscriber_id=?',con,params=(subscriber_id,))
        agg=pd.read_sql_query("SELECT COALESCE(SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END),0) AS n_failed_6m FROM recharges WHERE subscriber_id=? AND recharge_date <= '2026-03-31'",con,params=(subscriber_id,))
    if len(row)!=1: raise ValueError(f'Unknown subscriber: {subscriber_id}')
    # Use the identical shared feature builder as the training pipeline; preserve missingness as NaN.
    all_features=build_features(subs,recharges).replace({None:np.nan})
    feature=all_features.loc[all_features.subscriber_id.eq(subscriber_id)]
    model=joblib.load(ROOT/'outputs/churn_model.joblib')
    probability=float(model.predict_proba(feature[model.feature_names_in_] if hasattr(model,'feature_names_in_') else feature.drop(columns=['last_success','churned','closure_request_logged','next_cycle_recharge_inr'],errors='ignore'))[:,1][0])
    priority=pd.read_csv(ROOT/'outputs/retention_priority.csv').set_index('subscriber_id')
    if subscriber_id not in priority.index: raise ValueError(f'{subscriber_id} is not in the priority cohort')
    file_probability=float(pd.read_csv(ROOT/'outputs/test_scores.csv').set_index('subscriber_id').loc[subscriber_id,'churn_probability'])
    assert round(probability,4)==round(file_probability,4),f'Re-score mismatch {probability} != {file_probability}'
    band='High' if probability>=.40 else ('Medium' if probability>=.20 else 'Low')
    segment=pd.read_csv(ROOT/'outputs/segments.csv').set_index('subscriber_id').loc[subscriber_id,'segment_name']
    tenure=int(row.iloc[0].tenure_months); failed=int(agg.iloc[0].n_failed_6m)
    if collection is None: collection,_=build_collection()
    hits=retrieve(collection,f'retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges',3)
    policy_context=_context(hits)
    system='RETENTION BRIEF. Reply with one JSON object only. Use only the policy context; do not invent an offer.'
    user=(f'FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {tenure}\nfailed_recharges_6m: {failed}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{policy_context}')
    parser=PydanticOutputParser(pydantic_object=RetentionBrief); messages=[{'role':'system','content':system},{'role':'user','content':user}]
    errors=[]; result=None; attempts=0
    for attempts in range(1,4):
        reply=call_llm(messages)
        try:
            result=parser.parse(reply)
            if result.subscriber_id!=subscriber_id or result.risk_band!=band: raise ValueError('subscriber_id or risk_band mismatch')
            if result.policy_source not in {p.name for p in (ROOT/'data/policies').glob('*.txt')}: raise ValueError('policy_source is not an existing policy file')
            break
        except Exception as exc:
            errors.append(str(exc))
            if attempts==3: raise RuntimeError(f'Unable to validate retention brief for {subscriber_id}: {errors}')
            messages.extend([{'role':'assistant','content':reply},{'role':'user','content':'VALIDATION ERROR: '+str(exc)}])
    return {'subscriber_id':subscriber_id,'risk_band':band,'churn_probability':probability,'tenure_months':tenure,'failed_recharges_6m':failed,'segment':segment,'attempts':attempts,'brief':result.model_dump()}

def run():
    """Generate JSONL briefs for all 15 Part C retention-priority subscribers and summarize counts."""
    priorities=pd.read_csv(ROOT/'outputs/retention_priority.csv'); partd=ROOT/'outputs/part_d'; partd.mkdir(exist_ok=True); collection,_=build_collection(); mock_llm.reset()
    rows=[build_brief(sid,collection) for sid in priorities.subscriber_id]
    brief_text=''.join(json.dumps(row)+'\n' for row in rows); path=ROOT/'outputs/retention_briefs.jsonl'; path.write_text(brief_text); (partd/'retention_briefs.jsonl').write_text(brief_text)
    summary={'valid':len(rows),'risk_bands':pd.Series([r['risk_band'] for r in rows]).value_counts().to_dict(),'actions':pd.Series([r['brief']['recommended_action'] for r in rows]).value_counts().to_dict(),'all_policy_source':all(r['brief']['policy_source']=='retention_offers_policy.txt' for r in rows),'records':rows}
    print('Copilot briefs valid:',len(rows),summary['risk_bands'])
    return summary
if __name__=='__main__':run()

"""Create the SQLite foundation from Part A's cleaned tables and execute SQL checks."""
from pathlib import Path
import shutil,sqlite3
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent

def run():
    """Persist clean DataFrames with to_sql, run all four SQL examples, and stage Part A artifacts."""
    clean=ROOT/'data/clean'
    subscribers=pd.read_csv(clean/'subscribers.csv')
    recharges=pd.read_csv(clean/'recharges.csv')
    plans=pd.read_csv(clean/'plans.csv')
    db=ROOT/'data/tataplay.db'; db.parent.mkdir(parents=True,exist_ok=True)
    if db.exists(): db.unlink()
    with sqlite3.connect(db) as con:
        subscribers.to_sql('subscribers',con,index=False)
        recharges.to_sql('recharges',con,index=False)
        plans.to_sql('plans',con,index=False)
        blocks=(ROOT/'part_a/queries.sql').read_text().split(';')
        statements=['\n'.join(line for line in block.splitlines() if not line.strip().startswith('--')).strip() for block in blocks]
        statements=[statement for statement in statements if statement]
        results=[pd.read_sql_query(statement,con) for statement in statements]
    pgroup=(recharges[recharges.status.eq('success')].merge(subscribers[['subscriber_id','plan_id']],on='subscriber_id').merge(plans,on='plan_id').groupby('plan_name').amount_inr.agg(['sum','mean']))
    assert round(float(pgroup.loc['Basic Lite','sum']))==334329
    stage=ROOT/'outputs/part_a'; stage.mkdir(parents=True,exist_ok=True)
    for name in ('subscribers.csv','recharges.csv','plans.csv'):
        shutil.copy2(clean/name,stage/name)
    shutil.copy2(db,stage/'tataplay.db')
    shutil.copy2(ROOT/'part_a/queries.sql',stage/'queries.sql')
    print('Part A database: tables=3; SQL queries=',len(results),'Q2 no-success rows=',len(results[1]))
    return results

if __name__=='__main__':
    run()

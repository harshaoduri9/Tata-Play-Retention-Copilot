"""Support-ticket LLM workflows, local policy retrieval and retention brief batch."""
from pathlib import Path
import csv,json,re
import pandas as pd
from typing import Literal,Optional
from pydantic import BaseModel,Field,ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser,PydanticOutputParser
from langchain_core.exceptions import OutputParserException
import chromadb
from chromadb.utils import embedding_functions
import mock_llm
from .llm_client import call_llm
ROOT=Path(__file__).resolve().parent.parent
FALLBACK="I don't have enough information to answer that."

class TicketRecord(BaseModel):
    """Validated structured facts extracted from a support ticket."""
    subscriber_id:Optional[str]
    category:Literal['billing','signal','plan_change','cancellation','other']
    urgency:int=Field(ge=1,le=5)
    wants_refund:bool
class RetentionBrief(BaseModel):
    """Schema for a policy-grounded retention recommendation."""
    subscriber_id:str
    risk_band:Literal['High','Medium','Low']
    recommended_action:str
    policy_source:str

def _messages(prompt_value):
    """Convert a LangChain prompt value into API role/content dictionaries."""
    role={'system':'system','human':'user','ai':'assistant'}
    return [{'role':role[m.type],'content':m.content} for m in prompt_value.to_messages()]
def _invoke_prompt(prompt_value):
    """Call the completion client from a LangChain pipe and return its raw text."""
    return call_llm(_messages(prompt_value))
def chunk_text(text,size=400,overlap=60):
    """Split text into overlapping character chunks using the project start-position rule."""
    step=size-overlap
    return [text[start:start+size] for start in range(0,len(text),step) if start+overlap<len(text)]
def build_collection(size=400,overlap=60):
    """Create in-memory cosine Chroma collection from policy files and return it with chunk metadata."""
    client=chromadb.Client(); collection=client.create_collection('policy_'+str(size)+'_'+str(overlap),metadata={'hnsw:space':'cosine'},embedding_function=embedding_functions.ONNXMiniLM_L6_V2())
    ids=[]; docs=[]; metas=[]
    for path in sorted((ROOT/'data/policies').glob('*.txt')):
        for i,chunk in enumerate(chunk_text(path.read_text(),size,overlap)):
            ids.append(f'{path.name}:{i:02d}');docs.append(chunk);metas.append({'source':path.name,'chunk':i})
    collection.add(ids=ids,documents=docs,metadatas=metas)
    return collection,len(ids)
def retrieve(collection,query,k=3):
    """Retrieve the top chunks ordered by cosine similarity, reporting 1 minus Chroma distance."""
    result=collection.query(query_texts=[query],n_results=k,include=['documents','metadatas','distances'])
    return [{'source':m['source'],'chunk':m['chunk'],'similarity':1-float(d),'text':t} for t,m,d in zip(result['documents'][0],result['metadatas'][0],result['distances'][0])]
def _context(records):
    """Format retrieved text with explicit source labels for the mock and reader."""
    return '\n\n'.join(f"[{r['source']}]\n{r['text']}" for r in records)
def answer_policy(collection,question,threshold,grounded=True):
    """Answer only above the calibrated similarity floor and return answer, sources and retrieval."""
    hits=retrieve(collection,question,3)
    if grounded and hits[0]['similarity']<threshold: return FALLBACK,[r['source'] for r in hits],hits
    if grounded:
        sys='POLICY ASSISTANT. Answer using only the context below. If the context does not contain the answer, say you do not have enough information.'
        user=f"CONTEXT:\n{_context(hits)}\nQUESTION:\n{question}"
    else:
        sys='POLICY ASSISTANT. Answer the question.';user=question
    answer=call_llm([{'role':'system','content':sys},{'role':'user','content':user}])
    return answer,[r['source'] for r in hits],hits

def _validated_extract(ticket,parser,system,chain):
    """Call the parser chain, then retry two times with validation feedback before manual review."""
    messages=[{'role':'system','content':system},{'role':'user','content':ticket}]
    errors=[]
    try:
        record=chain.invoke({'ticket':ticket})
        return 'valid',1,record,record.model_dump_json(),errors
    except OutputParserException as exc:
        reply=exc.llm_output or ''
        errors.append(str(exc))
        messages.extend([{'role':'assistant','content':reply},{'role':'user','content':'VALIDATION ERROR: '+str(exc)}])
    for attempt in (2,3):
        reply=call_llm(messages)
        try:
            return 'valid',attempt,parser.parse(reply),reply,errors
        except OutputParserException as exc:
            errors.append(str(exc))
            if attempt==3: return 'manual_review',attempt,None,reply,errors
            messages.extend([{'role':'assistant','content':reply},{'role':'user','content':'VALIDATION ERROR: '+str(exc)}])
    return 'manual_review',3,None,'',errors

def run_ticket_and_rag():
    """Run prompt comparison, structured extraction and both retrieval chunk-size evaluations."""
    out=ROOT/'outputs'; out.mkdir(exist_ok=True); partd=out/'part_d'; partd.mkdir(exist_ok=True); tickets=pd.read_csv(ROOT/'data/raw/tickets.csv').fillna(''); examples=pd.read_csv(ROOT/'data/raw/few_shot_examples.csv')
    valid=tickets[tickets.text.ne('...')].copy()
    prompts={'weak':'TICKET CLASSIFIER. Classify the ticket.','zero':'TICKET CLASSIFIER. You are a ticket classifier. Classify the ticket into exactly one of these four labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.','few':'TICKET CLASSIFIER. You are a ticket classifier. Classify the ticket into exactly one of these four labels: billing, signal, plan_change, cancellation. Respond with only the label. Do not create new labels.\n\nExamples:\n'+'\n'.join(f'Ticket: {r.text}\nLabel: {r.label}' for r in examples.itertuples())}
    class_results={};preds={}
    for key,sys in prompts.items():
        mock_llm.reset(); prompt=ChatPromptTemplate.from_messages([('system',sys),('human','{ticket}')]);chain=prompt|_invoke_prompt|StrOutputParser()
        got=[chain.invoke({'ticket':r.text}) for r in valid.itertuples()];preds[key]=got
        class_results[key]={'valid_labels':sum(x in mock_llm.LABELS for x in got),'correct':sum(x==truth for x,truth in zip(got,valid.true_category)),'rate_limits':mock_llm._state['calls']-len(got)}
    classification=pd.DataFrame({'ticket_id':valid.ticket_id,'true_category':valid.true_category,'zero_shot':preds['zero'],'few_shot':preds['few']}); classification.to_csv(out/'ticket_classification.csv',index=False); classification.to_csv(partd/'ticket_classification.csv',index=False)
    wrong=valid[pd.Series(preds['few'],index=valid.index).ne(valid.true_category)]
    # PydanticOutputParser with the mandated format instructions injected as a partial.
    parser=PydanticOutputParser(pydantic_object=TicketRecord)
    p=ChatPromptTemplate.from_messages([('system','TICKET EXTRACTOR. Extract ticket fields accurately.\n{format_instructions}'),('human','{ticket}')]).partial(format_instructions=parser.get_format_instructions())
    system=p.format_messages(ticket='')[0].content
    extract_chain=p|_invoke_prompt|parser
    mock_llm.reset(); extract_rows=[]; failure_kinds={}; valid_records=[]
    for r in tickets.itertuples():
        status,attempts,record,reply,errors=_validated_extract(r.text,parser,system,extract_chain)
        if errors:
            first=errors[0]
            kind='invalid_json' if ('Invalid json' in first or 'JSONDecodeError' in first or "Expecting value" in first) else 'schema_invalid'
            failure_kinds[kind]=failure_kinds.get(kind,0)+1
        if record is not None: valid_records.append(record)
        extract_rows.append({'ticket_id':r.ticket_id,'status':status,'attempts':attempts,'record':None if record is None else record.model_dump()})
    extractions_text=''.join(json.dumps(x)+'\n' for x in extract_rows); (out/'ticket_extractions.jsonl').write_text(extractions_text); (partd/'ticket_extractions.jsonl').write_text(extractions_text)
    extraction={'outcomes':pd.Series([x['status'] for x in extract_rows]).value_counts().to_dict(),'first_failures':failure_kinds,'rate_limits':mock_llm._state['calls']-sum(x['attempts'] for x in extract_rows),'wants_refund_true':sum(x.wants_refund for x in valid_records),'null_subscriber_id':sum(x.subscriber_id is None for x in valid_records)}
    # Retrieval: same store per chunk setting, with explicit cosine distance.
    evaldf=pd.read_csv(ROOT/'data/raw/policy_eval.csv').fillna(''); collection,nchunks=build_collection(400,60); mock_llm.reset()
    rag_rows=[]; correct_hits=0; top1=[]; unans_sims=[]; grounded_facts=0; ungrounded=[]; keyword_correct=0
    stop=mock_llm.STOP
    files=sorted((ROOT/'data/policies').glob('*.txt'))
    for row in evaldf.itertuples():
        hits=retrieve(collection,row.question,3); expected=row.expected_file
        hit3=bool(expected and any(h['source']==expected for h in hits)); topcorrect=bool(expected and hits[0]['source']==expected)
        if expected:
            correct_hits+=hit3;top1.append(hits[0]['similarity']);
            words=set(re.findall(r'[a-z]+',row.question.lower()))-stop
            kscore={f.name:len(words&(set(re.findall(r'[a-z]+',f.read_text().lower()))-stop)) for f in files}
            keyword_correct+=max(kscore,key=lambda n:(kscore[n],-sorted(kscore).index(n)))==expected
        else: unans_sims.append(hits[0]['similarity'])
        mock_llm.reset() if False else None
        grounded,src,_=answer_policy(collection,row.question,0.32,True)
        ungrounded_answer,_,_=answer_policy(collection,row.question,0.32,False)
        if expected and row.expected_fact.lower() in grounded.lower(): grounded_facts+=1
        rag_rows.append({'question':row.question,'expected_file':expected,'top1_source':hits[0]['source'],'top1_similarity':hits[0]['similarity'],'hit_at_3':int(hit3),'grounded_answer':grounded,'ungrounded_answer':ungrounded_answer})
    rag_frame=pd.DataFrame(rag_rows); rag_frame.to_csv(out/'rag_eval.csv',index=False); rag_frame.to_csv(partd/'rag_eval.csv',index=False)
    # smaller chunk experiment (same 12 answerable questions)
    small,smalln=build_collection(200,30); small_hit=small_fact=0
    for row in evaldf[evaldf.expected_file.ne('')].itertuples():
        h=retrieve(small,row.question,3)
        if row.expected_file and any(x['source']==row.expected_file and row.expected_fact.lower() in x['text'].lower() for x in h): small_hit+=1
        ans,_,_=answer_policy(small,row.question,0.32,True)
        if row.expected_fact.lower() in ans.lower(): small_fact+=1
    rag={'chunks_400_60':nchunks,'top3_file_hits':correct_hits,'top1_file_hits':sum(bool(r['expected_file']) and r['expected_file']==r['top1_source'] for r in rag_rows),'answerable_top1_similarity':{'min':min(top1),'max':max(top1),'mean':sum(top1)/len(top1)},'unanswerable_top1_similarity':unans_sims,'keyword_baseline_correct':keyword_correct,'grounded_expected_fact':grounded_facts,'fallback_unanswerable':sum(r['expected_file']=='' and r['grounded_answer']==FALLBACK for r in rag_rows),'ungrounded_unique_answers':len(set(r['ungrounded_answer'] for r in rag_rows)),'small_chunks':{'count':smalln,'top3_correct_fact_present':small_hit,'grounded_fact_answers':small_fact}}
    # artifacts with exact brief counts are generated by copilot.py after Part C.
    summary={'classification':class_results,'few_shot_wrong':wrong[['ticket_id','text','true_category']].to_dict('records'),'extraction':extraction,'extraction_rows':len(extract_rows),'rag':rag,'pydantic_demos':pydantic_demos()}
    print('Part D ticket workflows complete; policy chunks',nchunks,'extraction',extraction['outcomes'])

def pydantic_demos():
    """Show coercion and validation failures for the required manual Pydantic examples."""
    results=[]
    for obj in [{'subscriber_id':None,'category':'billing','urgency':'3','wants_refund':False},{'subscriber_id':None,'category':'billing','urgency':9,'wants_refund':False},{'subscriber_id':None,'category':'refund','urgency':3,'wants_refund':False}]:
        try: results.append({'input':obj,'result':TicketRecord.model_validate(obj).model_dump()})
        except ValidationError as exc: results.append({'input':obj,'errors':[{'field':'.'.join(map(str,e['loc'])),'type':e['type']} for e in exc.errors()]})
    return results

def run():
    """Entry point for Part D's ticket, extraction, and retrieval batch."""
    run_ticket_and_rag()
if __name__=='__main__':run()

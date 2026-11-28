"""TiMem native calendar simulator with awaited session hooks and full state audit."""
import asyncio
from contextvars import ContextVar
import importlib.util
import json
import sys
from types import SimpleNamespace
from common import BASE,DATASET,NAMESPACE,OUT,ROOT,prepare,save,append,sessions,delta,CutoffLedger,digest
sys.path.insert(0,str(BASE/'src'))

DEST=OUT/'timem'
NS='timem_'+NAMESPACE
TRACE=ContextVar('minidev_trace',default=None)
SCOPES={}

def load_native(name,path,source=None):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    if source is None:spec.loader.exec_module(module)
    else:exec(compile(source,str(path),'exec'),module.__dict__)
    return module

def instrument(source):
    changes={
        'total_possible_turns = len(dialogues) // 2':'total_possible_turns = (len(dialogues) + 1) // 2',
        'if dialogue_end_idx >= len(dialogues):\n                        break':'if dialogue_start_idx >= len(dialogues):\n                        break',
        'second_dialogue = dialogues[dialogue_end_idx]':'second_dialogue = dialogues[dialogue_end_idx] if dialogue_end_idx < len(dialogues) else {}',
        'content = f"{first_speaker}: {first_text}\\n{second_speaker}: {second_text}"':'content = f"{first_speaker}: {first_text}" + (f"\\n{second_speaker}: {second_text}" if second_dialogue else "")',
        '                # Process all dialogue turns\n':'                await checkpoint_hook(conv_id, session_id, "before")\n\n                # Process all dialogue turns\n',
        '            \n            if simulation_interrupted:\n                break\n        else:':'                await checkpoint_hook(conv_id, session_id, "after")\n            \n            if simulation_interrupted:\n                break\n        else:'
    }
    for old,new in changes.items():
        assert source.count(old)==1, f'Upstream changed: {old[:70]}'
        source=source.replace(old,new)
    return source

async def main():
    from timem_bootstrap import configure
    from run_timem_native_longmemeval import fresh_storage,ServiceObserver,SOURCE_SCOPE,SourceLoggerObserver
    data,questions=prepare()
    if (DEST/'started.json').exists():raise RuntimeError('Existing run must not be re-ingested')
    save(DEST/'started.json',{'database':NS,'collection':NS})
    await fresh_storage(SimpleNamespace(database=NS,collection=NS))
    runtime_config=configure(database=NS,collection=NS,transport='local-api',dataset='locomo')
    if DATASET != ROOT/'locomo3_minidev.json':
        from timem_refiner_compat import install
        install(runtime_config.config_dir/'datasets'/'locomo')
    import torch
    torch.set_num_threads(2)
    # Reuse the audited local transport; separate gateway and artifact directory.
    import local_transfer_timem_gateway as gateway
    from aiohttp import web
    gateway.OUT=DEST/'calls'
    original_call=gateway.call
    async def traced_call(request):
        body=await request.json()
        normalized={k:v for k,v in body.items() if k not in ('stream','stream_options')}
        normalized.update(temperature=0,chat_template_kwargs={'enable_thinking':False})
        key=gateway.fingerprint(normalized)
        trace_id=request.headers.get('X-Minidev-Scope')
        assert trace_id in SCOPES, 'Unscoped model call'
        SCOPES[trace_id]['transport_calls'].append(key)
        response=await original_call(request)
        append(DEST/'transport.jsonl',{'scope':trace_id,'call':key,'http_status':response.status})
        if response.status!=200:SCOPES[trace_id].setdefault('transport_errors',[]).append(key)
        return response
    app=web.Application(client_max_size=8*1024**2)
    app.router.add_post('/v1/chat/completions',traced_call)
    server=web.AppRunner(app,access_log=None);await server.setup()
    await web.TCPSite(server,'127.0.0.1',18310).start()
    from timem_native_transport import LocalAPIAdapter
    from llm.openai_adapter import OpenAIAdapter
    class LoggedAdapter(LocalAPIAdapter):
        def __init__(self,config=None):
            super().__init__(config)
            self.base_url='http://127.0.0.1:18310/v1';self.timeout=1800
        def _get_headers(self,api_key):
            headers=super()._get_headers(api_key)
            scope=TRACE.get()
            assert scope is not None,'Unscoped TiMem adapter'
            headers['X-Minidev-Scope']=scope['id']
            return headers
    for name,module in list(sys.modules.items()):
        if name.startswith(('llm','timem','services')) and module is not None:
            if getattr(module,'OpenAIAdapter',None) in (OpenAIAdapter,LocalAPIAdapter):
                module.OpenAIAdapter=LoggedAdapter
    import llm.llm_manager as llm_manager
    llm_manager._get_llm_cached.cache_clear()
    # Increase only the transport wait budget, following existing local runs.
    import timem.memory.memory_generator as mg
    native_wait=asyncio.wait_for
    async def local_wait(task,timeout):return await native_wait(task,1800 if timeout==30 else timeout)
    mg.asyncio=SimpleNamespace(**{k:getattr(asyncio,k) for k in dir(asyncio) if not k.startswith('__')})
    mg.asyncio.wait_for=local_wait
    native_dir=BASE/'external/TiMem/experiments/datasets/locomo'
    path=native_dir/'01_memory_generation.py'
    source=instrument(path.read_text())
    (DEST/'instrumented_generation.py').write_text(source)
    save(DEST/'source_hashes.json',{'upstream':digest(path.read_text()),'instrumented':digest(source),
         'qa':digest((native_dir/'02_memory_retrieval.py').read_text())})
    generation=load_native('minidev_timem_generation',path,source)
    generation.logger=SourceLoggerObserver(generation.logger)
    reader=load_native('minidev_timem_reader',native_dir/'02_memory_retrieval.py')
    from sqlalchemy.ext.asyncio import create_async_engine
    from storage.postgres_store import Base
    engine=create_async_engine(f'postgresql+asyncpg://wqshen@127.0.0.1:19132/{NS}')
    async with engine.begin() as conn:await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()
    from timem.core.service_registry import register_core_services,get_service_registry
    from services.memory_generation_service import get_memory_generation_service
    await register_core_services();registry=await get_service_registry();await registry.initialize_all_services()
    import asyncpg
    db=await asyncpg.create_pool(f'postgresql://wqshen@127.0.0.1:19132/{NS}',min_size=1,max_size=4)
    users={};before={};ledgers={};audits={}
    state={'stage':'running','sessions':{},'answers':0}
    save(DEST/'status.json',state)
    async def snapshot(cid):
        uid=users[cid]['user_id']
        rows=await db.fetch('SELECT * FROM core_memories WHERE user_id=$1 ORDER BY id',uid)
        result={'core_memories':[dict(r) for r in rows]}
        for table in ('l1_fragment_memories','l2_session_memories','l3_daily_memories','l4_weekly_memories','l5_monthly_memories'):
            rows=await db.fetch(f'SELECT t.* FROM {table} t JOIN core_memories c ON t.memory_id=c.id WHERE c.user_id=$1 ORDER BY t.id',uid)
            result[table]=[dict(r) for r in rows]
        return json.loads(json.dumps(result,default=str))
    try:
        config=reader.ConcurrentConfig(max_concurrent_requests=3,max_retries=10,timeout=1800,
                                       retry_delays=[1.,2.,3.,4.,5.],batch_delay=.5)
        async with reader.MemoryRetrievalTester(concurrent_config=config) as tester:
            retrieval_config=tester.retrieval_config_manager.get_config()
            save(DEST/'retrieval_config.json',retrieval_config)
            original_retrieval=tester.run_memory_retrieval_with_metrics
            async def capture(*args,**kwargs):
                result=await original_retrieval(*args,**kwargs)
                TRACE.get().setdefault('retrieval_attempts',[]).append(json.loads(json.dumps(result,default=str)))
                return result
            tester.run_memory_retrieval_with_metrics=capture
            by_id={x['sample_id']:x for x in data}
            async def hook(cid,session,when):
                if when=='before':
                    ledgers[cid].begin(session)
                    before[cid]=await snapshot(cid)
                    save(DEST/'snapshots'/cid/(session+'.before.json'),before[cid])
                    return
                audit=audits[cid]
                if audit['service_failures'] or audit['source_errors']:raise RuntimeError(f'Failed source writes: {audit}')
                after=await snapshot(cid)
                save(DEST/'snapshots'/cid/(session+'.after.json'),after)
                append(DEST/'memory_changes.jsonl',{'sample_id':cid,'session':session,'changes':delta(before[cid],after)})
                ledgers[cid].commit(session)
                state['sessions'][cid]=session;save(DEST/'status.json',state)
                print(f'CHECKPOINT {cid} {session}',flush=True)
                conv=by_id[cid]['conversation'];user=users[cid]
                for qa in questions:
                    if qa['sample_id']!=cid or qa['query_after_session']!=session:continue
                    cutoff=ledgers[cid].assert_query(qa)
                    scope={'id':'qa/'+qa['qid'],'transport_calls':[]};SCOPES[scope['id']]=scope
                    token=TRACE.set(scope)
                    try:
                        case={'question':qa['question'],'expected_answer':'','source_record':cid,
                          'speaker_a':conv['speaker_a'],'speaker_b':conv['speaker_b'],
                          'speaker_a_id':user['user_id'],'speaker_b_id':user['expert_id'],
                          'user_group_ids':[user['user_id'],user['expert_id']]}
                        result=await tester.execute_single_test_case(case,cid,0,state['answers'],retrieval_config)
                        result=json.loads(json.dumps(result,default=str))
                        record={'qid':qa['qid'],'sample_id':cid,'query_after_session':session,'question':qa['question'],
                          'pred_answer':result.get('response',{}).get('answer',''),'native_result':result,
                          'retrieved_context':scope.get('retrieval_attempts',[]),'scope':scope,'cutoff':cutoff,
                          'snapshot':str(DEST/'snapshots'/cid/(session+'.after.json'))}
                        save(DEST/'answers'/(qa['qid']+'.json'),record);append(DEST/'qa.jsonl',record)
                    finally:TRACE.reset(token)
                    assert digest(await snapshot(cid))==digest(after),'QA mutated memory'
                    state['answers']+=1;save(DEST/'status.json',state)
            generation.checkpoint_hook=hook
            for item in data:
                cid=item['sample_id'];conv=item['conversation']
                uid,eid=await generation.register_conversation_users([conv['speaker_a'],conv['speaker_b']],cid)
                users[cid]={'user_id':uid,'expert_id':eid};ledgers[cid]=CutoffLedger(conv)
            save(DEST/'users.json',users)
            service=ServiceObserver(await get_memory_generation_service())
            async def run(index,item):
                cid=item['sample_id'];conv=item['conversation']
                scope={'id':'source/'+cid,'transport_calls':[]};SCOPES[scope['id']]=scope
                token=TRACE.set(scope)
                audit={'calls':{'generate_memory':0,'run_backfill':0},'service_failures':0,'source_errors':0}
                audits[cid]=audit;stoken=SOURCE_SCOPE.set(audit)
                try:
                    converted={'speakers':[conv['speaker_a'],conv['speaker_b']],
                        'sessions':{s:{'date_time':conv[s+'_date_time'],'dialogues':conv[s]} for s in sessions(conv)}}
                    result=await generation.process_conversation_wrapper(cid,converted,users,service,index,3,
                              asyncio.Semaphore(3),generation.ParallelSimConfig(max_concurrent_conversations=3))
                    save(DEST/'ingestion'/(cid+'.json'),{'result':result,'audit':audit,'scope':scope})
                    assert result['success'] and not audit['service_failures'] and not audit['source_errors'],result
                    assert len(ledgers[cid].completed)==len(sessions(conv))
                    assert result['total_turns']==sum((len(conv[s])+1)//2 for s in sessions(conv))
                finally:TRACE.reset(token);SOURCE_SCOPE.reset(stoken)
            await asyncio.gather(*(run(i,x) for i,x in enumerate(data,1)))
        assert state['answers']==48
        state['stage']='complete';save(DEST/'status.json',state)
    finally:
        await db.close();await registry.shutdown_all_services();await server.cleanup()

if __name__=='__main__':
    try:asyncio.run(main())
    except BaseException as error:
        save(DEST/'failure.json',{'error':repr(error)})
        raise

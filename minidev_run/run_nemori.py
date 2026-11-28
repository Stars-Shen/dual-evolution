"""Author Nemori with a synchronous per-session checkpoint barrier."""
import asyncio
import dataclasses
import logging
import sys
from common import BASE,NAMESPACE,OUT,prepare,save,append,sessions,delta,CutoffLedger,digest
sys.path.insert(0,str(BASE/'src'))
from nemori_native_adapter import author_modules,occurrence,require_complete_calls,native_config,SCOPE
from run_nemori_native import ensure_database,snapshots,NativeErrorLedger
from local_transfer_nemori import LocalSDK
import local_transfer_nemori

DEST=OUT/'nemori'
NS='nemori_'+NAMESPACE

async def main():
    import torch
    torch.set_num_threads(2)
    data,questions=prepare()
    if (DEST/'started.json').exists(): raise RuntimeError('Existing run: inspect state; do not duplicate ingestion')
    save(DEST/'started.json',{'namespace':NS})
    await ensure_database(NS)
    local_transfer_nemori.OUT=DEST
    sdk=LocalSDK()
    state={'stage':'running','sessions':{},'answers':0}
    save(DEST/'status.json',state)
    with author_modules(sdk) as mods:
        from nemori.llm.orchestrator import LLMOrchestrator
        original=LLMOrchestrator.execute
        async def execute(instance,request):
            return await original(instance,dataclasses.replace(request,timeout=1800))
        LLMOrchestrator.execute=execute
        cfg=native_config(mods,NS)
        cfg.llm_model='Qwen3-8B';cfg.llm_base_url='http://127.0.0.1:18200/v1'
        save(DEST/'effective_config.json',dataclasses.asdict(cfg))
        logging.getLogger('nemori').addHandler(NativeErrorLedger())
        async with mods.facade.NemoriMemory(cfg) as memory:
            reader=mods.search.LocomoSearcher(cfg,output_path=DEST/'unused.json',top_k_episodes=10,
                     top_k_semantic=20,search_method='vector',include_original_messages_top_k=2)
            # Native evaluation permits concurrent conversations; each user has an independent lock.
            async def run(index,item):
                cid=item['sample_id'];conv=item['conversation'];user=f"{conv['speaker_a']}_{index}"
                ledger=CutoffLedger(conv)
                initial=await snapshots(memory,user)
                assert not any(initial.values()), 'Store must be fresh'
                for session in sessions(conv):
                    ledger.begin(session)
                    before=await snapshots(memory,user)
                    save(DEST/'snapshots'/cid/(session+'.before.json'),before)
                    partial={k:conv[k] for k in ('speaker_a','speaker_b',session+'_date_time',session)}
                    with occurrence(f'source/{cid}/{session}') as scope:
                        messages=mods.add.build_messages(partial)
                        for message in messages:
                            await memory.add_messages(user,[message])
                        await memory.flush(user)
                        await memory._system.drain(timeout=1800)
                        require_complete_calls(scope)
                        if scope.get('native_errors'):raise RuntimeError(str(scope['native_errors']))
                        after=await snapshots(memory,user)
                        assert not after['message_buffer'], 'Pending source at checkpoint'
                        save(DEST/'snapshots'/cid/(session+'.after.json'),after)
                        append(DEST/'memory_changes.jsonl',{'sample_id':cid,'session':session,
                            'scope':scope,'changes':delta(before,after),'turns':len(messages)})
                    ledger.commit(session)
                    state['sessions'][cid]=session;save(DEST/'status.json',state)
                    print(f'CHECKPOINT {cid} {session}',flush=True)
                    for qa in questions:
                        if qa['sample_id']!=cid or qa['query_after_session']!=session:continue
                        cutoff=ledger.assert_query(qa)
                        with occurrence('qa/'+qa['qid']) as scope:
                            memories=await memory.search(user,qa['question'],top_k_episodes=10,
                                      top_k_semantic=20,search_method='vector')
                            prediction=await reader.answer(qa['question'],memories)
                            require_complete_calls(scope)
                            record={'qid':qa['qid'],'sample_id':cid,'query_after_session':session,
                              'question':qa['question'],'pred_answer':prediction,'retrieved_context':memories,
                              'scope':scope,'cutoff':cutoff,'snapshot':str(DEST/'snapshots'/cid/(session+'.after.json'))}
                            save(DEST/'answers'/(qa['qid']+'.json'),record)
                            append(DEST/'qa.jsonl',record)
                        assert digest(await snapshots(memory,user))==digest(after),'QA mutated memory'
                        state['answers']+=1;save(DEST/'status.json',state)
            await asyncio.gather(*(run(i,item) for i,item in enumerate(data)))
    assert state['answers']==48
    state['stage']='complete';save(DEST/'status.json',state)
    for client in sdk.clients:await client.close()

if __name__=='__main__':
    try: asyncio.run(main())
    except BaseException as error:
        save(DEST/'failure.json',{'error':repr(error)})
        raise

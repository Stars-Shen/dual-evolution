"""Execute the instrumented author loop with a spy store (no model/storage calls)."""
import ast
import asyncio
from collections import defaultdict
from datetime import datetime,timedelta
from types import SimpleNamespace
from common import BASE,OUT,save
from run_timem import instrument

async def main():
    text=(BASE/'external/TiMem/experiments/datasets/locomo/01_memory_generation.py').read_text()
    tree=ast.parse(instrument(text))
    fn=next(n for n in tree.body if isinstance(n,ast.AsyncFunctionDef) and n.name=='process_realistic_simulation')
    fn.returns=None
    for arg in fn.args.args:arg.annotation=None
    events=[];stored=[]
    class Detector:
        async def detect_missing_in_recent_months(self,**kw):return []
        async def detect_specific_session_l2(self,**kw):return []
    class Service:
        async def generate_memory(self,request):
            stored.append(request.content)
            events.append(('write',request.session_id,request.content))
            return SimpleNamespace(success=True,memories=[])
    async def hook(cid,session,when):
        events.append(('hook',session,when))
        if when=='after' and session=='session_1':
            assert stored==['A: first\nB: reply','A: odd trailing evidence']
            assert not any('FUTURE' in s for s in stored)
            # A real await verifies the simulator cannot advance while QA is pending.
            await asyncio.sleep(.01)
            assert not any('FUTURE' in s for s in stored)
    async def no_sleep(_):pass
    def fail(message):raise AssertionError(message)
    env={'defaultdict':defaultdict,'time_parser':SimpleNamespace(parse=datetime.fromisoformat),
         'datetime':datetime,'timedelta':timedelta,'CatchUpDetector':Detector,
         'MemoryGenerationRequest':SimpleNamespace,'asyncio':SimpleNamespace(sleep=no_sleep),
         'logger':SimpleNamespace(error=fail),'checkpoint_hook':hook,'print':lambda *a,**k:None}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<instrumented-native-loop>','exec'),env)
    conv={'speakers':['A','B'],'sessions':{
      'session_1':{'date_time':'2023-01-01T09:00:00','dialogues':[
          {'speaker':'A','text':'first'},{'speaker':'B','text':'reply'},
          {'speaker':'A','text':'odd trailing evidence'}]},
      'session_2':{'date_time':'2023-01-02T09:00:00','dialogues':[
          {'speaker':'A','text':'FUTURE fact'},{'speaker':'B','text':'future reply'}]}}}
    stats=SimpleNamespace(total_days=0,days_with_sessions=0,days_with_backfill=0,days_skipped=0,
                           log_day=lambda *a:None)
    result=await env[fn.name]('test',conv,{'test':{'user_id':'a','expert_id':'b'}},Service(),stats,1,1)
    assert result['total_turns']==3
    assert events.index(('hook','session_1','after'))<events.index(('hook','session_2','before'))
    save(OUT/'checkpoint_test.json',{'passed':True,'odd_turn_retained':True,
         'future_fact_inaccessible_at_first_cutoff':True,'qa_awaited_before_next_session':True,'events':events})
    print('PASS: native loop retains odd turn and awaits cutoff before future input')

if __name__=='__main__':asyncio.run(main())

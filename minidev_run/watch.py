"""Refresh reviewable artifacts while long native writers keep running."""
import contextlib
from datetime import datetime,timezone
import io
import time
from common import OUT,read,save
from export_results import main as export
from audit_run import main as audit

def main():
    previous=None
    while True:
        state={'updated_at':datetime.now(timezone.utc).isoformat(),'methods':{}}
        signature=[]
        for method in ('timem','nemori'):
            root=OUT/method
            status=read(root/'status.json') if (root/'status.json').exists() else {'stage':'starting'}
            status['completed_sessions']=sum(int(s.split('_')[1]) for s in status.get('sessions',{}).values())
            status['expected_sessions']=93
            status['judgments']=len(list((root/'judgments').glob('*.json')))
            status['source_checked_judgments']=len(list((root/'judgments_source_checked').glob('*.json')))
            status['actual_llm_receipts']=len(list((root/'calls').glob('*.json')))
            if (root/'failure.json').exists():status['failure']=read(root/'failure.json')
            state['methods'][method]=status
            signature.append((method,status.get('stage'),status['completed_sessions'],status.get('answers',0),status['judgments'],status['source_checked_judgments']))
        save(OUT/'progress.json',state)
        if signature!=previous:
            with contextlib.redirect_stdout(io.StringIO()):
                export();audit()
            print(state,flush=True)
            previous=signature
        protocol_path = OUT/'judge_protocol.json'
        locked = protocol_path.exists() and read(protocol_path)['version']==3
        if all(x.get('stage')=='complete' and x['judgments']==48 and
               (locked or x['source_checked_judgments']==48) for x in state['methods'].values()):
            from finalize_run import main as finalize
            finalize()
            save(OUT/'finished.json',{'complete':True,'finished_at':datetime.now(timezone.utc).isoformat(),
                                      'final_audit':str(OUT/'final_audit.json')})
            return
        if any(x.get('failure') for x in state['methods'].values()):
            save(OUT/'needs_attention.json',state)
            return
        time.sleep(20)

if __name__=='__main__':main()

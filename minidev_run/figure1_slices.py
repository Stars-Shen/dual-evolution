"""Export illustrative, provenance-backed diagnostic panels (not aggregate results)."""
import json
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import OUT,read,save

def main():
    paths=[OUT/'diagnostics'/name for name in (
      'timem-conv48-amulet-writer-distortion.json',
      'timem-conv41-scope-expiry.json',
      'timem-conv48-gaming-constraint.json')]
    records=[read(p) for p in paths]
    panels=[
      {'title':'A  Temporary replacement loses meaning',
       'subtitle':'Bounded temporary event · session 15',
       'source':'Usual item: amulet.\nDuring its June 26–July 10 repair:\n“I’ll bring a little photo of her instead.”',
       'memory':'Stored summary: “will bring a photo of her.”\nThe explicit replacement relation is gone.',
       'actual':'Actual answer: “amulet”',
       'control':'Compact stored context → amulet + photo\nRestore only “instead of the amulet”\n→ “a photo of her”',
       'lesson':'Preserve the relation between the\nbaseline and its temporary replacement.'},
      {'title':'B  An expired exception is still selected',
       'subtitle':'Bounded temporary event · session 16',
       'source':'Usual game-night venue: home.\nFloor repairs: May 6–24.\nTemporary venue: community room.',
       'memory':'May 25: “Where can Maria host game nights\nnow that the floor repairs are over?”\nBoth baseline and exception reach the reader.',
       'actual':'Actual answer: “Community room”',
       'control':'Two relevant memories → community room\nFilter the expired exception\n→ “At her home”',
       'lesson':'Retrieval must distinguish expired\nexceptions from currently valid facts.'},
      {'title':'C  A retrieved constraint is ignored',
       'subtitle':'Native implicit ripple · session 13',
       'source':'Earlier hobby: gaming with a partner.\nNew workload: “hard to make time for\nmy hobbies and chilling out.”',
       'memory':'The final context contains both the\nold gaming activity and the new constraint,\nalong with many older summaries.',
       'actual':'Actual answer: “Easy to make time for gaming.”',
       'control':'Keep only the two decisive excerpts\nwith the same reader template\n→ “It is difficult for Jolene.”',
       'lesson':'Recall alone does not guarantee that\nthe reader applies a new constraint.'}
    ]
    # Assert the diagram's key observed predictions against the saved receipts.
    assert records[0]['prediction']=='amulet'
    assert records[1]['prediction']=='Community room'
    assert records[2]['prediction']=='Easy to make time for gaming.'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(16,7.3),facecolor='white')
    fig.subplots_adjust(left=.025,right=.985,top=.86,bottom=.14,wspace=.1)
    fig.text(.025,.956,'Diagnostic slices from streaming memory QA',fontsize=20,weight='bold',color='#172b40')
    fig.text(.025,.91,'TiMem + Qwen3-8B  |  Actual checkpoint answers and separate oracle controls',fontsize=12,color='#526172')
    def box(ax,y,h,label,body,color):
        ax.add_patch(FancyBboxPatch((.015,y),.97,h,boxstyle='round,pad=0.015,rounding_size=0.015',
                                  facecolor=color,edgecolor='#d9e1e8',linewidth=.8))
        ax.text(.045,y+h-.025,label,ha='left',va='top',fontsize=9,weight='bold',color='#425368')
        ax.text(.045,y+h-.068,body,ha='left',va='top',fontsize=9.6,color='#14283b',linespacing=1.35)
    for ax,p in zip(axes,panels):
        ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
        ax.text(.015,.995,p['title'],ha='left',va='top',fontsize=11.4,weight='bold',color='#172b40')
        ax.text(.015,.948,p['subtitle'],ha='left',va='top',fontsize=9.3,color='#64748b')
        box(ax,.704,.19,'SOURCE EVIDENCE (CONDENSED)',p['source'],'#edf4fa')
        box(ax,.486,.18,'MEMORY / READER CONTEXT',p['memory'],'#f5f7f9')
        box(ax,.362,.083,'NATIVE PREDICTION',p['actual'],'#fdecec')
        box(ax,.118,.205,'DIAGNOSTIC CONTROL',p['control'],'#edf7f1')
        ax.text(.035,.072,p['lesson'],ha='left',va='top',fontsize=10,weight='bold',color='#263b50',linespacing=1.35)
        for y1,y2 in ((.697,.673),(.479,.452),(.355,.33)):
            ax.annotate('',xy=(.5,y2),xytext=(.5,y1),arrowprops={'arrowstyle':'->','color':'#8393a3','lw':1.1})
    fig.text(.025,.075,'All answers are actual completions (temperature 0; thinking off). Controls retain the native reader template and are excluded from baseline scores.',fontsize=9,color='#526172')
    fig.text(.025,.044,'Illustrative cases, not aggregate results. Source turns, exact requests/responses, state snapshots and control edits are retained in diagnostics/.',fontsize=9,color='#526172')
    directory=OUT/'figure1_materials';directory.mkdir(exist_ok=True)
    for extension in ('pdf','svg','png'):
        fig.savefig(directory/('diagnostic_slices.'+extension),dpi=200,facecolor='white')
    plt.close(fig)
    save(directory/'provenance.json',{'scope':'Illustrative TiMem cases; no claim of representative frequency.',
         'item_review_notes':str(OUT/'benchmark_quality_notes.json'),
         'cases':[{'qid':r['qid'],'diagnostic':str(p),'panel':panel} for r,p,panel in zip(records,paths,panels)],
         'oracle_controls_excluded_from_scores':True})
    (directory/'caption.txt').write_text(
      'Illustrative diagnostic slices for TiMem with Qwen3-8B under strict session cutoffs. '
      '(A) A temporary replacement is weakened during memory writing; restoring its explicit replacement relation changes a compact-context answer. '
      '(B) An expired temporary venue remains in the reader context; oracle validity filtering restores the baseline answer. '
      '(C) A workload constraint is retrieved but ignored in the native full context; retaining the decisive excerpts changes the answer. '
      'These are separate diagnostic interventions, not results of a proposed algorithm, and are excluded from baseline scores. '
      'The native full-context failures can have multiple contributing causes. Exact receipts and source evidence are linked in provenance.json.\n')
    print(directory/'diagnostic_slices.pdf')

if __name__=='__main__':main()

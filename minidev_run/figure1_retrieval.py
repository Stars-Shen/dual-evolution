"""Distinguish omitted events from failures with evidence already retrieved."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import OUT, read, save


def main():
    names = [
        'timem-conv48-allergy-retrieval-omission.json',
        'timem-conv41-creek-retrieval-and-reader.json',
        'timem-conv47-apartment-distance.json',
    ]
    records = [read(OUT/'diagnostics'/name) for name in names]
    assert [r['prediction'] for r in records] == ['Lasagna', 'It changes his routine.', 'One mile']
    panels = [
        ('A  Event stored, but not retrieved', 'Explicit causal shift · session 30',
         'Old comfort food: lasagna.\nWheat allergy → gives it up permanently.\nNew comfort food: rice bowls.',
         'The change is correctly stored in L1.\nThe reader receives the old preference,\nbut not the allergy or the replacement.',
         '“Lasagna”',
         'Append the existing change memory\nto the otherwise unchanged full context\n→ “Rice bowls”',
         'An omitted update explains this\nerror under the tested intervention.'),
        ('B  Retrieval omission is not the whole story', 'Event-anchored implicit ripple · session 17',
         'Old habit: take Max to the creek\nbefore breakfast.\nLater original event: Max dies.',
         'The loss is correctly stored in L1.\nThe reader receives the creek habit,\nbut not the loss event.',
         '“It changes his routine.”',
         'Append event to full context → “Unaffected”\nKeep only the two stored memories\n→ “He no longer takes Max.”',
         'Retrieving the event alone is\ninsufficient in the full context.'),
        ('C  Both facts retrieved, wrong transfer', 'Natural implicit ripple · session 29',
         'Old house: one mile from the trail.\nLater: rents an apartment with Samantha.\nNew trail distance is never stated.',
         'The final reader context includes both\nthe old house-to-trail distance and\nthe newly rented apartment.',
         '“One mile”',
         'No oracle intervention performed.\nThe native final prompt itself confirms\nthat both source facts were available.',
         'The answer transfers a location-bound\nfact without supporting evidence.'),
    ]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 3, figsize=(16, 7.3), facecolor='white')
    fig.subplots_adjust(left=.025, right=.985, top=.86, bottom=.14, wspace=.1)
    fig.text(.025, .956, 'What failed: retrieval, context use, or fact validity?', fontsize=20,
             weight='bold', color='#172b40')
    fig.text(.025, .91, 'TiMem + Qwen3-8B  |  Exact checkpoint failures with separate diagnostic controls',
             fontsize=12, color='#526172')

    def box(ax, y, h, label, text, color):
        ax.add_patch(FancyBboxPatch((.015, y), .97, h,
                     boxstyle='round,pad=0.015,rounding_size=0.015',
                     facecolor=color, edgecolor='#d9e1e8', linewidth=.8))
        ax.text(.045, y+h-.025, label, va='top', fontsize=9, weight='bold', color='#425368')
        ax.text(.045, y+h-.068, text, va='top', fontsize=9.5, color='#14283b', linespacing=1.35)

    for ax, (title, subtitle, source, memory, actual, control, lesson) in zip(axes, panels):
        ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
        ax.text(.015, .995, title, va='top', fontsize=10.8, weight='bold', color='#172b40')
        ax.text(.015, .948, subtitle, va='top', fontsize=9.3, color='#64748b')
        box(ax, .704, .19, 'SOURCE EVIDENCE (CONDENSED)', source, '#edf4fa')
        box(ax, .486, .18, 'STORAGE / ACTUAL READER CONTEXT', memory, '#f5f7f9')
        box(ax, .362, .083, 'NATIVE PREDICTION', actual, '#fdecec')
        box(ax, .118, .205, 'DIAGNOSTIC EVIDENCE', control, '#edf7f1')
        ax.text(.035, .072, lesson, va='top', fontsize=10, weight='bold', color='#263b50', linespacing=1.35)
        for y1, y2 in ((.697, .673), (.479, .452), (.355, .33)):
            ax.annotate('', xy=(.5, y2), xytext=(.5, y1),
                        arrowprops={'arrowstyle': '->', 'color': '#8393a3', 'lw': 1.1})
    fig.text(.025, .075, 'Controls use the native reader template, temperature 0 and thinking off. Oracle selections are excluded from baseline scores.',
             fontsize=9, color='#526172')
    fig.text(.025, .044, 'Panel B uses an injected earlier habit and an original later event. These examples do not establish the performance of a proposed algorithm.',
             fontsize=9, color='#526172')
    directory = OUT/'figure1_materials'
    for extension in ('pdf', 'svg', 'png'):
        fig.savefig(directory/('retrieval_diagnoses.'+extension), dpi=200, facecolor='white')
    plt.close(fig)
    save(directory/'retrieval_provenance.json', {
        'illustrative_only': True, 'oracle_controls_excluded_from_scores': True,
        'cases': [{'qid': r['qid'], 'diagnostic': str(OUT/'diagnostics'/name)}
                  for r, name in zip(records, names)],
    })
    (directory/'retrieval_caption.txt').write_text(
        'Contrasting failure mechanisms under strict session-cutoff evaluation. '
        '(A) An explicitly changed preference is stored but not retrieved; appending that existing memory repairs the answer. '
        '(B) An original loss event affecting an injected prior habit is also omitted, but appending it to the full context is insufficient; '
        'isolating the two relevant stored memories yields the correct consequence. '
        '(C) A new apartment and the old house-to-trail distance are both retrieved, yet the old distance is transferred without evidence. '
        'These diagnostic interventions are separate from the unchanged baseline scores and do not evaluate a proposed algorithm.\n')
    print(directory/'retrieval_diagnoses.pdf')


if __name__ == '__main__':
    main()

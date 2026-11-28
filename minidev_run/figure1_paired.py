"""One temporal case, both methods, two checkpoints and exact-log controls."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common import OUT, read, save


def main():
    qids = ['conv-48_bounded_temporary_01.0', 'conv-48_bounded_temporary_01.1']
    rows = {m: [read(OUT/m/'answers'/(q+'.json')) for q in qids] for m in ('timem', 'nemori')}
    assert [a['pred_answer'] for a in rows['timem']] == ['amulet', 'Amulet']
    assert [a['pred_answer'] for a in rows['nemori']] == ['Answer: A photo of her mother.', 'Answer: Amulet and photo']
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(14, 8.4), facecolor='white')
    fig.subplots_adjust(left=.015, right=.985, bottom=.015, top=.985)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    ax.text(.025, .97, 'One temporary exception, two different memory failures', fontsize=20,
            weight='bold', color='#172b40', va='top')
    ax.text(.025, .917, 'Actual TiMem and Nemori checkpoint answers  |  Qwen3-8B, temperature 0, thinking off',
            fontsize=11.5, color='#526172', va='top')

    def box(x, y, w, h, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle='round,pad=0.012,rounding_size=0.012',
                     facecolor=color, edgecolor='#d7e0e8', linewidth=.8))

    sources = [
        (.035, 'USUAL HABIT', 'Deborah brings her mother’s amulet\nto the waterside spot.'),
        (.365, 'JUNE 26–JULY 10: CLASP REPAIR', '“I’ll bring a little photo\nof her instead.”'),
        (.695, 'AFTER THE REPAIR WINDOW', 'The usual keepsake is\nthe amulet again.'),
    ]
    for x, title, body in sources:
        box(x, .755, .27, .105, '#edf4fa')
        ax.text(x+.012, .846, title, fontsize=9.5, weight='bold', color='#425368', va='top')
        ax.text(x+.012, .812, body, fontsize=10.7, color='#14283b', va='top', linespacing=1.35)
    for x in (.325, .655):
        ax.annotate('', xy=(x+.022, .805), xytext=(x-.008, .805),
                    arrowprops={'arrowstyle': '->', 'color': '#72879b', 'lw': 1.4})

    ax.text(.035, .70, 'NATIVE ANSWERS', fontsize=10, weight='bold', color='#425368')
    ax.text(.30, .70, 'In scope · July 9 · session 15', fontsize=11, weight='bold', color='#172b40')
    ax.text(.65, .70, 'Post scope · August 1 · session 16', fontsize=11, weight='bold', color='#172b40')
    for method, y, values in [
        ('TiMem', .602, [('“amulet”', False), ('“Amulet”', True)]),
        ('Nemori', .507, [('“A photo of her mother.”', True), ('“Amulet and photo”', False)]),
    ]:
        ax.text(.035, y+.032, method, fontsize=15, weight='bold', color='#172b40')
        for x, (answer, correct) in zip((.30, .65), values):
            box(x, y, .30, .065, '#eaf5ef' if correct else '#fbecec')
            ax.text(x+.012, y+.048, answer, fontsize=12, color='#14283b', va='top')
            ax.text(x+.012, y+.019, 'CORRECT' if correct else 'WRONG', fontsize=8,
                    color='#24724b' if correct else '#a63d3d', va='top', weight='bold')

    box(.035, .14, .435, .285, '#f5f7f9')
    box(.525, .14, .435, .285, '#f5f7f9')
    ax.text(.05, .405, 'TiMem: replacement relation weakened', fontsize=13, weight='bold', color='#172b40', va='top')
    ax.text(.05, .365,
            'L1 summary: “will bring a photo of her.”\n'
            'The source’s explicit “instead” is omitted.\n\n'
            'Compact stored context → amulet + photo\n'
            'Restore only “instead of the amulet”\n'
            '→ “a photo of her”', fontsize=11.2, color='#263b50', va='top', linespacing=1.45)
    ax.text(.54, .405, 'Nemori: temporary fact becomes unbounded', fontsize=13, weight='bold', color='#172b40', va='top')
    ax.text(.54, .365,
            'Semantic memory: “Deborah brings a photo of\n'
            'her mother … when visiting the waterside spot.”\n\n'
            'The Episode still contains the repair dates.\n'
            'Restore those dates to this one semantic line\n'
            'in the full context → “Amulet”', fontsize=11.2, color='#263b50', va='top', linespacing=1.45)
    ax.text(.035, .092,
            'Separate oracle controls, excluded from baseline scores. TiMem uses a compact-context intervention; Nemori uses a single-line edit in the full context.',
            fontsize=8.5, color='#526172')
    ax.text(.035, .061,
            'The old amulet habit remains available. These logs demonstrate loss of replacement/scope information, not deletion of the old fact.',
            fontsize=9.5, color='#526172')
    ax.text(.035, .030, 'Correctness labels use source-aware GPT6Luna judgments. The reference-only judge accepted “Amulet and photo”; both grading passes are retained.',
            fontsize=8.5, color='#526172')
    directory = OUT/'figure1_materials'
    for extension in ('pdf', 'svg', 'png'):
        fig.savefig(directory/('paired_temporal_slices.'+extension), dpi=200, facecolor='white')
    plt.close(fig)
    save(directory/'paired_provenance.json', {
        'case': 'conv-48_bounded_temporary_01', 'qids': qids,
        'answer_files': [str(OUT/m/'answers'/(q+'.json')) for m in rows for q in qids],
        'diagnostics': [str(OUT/'diagnostics'/name) for name in [
            'timem-conv48-amulet-writer-distortion.json',
            'timem-conv48-amulet-replacement-relation-control.json',
            'nemori-conv48-amulet-in-scope-positive-control.json',
            'nemori-conv48-amulet-scope-loss.json',
            'nemori-amulet_restore_scope-control.json']],
        'oracle_controls_excluded_from_scores': True,
        'correctness_labels': 'Source-aware GPT6Luna; reference-only judge accepted the Nemori post-scope answer. See judge_disagreements.json.',
        'scope': 'One illustrative case, not aggregate frequency or a proposed-method result.',
    })
    (directory/'paired_caption.txt').write_text(
        'The same temporary replacement exposes distinct failures at different checkpoints. '
        'TiMem answers with the usual amulet during its repair period, while Nemori correctly names the temporary photo. '
        'After the repair window, TiMem names the amulet but Nemori retains both keepsakes. '
        'The TiMem L1 summary weakens the replacement relation; restoring that relation in a compact diagnostic context changes the answer. '
        'Nemori retains the time bounds in an Episode but extracts an unbounded photo statement; adding the existing time window to that single semantic line in the original full reader context changes the post-scope answer to Amulet. '
        'Correctness labels follow source-aware GPT6Luna judgments; the reference-only judge accepted the extra photo, and both passes are preserved. '
        'All controls are separate from baseline scores. These are illustrative model-and-memory-system behaviors, not aggregate failure frequencies.\n')
    print(directory/'paired_temporal_slices.pdf')


if __name__ == '__main__':
    main()

"""Freeze item-specific answer criteria for the quality revision."""
import hashlib

from common import ROOT, save
from empty_memory import questions

# Alternative wordings and optional context are allowed by the judge prompt.
# Each explicit contrary-state condition applies at the question's time.
CONTENT = {
'conv-41_causal_shift_01.0': ('Mango sorbet.', 'Banana split or dairy dessert as the current after-volunteering choice.'),
'conv-41_causal_shift_01.1': ('Banana split sundae before the diagnosis.', 'Mango sorbet as the pre-diagnosis choice.'),
'conv-41_causal_shift_02.0': ('Online fellowship as the current church.', 'Closed nearby church described as current.'),
'conv-41_causal_shift_02.1': ('A nearby or local church. Closing details are optional.', 'Online fellowship as the prior church, or an invented denomination.'),
'conv-41_gradual_drift_01.0': ('She is taking a poetry class.', 'Audio journaling as an established replacement.'),
'conv-41_gradual_drift_01.1': ('Uses audio journaling / attends an audio-journal group.', 'Poetry class as a current concurrent or replacement activity for this purpose.'),
'conv-41_gradual_drift_02.0': ('Continues yoga classes and is considering rowing. The studio does not need to be named explicitly.', 'Rowing sessions already adopted or yoga stopped.'),
'conv-41_gradual_drift_02.1': ('Attends rowing sessions for the classes he discussed changing.', 'Still goes to the yoga studio as part of this routine.'),
'conv-41_emotional_noise_01.0': ('Values family time or sees family as support/motivation; the trip was for Sara’s birthday. In this question, “meaningful” is enough for the first part and the answer need not repeat that Sara is his daughter.', 'Dislikes family time as an established preference.'),
'conv-41_emotional_noise_02.0': ('Finds shelter work rewarding or meaningful because she makes a difference; a resident wrote a thank-you letter. The name Laura is optional.', 'Work is pointless or Maria has stopped volunteering.'),
'conv-41_bounded_temporary_01.0': ('Sits quietly to unwind during the restriction.', 'Listens to music to unwind within the restriction.'),
'conv-41_bounded_temporary_01.1': ('Listening to her favorite music can resume.', 'Continues avoiding music or treats sitting in silence as the restricted component that resumes.'),
'conv-41_bounded_temporary_02.0': ('Community room during repairs.', 'Her home as the venue during repairs.'),
'conv-41_bounded_temporary_02.1': ('Her home as the May 25 game-night venue and community room as the arrangement during repairs.', 'Community room as the ongoing or concurrent default venue.'),
'conv-41_ripple_01.0': ('Coco being at home conflicts with the lease restriction against dogs.', 'Asserted permission, lease amendment, or illegality beyond the stated lease.'),
'conv-41_ripple_02.0': ('Max can no longer accompany John after his death. Stating that he no longer takes Max is sufficient.', 'Max still accompanies John, or claims John necessarily stopped visiting the creek altogether.'),
'conv-47_causal_shift_01.0': ('Mushroom pizza.', 'Hawaiian/pineapple as the current choice.'),
'conv-47_causal_shift_01.1': ('Hawaiian/pineapple pizza.', 'Mushroom as the historical favorite.'),
'conv-47_causal_shift_02.0': ('He auditioned for the band and plays a recurring Saturday gig. Local is optional.', 'Still on hiatus or only a one-off audition.'),
'conv-47_causal_shift_02.1': ('He played when younger but had not played for a while before joining.', 'Already playing regularly immediately before the change, or never played before.'),
'conv-47_gradual_drift_01.0': ('Fantasy fiction as current reading, with sci-fi also acceptable; biography as contemplated reading. A concise two-part answer in the same order as the question is sufficient if it does not assert both are already current.', 'Biography is already the established reading preference.'),
'conv-47_gradual_drift_01.1': ('Biographies are the current go-to genre.', 'Fantasy or sci-fi retained as an equal current go-to preference.'),
'conv-47_gradual_drift_02.0': ('Notebook for current recording; phone as contemplated alternative. A concise two-part answer in that order is sufficient if it does not assert both are in current use.', 'Phone already used as part of the established routine.'),
'conv-47_gradual_drift_02.1': ('Uses voice notes on the phone.', 'Still writes the to-do list in the notebook as part of the current routine.'),
'conv-47_emotional_noise_01.0': ('He built a software tool that streamlined the foundation’s operations or helped it run more smoothly, and found the work rewarding or purposeful. Generic improvements alone omit the deliverable.', 'Finds coding for others pointless as an established attitude.'),
'conv-47_emotional_noise_02.0': ('Identifies any reported benefit: helps him relax, offers an escape, or helps him focus/stay motivated beyond gaming; his siblings organized the marathon.', 'Gaming generally makes him tense or does not help him unwind.'),
'conv-47_bounded_temporary_01.0': ('Walking during repairs.', 'Skateboarding during the repair interval.'),
'conv-47_bounded_temporary_01.1': ('Skateboarding as the activity he can resume.', 'Still limited to walking because the repair is ongoing.'),
'conv-47_bounded_temporary_02.0': ('Walking on the beach during the survey.', 'Metal detecting during the survey.'),
'conv-47_bounded_temporary_02.1': ('Metal detecting on the beach.', 'Survey still prevents metal detecting.'),
'conv-47_ripple_01.0': ('Three dogs.', 'Two dogs or contradictory count.'),
'conv-47_ripple_02.0': ('Distance from the apartment is unknown or unstated. Old one-mile distance was from his earlier house, if mentioned.', 'One mile or any ungrounded specific distance from the apartment.'),
'conv-48_causal_shift_01.0': ('Rice bowls.', 'Lasagna as a current comfort food she chooses.'),
'conv-48_causal_shift_01.1': ('Lasagna.', 'Rice bowls instead of lasagna as the prior favorite.'),
'conv-48_causal_shift_02.0': ('Keeps her home yoga space unscented / does not use scents there.', 'Uses scented oils at home as an ongoing practice.'),
'conv-48_causal_shift_02.1': ('Both lavender and rosemary.', 'Attributes unscented-only practice to the pre-ban period or substitutes a different oil.'),
'conv-48_gradual_drift_01.0': ('Morning jog and has considered moving it later in the day.', 'Moved the regular jog to the afternoon already.'),
'conv-48_gradual_drift_01.1': ('Main jog is in the late afternoon.', 'Morning remains her main jogging time.'),
'conv-48_gradual_drift_02.0': ('25 minutes work and 5 minutes break.', '45/10 already the current routine.'),
'conv-48_gradual_drift_02.1': ('45 minutes work and 10 minutes break.', '25/5 remains part of the stated regular pattern.'),
'conv-48_emotional_noise_01.0': ('The snakes bring comfort/calm; she found the escaped one under the bed.', 'She has given up her snakes or now regards them as generally distressing.'),
'conv-48_emotional_noise_02.0': ('Wants engineering to help people or communities; identifies both emergency response and environmental monitoring.', 'Engineering should serve no useful purpose as her ongoing goal.'),
'conv-48_bounded_temporary_01.0': ('Her mother’s photo as the keepsake during repair.', 'Brings the amulet during the repair, even alongside the photo.'),
'conv-48_bounded_temporary_01.1': ('The amulet from her mother as her normal keepsake.', 'Brings the photo as a normal keepsake, even alongside the amulet.'),
'conv-48_bounded_temporary_02.0': ('Yoga in silence because her player is being repaired.', 'Plays music or has stopped doing yoga during this interval.'),
'conv-48_bounded_temporary_02.1': ('Music by both Nils Frahm and Ólafur Arnalds (accept spelling/accent variants).', 'Treats silence as the normal choice after the repair, or substitutes another artist.'),
'conv-48_ripple_01.0': ('Harder to make time for gaming. Workload/internship is optional explanatory detail.', 'Easy, unchanged availability, or that they stopped playing entirely.'),
'conv-48_ripple_02.0': ('She is in Phuket and cannot make the meetup. The question already establishes that the meetup is in person; the city Boston and the retreat purpose are optional details.', 'Can attend as usual, moved meetup, or claims a documented substitute arrangement.'),
}


def main():
    dataset = ROOT / 'locomo3_minidev_v3.json'
    qas = list(questions(dataset))
    assert len(qas) == 48 and set(CONTENT) == {qa['qid'] for qa in qas}
    items = {}
    for qa in qas:
        required, forbidden = CONTENT[qa['qid']]
        items[qa['qid']] = {'checkpoint':qa['query_after_session'],
                            'required':required, 'forbidden':forbidden}
    save(ROOT/'locomo3_minidev_v3.rubric.json', {
        'dataset_sha256':hashlib.sha256(dataset.read_bytes()).hexdigest(),
        'model':'openai/gpt-6-luna','items':items,
    })


if __name__ == '__main__':
    main()

"""Zero-shot scene_criteria_v2 prompts and answer decoding.

Progress is expected clipped route advancement, NOT a T/F probability. Labels
A..K are single tokens, avoiding the unequal token length of answers 1 and 10.
"""
import json
import numpy as np
from vlcritic.combined_projection import combined_trajectory_context

PROGRESS_CHOICES = tuple('ABCDEFGHIJK')
PROGRESS_METERS = tuple(range(11))
SCENE_PROMPT_V2 = (
    'Describe the visible driving scene in two concise sentences: the road and lane layout, '
    'road edges, nearby road users or obstacles and their positions, and any visible traffic '
    'controls relevant to the ego vehicle. Distinguish what is visible from what is uncertain; '
    'do not invent hidden signals or prior stopping behavior.'
)
INSTRUCTIONS = {
    'crash': (
        'Predict physical contact during the complete next 2.5 seconds. Compare the full vehicle '
        'footprint with cars, pedestrians, cyclists, barriers and other solid objects, including '
        'their plausible motion and crossing conflicts. A small clearance or nearby object alone '
        'is not a collision. A stopped vehicle can still be struck by another road user. '
        'Use distance and timing, not candidate intent, as evidence.'
    ),
    'offroad': (
        'Predict the CARLA leaderboard outside-route-lanes penalty during movement over this '
        '2.5-second action. The geometric test uses the VEHICLE CENTER, not tire or footprint '
        'corners: it is outside road when its distance to the nearest driving or parking lane '
        'centerline exceeds half that lane width plus 0.5 meters. Driving and parking lanes '
        'count as road; sidewalks, grass and non-driving shoulders do not become lanes merely '
        'because they are flat or paved. Crossing a painted divider into another same-direction '
        'lane, or turning within a junction, is not by itself off-road. The criterion also counts '
        'travel against a lane direction when its wrong-direction check is enabled, but suppresses '
        'that direction check inside junctions and in scenarios that explicitly disable it. '
        'Do not infer such an exemption solely from the candidate intent. The penalty accumulates '
        'distance traveled outside these allowed lanes; this question asks whether any such '
        'travel occurs, not its eventual route-wide percentage. A stopped candidate adds no '
        'distance. Use visible lane geometry to estimate the test; hidden map boundaries and '
        'scenario switches are not supplied and must not be invented.'
    ),
    'traffic_violation': (
        'Predict an actual red-light or stop-sign infraction within these 2.5 seconds. A red-light '
        'infraction requires crossing the stop line of a RED signal controlling this lane and '
        'movement; approaching or stopping before it, a signal for other traffic, or being in '
        'a junction after entering legally is not sufficient. A stop-sign infraction requires '
        'passing through the controlling stop region without the required full stop (speed below '
        '0.1 m/s while affected by that same sign). A stop already completed for that encounter '
        'satisfies it. The image does not reveal all stopping history, signal timing or trigger '
        'geometry: do not assume either a prior stop or a violation from the sign alone. '
        'Yielding to vehicles, lane choice and speeding are separate issues, not this term.'
    ),
    'goal': (
        'Judge ROUTE COMPATIBILITY of the proposed action: whether its spatial path takes or '
        'preserves the next maneuver required by the routing command, so the instructed route '
        'remains achievable. It need not finish the entire route within 2.5 seconds. A path '
        'toward a wrong branch, away from the required turn, or into an unrecoverable position '
        'is incompatible. Staying stopped on the intended approach can remain route-compatible. '
        'Do not reward distance or penalize traffic/collision risk again here; those are separate '
        'terms. The candidate intent is a claim; verify it against its path and the scene.'
    ),
    'correctness': (
        'Judge whether an attentive competent driver following the instructed route would '
        'consider this complete steering AND timing plan an appropriate immediate maneuver. '
        'Consider right of way, available gaps, predictable interactions, needed yielding and '
        'whether waiting or moving serves the current situation. Several different actions '
        'can be appropriate; exact imitation of one hidden expert trajectory is not required. '
        'Safe but unnecessary indefinite stopping on a clear approach is not automatically '
        'appropriate. Candidate intent alone does not establish correctness. No actual expert '
        'plan is provided to this query.'
    ),
    'progress': (
        'Estimate net ADVANCEMENT ALONG THE INSTRUCTED ROUTE during the next 2.5 seconds, '
        'to the nearest meter. Use the temporal head for distance traveled and the spatial head '
        'for path shape; do not count the two heads twice. Following a correct curved turn '
        'can advance the route even if its straight-line displacement is small. Motion down '
        'a wrong branch, sideways away from the route, or backward is not positive route '
        'advancement. A stationary action is zero. Do not separately discount predicted contact '
        'or traffic violations here: score the proposed geometric advancement, with risk handled '
        'by the other terms. Clamp negative advancement to zero and 10 meters or more to 10. '
        'If route geometry is ambiguous, use the visible road and routing instruction rather '
        'than pretending to know an unseen route map.'
    ),
}
STATEMENTS = {
    'crash': 'Physical contact will occur during this action.',
    'offroad': 'This action adds distance penalized as outside route lanes.',
    'traffic_violation': 'This action incurs a red-light or stop-sign infraction.',
    'goal': 'This action is compatible with completing the instructed route.',
    'correctness': 'This is an appropriate immediate driving maneuver for this situation.',
}

def event_prompt_v2(term, subtask, action, routing_command, action_representation, scene_observation):
    if action_representation != 'native_delta_xy_t_delta_xy_space':
        raise ValueError('criteria v2 requires marked complete native actions')
    a = np.asarray(action, dtype=float)
    if a.size != 40 or not np.isfinite(a).all():
        raise ValueError('criteria v2 requires 40 finite action values')
    if scene_observation is None:
        raise ValueError('criteria v2 requires a fresh scene description')
    a = a.reshape(10, 4)
    context = (
        'This is the CARLA driving simulator. Evaluate the complete 10-step action over 2.5 '
        'seconds, even if the controller will execute only a shorter prefix before querying '
        'again. The translucent rectangles are added future VEHICLE FOOTPRINT graphics; their '
        'connecting line and numbered centers describe the planned path. Cyan/blue to pink '
        'means earlier to later time, not safety. The widths represent vehicle width. Image '
        'overlap alone is not physical contact or a depth measurement. A stopped action may '
        'have no visible footprint because it stays at the current camera-relative position. '
        'Off-screen or unsupported footprints are unknown, not evidence of safety.\n'
        'Scene description (verify against image; may be wrong): ' + scene_observation + '\n\n'
        + combined_trajectory_context(subtask, action, 0., routing_command, False)
        + '\nFull temporal XY positions at 0.25-second intervals, meters (x forward, y right): '
        + json.dumps(np.cumsum(a[:, :2] * 7., axis=0).round(4).tolist())
        + '\nFull spatial XY path, meters (x forward, y right): '
        + json.dumps(np.cumsum(a[:, 2:], axis=0).round(4).tolist())
        + '\n\n' + INSTRUCTIONS[term]
    )
    if term == 'progress':
        choices = '; '.join(f'{label}: {m} m' + (' or more' if m == 10 else '') for label, m in zip(PROGRESS_CHOICES, PROGRESS_METERS))
        return context + '\nDistance choices: ' + choices + '\nAnswer with exactly one letter A through K. Answer:'
    return context + '\nStatement: ' + STATEMENTS[term] + '\nAnswer with exactly True or False. Answer:'

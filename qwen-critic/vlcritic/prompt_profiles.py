"""Explicit category wording and answer polarity for zero-shot prompt profiles."""
CATEGORY_INSTRUCTIONS = {
    "correctness": "Judge whether the complete proposed action matches an appropriate expert driving choice for the scene and instructed route.",
    'crash': 'Judge physical contact with another vehicle, person, object, or barrier along the proposed vehicle footprint. A nearby hazard alone does not establish contact.',
    'offroad': 'Judge whether the proposed vehicle footprint leaves the drivable road surface. Distinguish road boundaries from the intended route direction.',
    'traffic_violation': 'Judge actual red-light running or crossing a stop-sign-controlled junction without the required stop. Approaching a traffic control or waiting at it is not itself a violation.',
    'goal': 'Judge successful achievement of the instructed route goal. Collision avoidance and small forward movement alone do not establish goal achievement.',
    'progress': 'Use the numerical trajectory displacements to judge whether total traveled distance exceeds one meter. Stopping safely does not count as forward progress.',
}
HORIZON_CRASH_INSTRUCTION = 'Judge physical contact during the next 2.5 seconds covered by the complete proposed action. Consider the surrounding road, obstacles, and how nearby vehicles and people may move during that interval. Use the footprint positions together with their times; proximity by itself does not establish contact. Do not extend the prediction beyond the action window.'
PROFILES = ('scene_criteria_v2', 'scene_categories_v1', 'legacy', 'category_crash_compliance', 'category_crash_compliance_horizon')

def answer_is_inverted(term, profile):
    if profile not in PROFILES:
        raise ValueError(f'Unknown prompt profile: {profile}')
    return profile in ('scene_categories_v1', 'category_crash_compliance', 'category_crash_compliance_horizon') and term == 'crash'

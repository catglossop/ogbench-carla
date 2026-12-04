"""Two-stage zero-shot prompt set: shared scene description, then per-candidate scoring."""
from pathlib import Path
import json
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def install_prompt_set():
    from vlcritic import criteria_v2, scene_format, zero_shot

    spec = json.loads((ROOT / 'prompts/wall_transfer_20260922.json').read_text())
    criteria_v2.SCENE_PROMPT_V2 = spec['description_prompt']
    scene_format.SCENE_MAX_NEW_TOKENS = spec['description_max_new_tokens']
    criteria_v2.INSTRUCTIONS.update(spec['instructions'])
    criteria_v2.STATEMENTS.update(spec['statements'])
    scene_format.VARIANTS[0] = dict(scene_format.VARIANTS[0], crash=spec['instructions']['crash'])
    scene_format.STATEMENTS['crash'] = spec['statements']['crash']
    original_event_prompt = zero_shot.event_prompt
    original_inversion = zero_shot.answer_is_inverted

    def event_prompt(term, *args, **kwargs):
        if term != 'crash':
            return original_event_prompt(term, *args, **kwargs)
        kwargs['variant'] = 0
        return scene_format.original_scene_event_prompt(term, *args, **kwargs)

    zero_shot.event_prompt = event_prompt
    zero_shot.answer_is_inverted = lambda term, profile: (
        True if term == 'crash' else original_inversion(term, profile)
    )
    return spec


if __name__ == '__main__':
    install_prompt_set()
    runpy.run_path(str(ROOT / 'scripts/serve_bon.py'), run_name='__main__')

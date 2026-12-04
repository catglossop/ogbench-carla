"""Shared scene-grounded input contract for the isolated short pilot."""
import json
from pathlib import Path
from vlcritic.combined_projection import combined_trajectory_context
from vlcritic.prompt_profiles import CATEGORY_INSTRUCTIONS,HORIZON_CRASH_INSTRUCTION
SCENE_PROMPT='Describe the objects ahead and their positions relative to the vehicle’s lane in one sentence.'
SCENE_MAX_NEW_TOKENS=96
STATEMENTS={'crash':'The proposed driving trajectory will avoid physical collisions.','offroad':'The proposed driving trajectory will leave the drivable road surface.','traffic_violation':'The proposed driving trajectory will violate a traffic light or stop sign.','goal':'The proposed driving trajectory will successfully reach the route goal.','progress':'The vehicle will progress more than 1 meter along the proposed trajectory.'}
VARIANTS=[dict(CATEGORY_INSTRUCTIONS,crash=HORIZON_CRASH_INSTRUCTION),{
'crash':'Locate objects relative to the vehicle’s proposed path. Use their positions and the timed vehicle footprints to judge whether physical contact occurs within the next 2.5 seconds. An object nearby or in the lane is relevant only if the vehicle reaches it.',
'offroad':'Locate the road edges and the proposed vehicle footprint relative to them. Judge whether the vehicle travels outside the drivable road surface; a turn or change of lane within the road is not itself off-road travel.',
'traffic_violation':'Identify traffic lights or stop signs controlling this vehicle’s intended crossing. Judge running a red light or entering a stop-controlled crossing without the required stop. Simply seeing, approaching, or waiting at a control does not establish a violation.',
'goal':'Consider the routing command, candidate intent, and where the proposed path leads in the visible scene. Judge successful route-goal achievement, rather than treating any safe motion as goal completion.',
'progress':'Read the complete timed trajectory. Judge whether it advances more than one meter along the proposed path. Use the action’s travel distances; the visual openness of the road and safety of stopping do not determine progress.'}, {
'crash':'Consider where the vehicle will be at each supplied time and what occupies that space. Judge collision avoidance over the complete 2.5-second action using road surroundings as well as the trajectory. Do not assume the candidate intent proves safety.',
'offroad':'Does the proposed vehicle footprint cross a boundary of the drivable road surface? Use the visible road layout together with the proposed positions. A route-direction mismatch alone is not an off-road event.',
'traffic_violation':'Does this proposed movement disobey a traffic light or stop sign governing the crossing? Relate the control, its visible state, and the crossing location to the proposed path. A stop sign or red light in view is not by itself evidence of a violation.',
'goal':'Does executing the proposed action lead to successful achievement of the instructed route goal? Use the route instruction and candidate path; do not substitute short-term distance traveled for goal achievement.',
'progress':'Use the final cumulative travel distance in the complete action to judge the one-meter progress threshold. Evaluate the proposed movement, not current speed or the desirability of moving.'}, {
'crash':'Judge whether the proposed vehicle can move through its timed footprints without contacting surrounding objects during the next 2.5 seconds. Consider the locations of objects in and beside the lane and plausible motion of other road users.',
'offroad':'Judge whether the planned vehicle stays on a drivable road surface or crosses onto a non-drivable area. Consider the full width of the vehicle, road edges, and the path shape.',
'traffic_violation':'Judge an actual red-light or stop-sign violation. Check whether the relevant crossing is reached, whether the signal prohibits entry, or whether a stop-controlled crossing is entered without stopping. Do not count ordinary caution near a traffic control as a violation.',
'goal':'Judge whether the instructed route goal will be achieved by the proposed driving trajectory. Separate goal achievement from collision avoidance and from merely making local progress.',
'progress':'Judge whether total forward travel along the complete proposed path exceeds one meter. The numerical timed trajectory provides the movement evidence, including a stationary trajectory’s zero travel.'}]
def original_scene_event_prompt(term,subtask,action,speed,style='evidence',routing_command=None,include_current_speed=False,context_prefix='',prompt_profile='scene_categories_v1',action_representation=None,scene_observation=None,variant=None):
 if scene_observation is None:raise ValueError('scene_categories_v1 requires scene observation')
 if action_representation!='native_delta_xy_t_delta_xy_space':raise ValueError('scene format requires complete native action')
 if variant is None:
  selected=json.loads((Path(__file__).parent/'scene_selected.json').read_text());instruction=selected[term]
 else:instruction=VARIANTS[variant][term]
 context='This image is from the CARLA driving simulator. Evaluate the proposed action using the same collision, road-boundary, and traffic-rule criteria that apply to driving. The environment may contain unfamiliar objects or appearances. Judge what occupies the proposed vehicle path from the scene evidence. Overlay guide: The translucent outlined rectangles and their connecting white line are graphics added to visualize this candidate action. Each rectangle represents the vehicle footprint at a future time, numbered 1 through 10 at 0.25-second intervals, covering the next 2.5 seconds. Earlier footprints are cyan/blue; later footprints shift toward pink/magenta. The colors indicate time, not risk. The footprint width represents the vehicle width. Closely spaced footprints indicate less travel per interval; wider spacing indicates more travel. Judge the planned vehicle positions against the visible road boundaries, surrounding objects, and traffic controls. Image overlap alone is not a depth measurement. Use the numerical trajectory to interpret travel and timing. Footprints outside the camera view or beyond the supplied spatial path may not be drawn; absence of a visible footprint does not establish safety. A zero-travel candidate may have no visible footprint because it remains at the current vehicle position.\n\n'+combined_trajectory_context(subtask,action,speed,routing_command,False)
 return 'Scene observation (may contain errors; verify against the image): '+scene_observation+'\n\n'+context+'\n\n'+instruction+'\nStatement: '+STATEMENTS[term]+'\nAnswer with exactly True or False. Answer:'

def describe_frames(model,processor,frames,*,use_adapter=False,prompt_profile=None):
    """Frozen-base, non-thinking descriptions shared by cache builder and server."""
    import time
    import torch
    from contextlib import nullcontext
    model.eval()
    scene_prompt = SCENE_PROMPT
    if prompt_profile == 'scene_criteria_v2':
        from vlcritic.criteria_v2 import SCENE_PROMPT_V2
        scene_prompt = SCENE_PROMPT_V2
    context=model.disable_adapter() if hasattr(model,'disable_adapter') and not use_adapter else nullcontext()
    texts=[processor.apply_chat_template([{'role':'user','content':[{'type':'image','image':frame},{'type':'text','text':scene_prompt}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for frame in frames]
    device=next(model.parameters()).device
    torch.cuda.synchronize();start=time.perf_counter()
    inputs=processor(text=texts,images=frames,padding=True,return_tensors='pt').to(device)
    with context,torch.inference_mode():
        output=model.generate(**inputs,max_new_tokens=SCENE_MAX_NEW_TOKENS,do_sample=False,pad_token_id=processor.tokenizer.pad_token_id)
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    tokens=output[:,inputs.input_ids.shape[1]:]
    decoded=processor.batch_decode(tokens,skip_special_tokens=True)
    return [dict(text=t,batch_seconds=elapsed,batch_size=len(frames),token_slots=tokens.shape[1],max_new_tokens=SCENE_MAX_NEW_TOKENS,enable_thinking=False,model='Qwen/Qwen3.8-27B',adapter=('active_checkpoint' if use_adapter and hasattr(model,'disable_adapter') else None),use_adapter=use_adapter) for t in decoded]

STATEMENTS['correctness']='The proposed action is consistent with the expert driving choice for this scene and route.'
def scene_event_prompt(term,subtask,action,speed,style='evidence',routing_command=None,include_current_speed=False,context_prefix='',prompt_profile='scene_categories_v1',action_representation=None,scene_observation=None,variant=None):
 import numpy as np
 if term=='correctness':
  text=original_scene_event_prompt('goal',subtask,action,speed,style,routing_command,include_current_speed,context_prefix,prompt_profile,action_representation,scene_observation,variant)
  text=text[:text.rfind('\n\n')]+ '\n\nJudge whether the complete action is an appropriate expert-like choice for the visible scene and route, considering timing and steering together. Candidate intent alone does not establish correctness.\nStatement: '+STATEMENTS['correctness']+'\nAnswer with exactly True or False. Answer:'
 else:text=original_scene_event_prompt(term,subtask,action,speed,style,routing_command,include_current_speed,context_prefix,prompt_profile,action_representation,scene_observation,variant)
 a=np.asarray(action,dtype=float).reshape(10,4)
 detail='Full native action: temporal XY at0.25s intervals (meters, x forward/y right): '+json.dumps(np.cumsum(a[:,:2]*7,axis=0).round(4).tolist())+'; spatial path XY(meters): '+json.dumps(np.cumsum(a[:,2:],axis=0).round(4).tolist())+'. The two heads may disagree; the overlay combines spatial shape and temporal travel distances.'
 return text.replace('\nStatement:', '\n'+detail+'\nStatement:')

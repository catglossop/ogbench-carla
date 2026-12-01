"""Copied 2026-11-30 from /raid/users/celine/cast-historical-recreation-20261102/runtime-qwen27b-everyframe-20261125/everyframe_capture.py
(Celine's read-only every-tick recorder) for the residual-RL frozen evals with clean frames + waypoints saved separately."""
from pathlib import Path
import json,time
import numpy as np
from PIL import Image

def safe(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):safe(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [safe(v) for v in x]
 if x is None or isinstance(x,(str,int,float,bool)):return x
 return str(x)

def _strip_sensor_images(info):
 """Drop raw camera arrays from info['sensors'] (they duplicate the saved PNG frames; ~11 MB per row)."""
 if not isinstance(info,dict) or not isinstance(info.get('sensors'),dict):return info
 sens=dict(info['sensors'])
 for k,v in list(sens.items()):
  if isinstance(v,(tuple,list)) and len(v)==2 and isinstance(v[1],np.ndarray) and v[1].ndim>=2:
   sens[k]=[v[0],f'stripped {tuple(v[1].shape)} array: see frames/*.png']
 return dict(info,sensors=sens)

def append(path,row):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a') as f:f.write(json.dumps(safe(row),allow_nan=False)+'\n')

def install(env,root):
 root=Path(root);root.mkdir(parents=True,exist_ok=True);reset=env.reset;step=env.step;state={'episode':0,'index':0,'previous':None}
 def snapshot():
  out={}
  try:
   snap=env.evaluator.world.get_snapshot();out.update(carla_frame=int(snap.frame),sim_time_s=float(snap.timestamp.elapsed_seconds),delta_seconds=float(snap.timestamp.delta_seconds))
  except (AttributeError,RuntimeError):pass
  try:
   actor=env._ego_actor();out['ego_matrix']=actor.get_transform().get_matrix()
  except (AttributeError,RuntimeError,TypeError):pass
  sensors=getattr(env.evaluator.manager,'last_agent_input',{}) or {};out['sensor_frames']={k:int(v[0]) for k,v in sensors.items() if isinstance(v,(tuple,list)) and len(v)==2 and isinstance(v[0],(int,np.integer))}
  return out
 def frame(obs,info,reward=None,terminated=False,truncated=False):
  ep=state['episode'];idx=state['index'];front=np.asarray(obs['image_viz'],dtype=np.uint8);name=f'{idx:06d}.png';dest=root/'frames'/f'episode{ep:03d}'/name;dest.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(front.copy()).save(dest,compress_level=1)
  policy_path=None
  if 'image' in obs:
   pp=root/'policy_frames'/f'episode{ep:03d}'/name;pp.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(np.asarray(obs['image'],dtype=np.uint8).copy()).save(pp,compress_level=1);policy_path=str(pp.relative_to(root))
  row=dict(episode=ep,observation_index=idx,image=str(dest.relative_to(root)),policy_image=policy_path,width=front.shape[1],height=front.shape[0],routing_command=obs.get('routing_command'),ego_state=obs.get('state'),reward=reward,terminated=bool(terminated),truncated=bool(truncated),info=_strip_sensor_images(info),**snapshot());append(root/'annotations'/f'episode{ep:03d}.jsonl',row);state['previous']=row;return row
 def wrapped_reset(*args,**kwargs):
  result=reset(*args,**kwargs);state.update(episode=state['episode']+1,index=0);frame(result[0],result[1]);return result
 def wrapped_step(action,*args,**kwargs):
  before=state['previous'];idx=state['index'];action_copy=np.asarray(action).copy();result=step(action,*args,**kwargs);obs,reward,terminated,truncated,info=result;state['index']+=1;after=frame(obs,info,float(reward),terminated,truncated);control=getattr(env,'_last_control',None);actuator={k:safe(getattr(control,k,None)) for k in ['throttle','steer','brake','hand_brake','reverse','gear']};append(root/'actions'/f'episode{state["episode"]:03d}.jsonl',dict(episode=state['episode'],step_index=idx,pre_observation_index=idx,post_observation_index=idx+1,pre_carla_frame=(before or {}).get('carla_frame'),post_carla_frame=after.get('carla_frame'),normalized_policy_action=action_copy,applied_control=actuator));(root/'progress.json').write_text(json.dumps(dict(episode=state['episode'],frames=state['index']+1,actions=state['index'],last_carla_frame=after.get('carla_frame'),terminal=bool(terminated or truncated),updated=time.time()),indent=2));return result
 env.reset=wrapped_reset;env.step=wrapped_step
 print('[everyframe] raw PNG + actions + annotations enabled; one observation per driving tick, no video stride',flush=True)

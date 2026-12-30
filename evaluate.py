from plan import *
import inference as sim
import numpy as np
import torch,jax,imageio.v2 as io
from contextlib import nullcontext
device=sim.default_torch_device(None)
cfg=sim.registry.get_default_config(sim.ENV_NAME)
sim.apply_mjx_overrides_to_playground_cfg(cfg)
env=sim.registry.load(sim.ENV_NAME,config=cfg)
reset,step=jax.jit(env.reset),jax.jit(env.step)
runner=None
for name in sys.argv[1:]:
    d=Path('logs')/name
    path=d / ('model_'+str(int((d/'trained').read_text())-1)+'.pt')
    assert path.is_file(),path
    torch.manual_seed(42)
    if runner is None: runner=sim.build_runner(str(path),device)
    else: runner.load(str(path),map_location=device)
    policy=runner.get_inference_policy(device=device)
    rows=[]
    with (io.get_writer(str(d/'video.mp4'),fps=1/env.dt/2,codec='libx264') if os.getenv('NO_VIDEO')!='1' else nullcontext()) as video:
        for i in range(10):
            traj,reward,g,s,e=sim.rollout_single_episode(env,policy,jax.random.PRNGKey(42+i),cfg.episode_length,isinstance(env.observation_size,dict),reset,step)
            assert math.isfinite(float(e)) and bool(s)==(float(e)<.05)
            row=dict(seed=42+i,reached=bool(traj[-1].info['reached_box']),grasp=bool(g),success=bool(s),distance=float(e))
            xyz=np.stack([sim._box_pos(t) for t in traj])
            row['max_xy_shift_mm']=float(np.linalg.norm(xyz[:,:2]-xyz[0,:2],axis=1).max()*1000)
            rows.append(row)
            print(name,'Эпизод',i+1,row,flush=True)
            if video is not None:
                for frame in env.render(traj[::2],height=480,width=640):
                    video.append_data(frame)
            del traj
    (d/'episodes.json').write_text(json.dumps(rows,indent=2))

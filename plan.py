from pathlib import Path
import subprocess,sys,os,json,shutil,re,math,csv
from statistics import mean
jobs={
'baseline': ('', 'Исходная конфигурация задаёт точку сравнения.'),
'max_iters_500': ('MAX_ITERS = 500', 'При меньшем числе обновлений ожидаю более низкие награду и SR.'),
'box_target_strong': ('env_cfg.reward_config.scales.box_target = 40.0','Ожидаю роста награды и SR. После сближения с кубом движение к цели даёт больше награды.'),
'qpos_strong': ('env_cfg.reward_config.scales.robot_target_qpos = 30.0','Ожидаю роста награды и снижения SR. Удержание исходной позы может стать выгоднее переноса.'),
'gripper_off': ('env_cfg.reward_config.scales.gripper_box = 0.0','Ожидаю снижения награды и SR. Без поощрения за сближение агенту сложнее впервые достичь куба и активировать box_target.')}
def make_train(name):
    s=Path('original.txt').read_text()
    change=jobs[name][0]
    line='    raw_env = registry.load'
    extra=(change+'\n    ' if change.startswith('env_cfg') else '')+"""print("reward_config.scales",env_cfg.reward_config.scales)
    with open(os.path.join(log_dir,"environment.json"),"w") as stream:
        json.dump(dict(num_envs=num_envs,scales=env_cfg.reward_config.scales.to_dict()),stream)
    torch.manual_seed(args.seed)
    """
    assert s.count(line)==1
    return s.replace(line,'    '+extra+line.strip()).replace('    cfg_dict["seed"]','    print("learning_rate",cfg_dict["algorithm"]["learning_rate"])\n    cfg_dict["seed"]')
def launch(args,d,log):
    with (d/log).open('w') as f:
        with subprocess.Popen([sys.executable,'-u',*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as p:
            for line in p.stdout:
                f.write(line)
                if 'Эпизод' in line or 'завершено за' in line or re.search(r'iteration (\d*00|\d{1,2})/',line):print(line.strip(),flush=True)
            if p.wait():
                f.flush()
                raise RuntimeError((d/log).read_text()[-2500:])
def train(name,envs,iters):
    d=Path('logs')/name
    d.mkdir(exist_ok=True,parents=True)
    (d/'hypothesis.txt').write_text(jobs[name][1])
    s=make_train(name)
    (d/'train.py').write_text(s)
    original=Path('train.py').read_text()
    args=['train.py','--exp_name',name,'--max_iters',iters,'--num_envs',envs,'--seed',1]
    (d/'command.txt').write_text('python3 '+' '.join(map(str,args)))
    try:
        Path('train.py').write_text(s)
        launch(args,d,'train.log')
    finally:
        Path('train.py').write_text(original)
    assert (d/f'model_{iters-1}.pt').exists()
    (d/'trained').write_text(str(iters))

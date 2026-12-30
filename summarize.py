"""Rebuild the comparison and figures from local experiment logs. No GPU required."""
import csv, json, re, math
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plan import jobs

def collect(folder):
    name=folder.name
    cfg=json.loads((folder/'config.json').read_text())
    env=json.loads((folder/'environment.json').read_text())
    count=500 if name=='max_iters_500' else 1001
    assert cfg['max_iterations']==count==int((folder/'trained').read_text())
    assert cfg['seed']==1 and env['num_envs']==4096 and cfg['algorithm']['learning_rate']==.001
    expected=dict(gripper_box=4.,box_target=8.,robot_target_qpos=.3,no_floor_collision=.25)
    if jobs[name][0].startswith('env_cfg'):
        k,v=jobs[name][0].split(' = ')
        expected[k.split('.')[-1]]=float(v)
    assert env['scales']==expected
    log=(folder/'train.log').read_text()
    assert [int(i) for i in re.findall(r'Learning iteration (\d+)/',log)]==list(range(count))
    rewards=[float(i) for i in re.findall(r'Mean reward:\s*([\d.\-+eE]+)',log)]
    secs=int(re.findall(r'Обучение завершено за (\d+) с',log)[-1])
    with (folder/'curve.csv').open() as f:
        curve=[(int(r['iteration']),float(r['mean_reward'])) for r in csv.DictReader(f)]
    assert [v for i,v in curve]==rewards and curve[-1][0]==count-1
    assert (folder/f'model_{count-1}.pt').stat().st_size>0 and (folder/'video.mp4').stat().st_size>0
    episodes=json.loads((folder/'episodes.json').read_text())
    assert [r['seed'] for r in episodes]==list(range(42,52))
    assert all(math.isfinite(r['distance']) and r['success']==(r['distance']<.05) for r in episodes)
    counts=[sum(r[key] for r in episodes) for key in ('reached','grasp','success')]
    return [name,jobs[name][0] or '—',(folder/'command.txt').read_text().strip(),count,env['num_envs'],rewards[-1],*counts,secs,round(mean(r['distance'] for r in episodes)*1000,2)],curve

def main():
    rows=[]
    for name in jobs:
        folder=Path('logs')/name
        if name=='gripper_off' and not folder.exists():continue
        row,curve=collect(folder)
        base=rows[0][0] if rows else row
        row.extend([round(row[5]-base[5],2),10*(row[8]-base[8]),row[9]-base[9],jobs[name][1]])
        rows.append((row,curve))
        print(name,'SR',row[8],'/ 10','mean_reward',row[5])
    with open('comparison.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['Эксперимент','Изменение','Команда','Итерации','Среды','mean_reward','Сближение / 10','Подъём / 10','SR / 10','Время, с','Средняя ошибка, мм','Δ награды','Δ SR, п. п.','Δ времени, с','Гипотеза'])
        w.writerows(r for r,_ in rows)
    fig,axes=plt.subplots((len(rows)+1)//2,2,figsize=(11,3.1*((len(rows)+1)//2)),layout='constrained')
    for ax,(r,c) in zip(axes.flat,rows):
        ax.plot(*zip(*c),color='#08786f',lw=1.15)
        ax.set_title(r[0],loc='left',fontweight='bold',color='#182d48')
        ax.set_title(f'SR  {r[8]}/10',loc='right',color='#a34119')
        ax.set(xlabel='Итерация PPO',ylabel='Средняя награда')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(alpha=.18)
    if len(rows)%2:
        last=axes.flat[-1]
        labels=[r[0] for r,_ in rows]
        scores=[r[8] for r,_ in rows]
        last.barh(labels,scores,color='#08786f',height=.54)
        last.invert_yaxis()
        last.set(xlim=(0,11.8),xticks=range(0,11,2),xlabel='Успешные эпизоды из 10')
        last.set_title('Доставка к цели',loc='left',fontweight='bold',color='#182d48')
        last.spines[['top','right','left']].set_visible(False)
        last.tick_params(axis='y',length=0)
        for k,score in enumerate(scores):
            last.text(score+.2,k,str(score)+'/10',va='center',color='#182d48')
    fig.suptitle('Обучение PandaPickCube  ·  шкала награды у каждой серии своя',fontsize=15)
    fig.savefig('curves.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':main()

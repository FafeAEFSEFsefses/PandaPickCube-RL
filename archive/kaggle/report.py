from plan import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def summarize(test=False):
    data=[]
    fig,axes=plt.subplots(3,2,figsize=(11,9),layout='constrained')
    for ax,name in zip(axes.flat,jobs):
        d=Path('logs')/name
        if not (d/'episodes.json').exists(): ax.axis('off');continue
        txt=(d/'train.log').read_text()
        points=[]
        for i,block in re.findall(r'Learning iteration (\d+)/(.*?)(?=Learning iteration |\Z)',txt,re.S):
            m=re.search(r'Mean reward:\s*([-+.0-9eE]+)',block)
            if m: points.append((int(i),float(m[1])))
        count=int((d/'trained').read_text())
        assert points and points[-1][0]==count-1 and all(math.isfinite(v) for i,v in points), name
        sec=int(re.findall(r'Обучение завершено за (\d+) с',txt)[-1])
        with (d/'curve.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['iteration','mean_reward']);w.writerows(points)
        ax.plot(*zip(*points),color='#00746f',lw=1.3,marker='.' if test else None)
        ax.set(title=name,xlabel='Итерация',ylabel='mean_reward')
        ax.grid(alpha=.21)
        rows=json.loads((d/'episodes.json').read_text())
        assert len(rows)==10 and [r['seed'] for r in rows]==list(range(42,52))
        a,g,k=[sum(r[key] for r in rows) for key in ['reached','grasp','success']]
        r=points[-1][1]
        if name=='baseline':br,bk,bt=r,k,sec
        scales=json.loads((d/'environment.json').read_text())
        params=json.loads((d/'config.json').read_text())
        label='short_run_6' if test and name=='max_iters_500' else name
        if test: ax.set_title(label)
        tail=[v for i,v in points[-50:]]
        trend=round(tail[-1]-tail[0],2)
        desc=f'Сближение до 12 мм в {a} эп., подъём в {g}, куб у цели в конце в {k}.'
        delta=round(r-br,2)
        data.append([label,('MAX_ITERS = 6' if label=='short_run_6' else jobs[name][0] or '—'),(d/'command.txt').read_text(),scales['num_envs'],count,params['algorithm']['learning_rate'],r,f'{k}/10',f'{delta:+.2f}',f'{k-bk:+d}/10',sec,f'{sec-bt:+d}',desc,jobs[name][1],len(tail),trend,round(max(tail)-min(tail),2)])
    axes.flat[-1].axis('off')
    fig.suptitle('Проверка кода на CPU · сокращённые запуски' if test else 'PandaPickCube · награда при обучении · шкалы различаются')
    fig.savefig('curves.png',dpi=140)
    plt.close(fig)
    with open('comparison.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';')
        w.writerow(['Эксперимент','Изменение','Команда','Среды','Итерации','Начальный LR','mean_reward','SR','Δ награды','Δ SR','Секунды','Δ секунд','Поведение','Гипотеза','Точек в конце','Изменение на участке','Размах на участке'])
        w.writerows(data)
    if len(data)!=5:return
    def val(row):return int(row[7].split('/')[0])
    b,m,t,q,h=data
    mx=max(abs(val(x)-bk) for x in [m,t,q])
    names=', '.join(x[0] for x in [m,t,q] if abs(val(x)-bk)==mx)
    main=(f'Самое большое отклонение от базы по SR составило {mx}/10 у {names}.' if mx else 'По SR три модификации не отличаются от базы.')
    text=['Проверка кода на CPU. Короткие серии нельзя переносить на полное обучение.' if test else 'Сравнение четырёх запусков',
          f'В базовой серии SR составил {b[7]}, финальная награда равна {br}. При сокращении обучения до {m[4]} итераций изменение SR составило {m[9]}, награды {m[8]}, времени {m[11]} с. При усилении box_target результат составил {t[7]}, а при усилении robot_target_qpos — {q[7]}. '+main+' Для сравнения выбрана доля доставок, поскольку изменение весов меняет шкалу награды, а критерий расстояния остаётся прежним.',
          'Усиление box_target влияет на награду после первого сближения с кубом. При большом весе robot_target_qpos выгодно сохранять исходную позу. Проверить эти объяснения можно по частоте сближений, подъёмов и записям движений.',
          'Самостоятельный опыт. '+jobs['gripper_off'][1],
          f'После отключения gripper_box награда составила {h[6]} ({h[8]}), SR составил {h[7]} ({h[9]}). '+['Оба ожидаемых снижения отсутствуют.','Подтвердилась только часть гипотезы.','Оба изменения соответствуют гипотезе.'][int(h[6]<br)+int(val(h)<bk)]+' '+h[12]+' Удаление положительного слагаемого может снизить награду даже без изменения поведения. При десяти эпизодах один успех меняет оценку на 10 процентных пунктов.']
    Path('analysis.txt').write_text('\n\n'.join(text))
if __name__=='__main__':summarize('--test' in sys.argv)

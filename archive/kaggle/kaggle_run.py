from plan import *
import zipfile,time
out=Path(os.environ.get('PANDA_OUT',str(Path.cwd().parent)))
def bundle(file,partial=False):
    tmp=file.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        if not partial:
            for f in [*Path('.').glob('*.py'),Path('original.txt'),Path('README.md'),Path('source.zip'),Path('comparison.csv'),Path('cpu_comparison.csv'),Path('curves.png'),Path('analysis.txt')]:
                if f.is_file() and f.name not in ('active_train.py','run.py'):z.write(f)
        for n in jobs:
            d=Path('logs')/n
            if not d.exists():continue
            last=max(d.glob('model_*.pt'),key=lambda f:int(f.stem[6:]),default=None)
            for f in d.iterdir():
                if f.is_file() and f.suffix!='.tmp' and (f.suffix!='.pt' or f==last):z.write(f)
    tmp.replace(file)
def checkpoint(path):
    sys.stdout.flush()
    bundle(out/'Panda_progress.zip',True)
    print('Сохранён',path,flush=True)
def experiment(name):
    assert name in list(jobs)[4:]
    d=Path('logs')/name
    d.mkdir(exist_ok=True,parents=True)
    (d/'hypothesis.txt').write_text(jobs[name][1])
    s=make_train(name).replace('    t_start = time.time()', """    from kaggle_run import checkpoint
    old_save = runner.save
    def save(path,*args,**kwargs):
        tmp = path + ".tmp"
        old_save(tmp,*args,**kwargs)
        os.replace(tmp,path)
        if not path.endswith("/model_1000.pt"):
            checkpoint(path)
    runner.save = save
    t_start = time.time()""").replace('num_learning_iterations=args.max_iters,','num_learning_iterations=args.max_iters - ((runner.current_learning_iteration + 1) if args.resume else 0),')
    (d/'train.py').write_text(s)
    (d/'command.txt').write_text('python3 train.py --exp_name '+name+' --max_iters 1001 --num_envs 4096 --seed 1 --save_interval 50')
    log=d/'train.log'
    ck=max(d.glob('model_*.pt'),key=lambda f:int(f.stem[6:]),default=None)
    if ck:
        cfg=json.loads((d/'environment.json').read_text())
        key,val=jobs[name][0].split(' = ')
        assert cfg['num_envs']==4096 and cfg['scales'][key.split('.')[-1]]==float(val)
    if not (d/'trained').exists():
        args=['active_train.py','--exp_name',name,'--max_iters','1001','--num_envs','4096','--seed','1','--save_interval','50']
        if ck:
            i=int(ck.stem[6:])
            assert i<=1000
            txt=log.read_text()
            if i<1000:
                txt=re.split(r'Learning iteration '+str(i+1)+r'/',txt)[0]
                log.write_text(txt)
                args+=['--resume',str(ck)]
                with (d/'resume.txt').open('a') as f:print('Продолжение с',ck,'состояние симулятора сброшено',file=f)
        if not ck or i<1000:
            Path('active_train.py').write_text(s)
            print('Запуск',name,'с итерации',i+1 if ck else 0,flush=True)
            with log.open('a' if ck else 'w') as stream:
                proc=subprocess.Popen([sys.executable,'-u',*args],stdout=stream,stderr=subprocess.STDOUT)
                pos=stream.tell()
                tick=0
                while proc.poll() is None:
                    time.sleep(3)
                    tick+=1
                    if tick%20==0:print(name,'· процесс работает · журнал',log.stat().st_size,'байт',flush=True)
                    with log.open() as reader:
                        reader.seek(pos)
                        data=reader.read()
                        pos=reader.tell()
                    for idx in re.findall(r'Learning iteration (\d+)/',data):
                        if int(idx)%25==0:print(name,idx,'/ 1000',flush=True)
                if proc.returncode:raise RuntimeError(log.read_text()[-2500:])
        assert (d/'model_1000.pt').is_file()
        txt=log.read_text()
        assert list(map(int,re.findall(r'Learning iteration (\d+)/',txt)))==list(range(1001))
        if ck or 'Обучение завершено за' not in txt:
            secs=sum(float(x) for x in re.findall(r'Iteration time:\s*([\d.]+)s',txt))
            with log.open('a') as f:print(f'\nПо сумме длительностей итераций. Обучение завершено за {secs:.0f} с',file=f)
        (d/'trained').write_text('1001')
        bundle(out/'Panda_progress.zip',True)
    if not (d/'episodes.json').exists() or not (d/'video.mp4').exists():
        print('Оценка на 10 эпизодах и запись видео',flush=True)
        launch(['evaluate.py',name],d,'inference.log')
    assert (d/'video.mp4').stat().st_size>0
    subprocess.run([sys.executable,'report.py'],check=True)
    bundle(out/('Panda_results_'+name+'.zip'))
    bundle(out/'Panda_progress.zip',True)
    print('Готово',name,flush=True)
if __name__=='__main__':experiment(sys.argv[1])

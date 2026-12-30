"""Run a new experiment in an isolated folder, keeping archived results untouched."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from plan import jobs

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=list(jobs))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    os.chdir(root)
    target=args.output.resolve()
    target.mkdir(parents=True,exist_ok=False)
    for f in ('config.py','device_utils.py','inference.py','evaluate.py','plan.py','original.txt'):
        shutil.copy2(f,target/f)
    name=args.name
    d=target/'logs'/name
    saved=root/'logs'/name
    if args.evaluate_only:
        d.mkdir(parents=True)
        for f in ['trained','model_499.pt' if name=='max_iters_500' else 'model_1000.pt']:
            shutil.copy2(saved/f,d/f)
    else:
        from plan import make_train
        script=make_train(name)
        (target/'train.py').write_text(script)
        steps=500 if name=='max_iters_500' else 1001
        if not args.prepare_only:
            subprocess.run([sys.executable,'-c',f'from plan import train; train("{name}",4096,{steps})'],cwd=target,check=True)
    if not args.prepare_only:
        subprocess.run([sys.executable,'evaluate.py',name],cwd=target,check=True)
    print(target)
if __name__=='__main__':main()

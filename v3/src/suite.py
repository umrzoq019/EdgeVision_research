"""A resumable experiment queue. Training never reads the test set."""
import argparse,json,subprocess,sys
from pathlib import Path
from research import atomic_json
p=argparse.ArgumentParser();p.add_argument('stage',choices=['pilot','confirm','test','benchmark','status']);p.add_argument('--root',required=True);p.add_argument('--data-dir',default='/content/data');p.add_argument('--temperature',type=float,default=2);p.add_argument('--soft-weight',type=float,default=.25);p.add_argument('--max-runs-this-call',type=int,default=1);p.add_argument('--max-epochs-this-call',type=int,default=5);p.add_argument('--threads',type=int,default=1);p.add_argument('--batch',type=int,default=1);a=p.parse_args()
root=Path(a.root);root.mkdir(parents=True,exist_ok=True);plan_file=root/'plan.json'
if a.stage in ['pilot','confirm']:
    phase=a.stage
    plan=dict(phase=phase,datasets=['CIFAR10'] if phase=='pilot' else ['CIFAR10','CIFAR100'],seeds=[42,123,456] if phase=='pilot' else [42,123,456,789,2025],train_size=9000 if phase=='pilot' else 45000,val_size=1000 if phase=='pilot' else 5000,epochs=30 if phase=='pilot' else 60,temperature=a.temperature,soft_weight=a.soft_weight,split_seed=2026)
    if plan_file.exists() and json.loads(plan_file.read_text())!=plan: raise ValueError('Existing plan differs. Use a new root for a new protocol.')
    atomic_json(plan_file,plan)
else:
    if not plan_file.exists(): raise ValueError('Create the pilot or confirm plan first')
    plan=json.loads(plan_file.read_text())
jobs=[]
for ds in plan['datasets']:
    for seed in plan['seeds']:
        base=root/ds/f'seed_{seed}'
        for model in ['W8','W16','W32','W64']:
            jobs.append((ds,seed,model,base/f'{model}_CE',None))
        for student in ['W8','W16']:
            for teacher in ['W32','W64']:
                jobs.append((ds,seed,student,base/f'{student}_KD_{teacher}',base/f'{teacher}_CE'))
count=0
for ds,seed,model,out,teacher in jobs:
    pr=out/'progress.json';done=pr.exists() and json.loads(pr.read_text())['epoch']==plan['epochs']
    if a.stage=='status':
        print(out.relative_to(root), 'complete' if done else (f"epoch {json.loads(pr.read_text())['epoch']}" if pr.exists() else 'not started'));continue
    if a.stage in ['pilot','confirm']:
        if done: continue
        cmd=[sys.executable,'research.py','train','--dataset',ds,'--model',model,'--seed',str(seed),'--split-seed',str(plan['split_seed']),'--epochs',str(plan['epochs']),'--train-size',str(plan['train_size']),'--val-size',str(plan['val_size']),'--temperature',str(plan['temperature']),'--soft-weight',str(plan['soft_weight']),'--out',str(out),'--data-dir',a.data_dir,'--max-epochs-this-call',str(a.max_epochs_this_call)]
        if teacher: cmd+=['--teacher',str(teacher)]
    elif a.stage=='test':
        if plan['phase']!='confirm': raise ValueError('Pilot is validation-only. Test belongs to frozen confirmation runs.')
        if not all((j[3]/'progress.json').exists() and json.loads((j[3]/'progress.json').read_text())['epoch']==plan['epochs'] for j in jobs): raise ValueError('Finish ALL confirmation runs before opening the test set')
        if (out/'test.json').exists(): continue
        atomic_json(root/'test_opened.json',dict(plan=plan,rule='No further selection on these test results; extensions must be labeled exploratory'))
        cmd=[sys.executable,'research.py','test','--run',str(out),'--data-dir',a.data_dir]
    else:
        if not done: continue
        cmd=[sys.executable,'research.py','benchmark','--run',str(out),'--data-dir',a.data_dir,'--int8','--evaluate-test','--threads',str(a.threads),'--batch',str(a.batch)]
        if not (root/'test_opened.json').exists(): raise ValueError('Run final test stage first. Benchmark stage also evaluates quantized test accuracy.')
    print('Running:', ' '.join(cmd),flush=True);subprocess.run(cmd,check=True);count+=1
    # Never advance to dependent students while the current teacher/job is incomplete.
    if a.stage in ['pilot','confirm']:
        progress_path = out/'progress.json'
        if not progress_path.exists() or json.loads(progress_path.read_text())['epoch'] < plan['epochs']:
            print('Current job checkpointed but unfinished; rerun to continue it before advancing.', flush=True)
            break
    if a.max_runs_this_call and count>=a.max_runs_this_call: break
print('Jobs executed this call:',count)

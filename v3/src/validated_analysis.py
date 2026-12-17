"""Validate and summarize immutable EdgeVision campaign outputs without opening tests.

Usage: python validated_analysis.py --root /path/research_v3 --out /path/audit
Reads immediate plan.json campaign folders only; never trains or evaluates a model.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import statistics
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODELS = ('W8','W16','W32','W64')
METHODS = [(m,None) for m in MODELS] + [(s,t) for s in ('W8','W16') for t in ('W32','W64')]
PLAN_KEYS = ('train_size','val_size','epochs','temperature','split_seed')
INVARIANT_KEYS = ('split_seed','train_size','val_size','epochs','batch_size','lr','weight_decay','fake','code_sha256','models_sha256')
REQUIRED_CONFIG = set(INVARIANT_KEYS) | {'dataset','model','seed','teacher_model','teacher_sha256','temperature','soft_weight','split_sha256'}
ENV_KEYS = ('torch','torchvision','numpy')

def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def load(path):
    return json.loads(path.read_text())

def require(condition,message):
    if not condition:
        raise ValueError(message)

def finite(value,name):
    require(isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value),f'Invalid {name}: {value!r}')

def interval(values):
    n=len(values); mean=statistics.mean(values)
    sd=statistics.stdev(values) if n>1 else None
    error=float(t.ppf(.975,n-1)*sd/math.sqrt(n)) if n>1 else None
    return mean,sd,mean-error if error is not None else None,mean+error if error is not None else None

def write_csv(path,rows):
    if rows:
        with path.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def validate_campaign(root):
    plan=load(root/'plan.json')
    require(plan['phase'] in ('pilot','confirm'),f'Unknown phase in {root}')
    require(len(plan['seeds'])==len(set(plan['seeds'])),f'Duplicate planned seeds: {root}')
    require(len(plan['datasets'])==len(set(plan['datasets'])),f'Duplicate planned datasets: {root}')
    expected=[]
    for dataset in plan['datasets']:
        require(dataset in ('CIFAR10','CIFAR100'),f'Unsupported dataset: {dataset}')
        for seed in plan['seeds']:
            for model,teacher in METHODS:
                name=f'{model}_CE' if teacher is None else f'{model}_KD_{teacher}'
                expected.append((dataset,seed,model,teacher,root/dataset/f'seed_{seed}'/name))
    expected_progress={path/'progress.json' for *_,path in expected}
    observed=set(root.glob('*/*/*/progress.json'))
    require(not observed-expected_progress,f'Unexpected/duplicate run folders in {root}: {sorted(str(p) for p in observed-expected_progress)}')
    seen=set(); rows=[]; absent=[]; data={}; configs={}; histories={}; protocol_bases=[]; runtime_versions=[]; split_by_dataset={}
    for dataset,seed,model,teacher,path in expected:
        pp=path/'progress.json'
        if not pp.exists():
            absent.append(str(path.relative_to(root)));continue
        d=load(pp);c=d['config'];h=d['history'];epoch=d['epoch']
        require(REQUIRED_CONFIG<=set(c),f'Missing configuration fields in {pp}')
        key=(dataset,seed,model,teacher)
        require(key not in seen,f'Duplicate run identity: {key}');seen.add(key)
        require((c['dataset'],c['seed'],c['model'],c['teacher_model'])==key,f'Folder/config mismatch: {pp}')
        require(c['fake'] is False,f'Synthetic data cannot be analyzed: {pp}')
        for k in PLAN_KEYS:
            require(c[k]==plan[k],f'Plan mismatch for {k}: {pp}')
        expected_weight=plan['soft_weight'] if teacher is not None else 0.
        require(c['soft_weight']==expected_weight,f'Loss weight differs from plan: {pp}')
        require((c['teacher_sha256'] is None)==(teacher is None),f'Teacher provenance mismatch: {pp}')
        require(isinstance(epoch,int) and 0<epoch<=plan['epochs'],f'Invalid epoch count: {pp}')
        require(len(h)==epoch and [x['epoch'] for x in h]==list(range(1,epoch+1)),f'History/epoch mismatch: {pp}')
        for row in h:
            for k in ('loss','val_accuracy','lr','seconds'):finite(row[k],f'{pp}:{k}')
            require(0<=row['val_accuracy']<=100 and row['seconds']>=0 and row['loss']>=0 and row['lr']>=0,f'Out-of-range history: {pp}')
        vals=[x['val_accuracy'] for x in h]
        require(math.isclose(d['best_val'],max(vals),abs_tol=1e-8),f'best_val does not match history maximum: {pp}')
        base={k:c[k] for k in INVARIANT_KEYS};protocol_bases.append(base)
        version={k:d['environment'][k] for k in ENV_KEYS};runtime_versions.append(version)
        if dataset in split_by_dataset:
            require(split_by_dataset[dataset]==c['split_sha256'],f'Multiple splits in one campaign/dataset: {root}/{dataset}')
        split_by_dataset[dataset]=c['split_sha256']
        protocol=dict(campaign=root.name,phase=plan['phase'],dataset=dataset,**base,temperature=c['temperature'],runtime_versions=version,split_sha256=c['split_sha256'])
        configs[key]=c;histories[key]=h;data[key]=d
        rows.append(dict(campaign=root.name,phase=plan['phase'],dataset=dataset,seed=seed,model=model,teacher=teacher or 'CE',complete=epoch==plan['epochs'],epoch=epoch,planned_epochs=plan['epochs'],best_validation_accuracy_percent=d['best_val'],best_epoch=vals.index(max(vals))+1,last_validation_accuracy_percent=vals[-1],median_epoch_seconds=statistics.median(x['seconds'] for x in h),protocol_id=identity(protocol),train_size=c['train_size'],val_size=c['val_size'],batch_size=c['batch_size'],lr=c['lr'],weight_decay=c['weight_decay'],temperature=c['temperature'],soft_weight=c['soft_weight'],split_sha256=c['split_sha256'],code_sha256=c['code_sha256'],models_sha256=c['models_sha256'],teacher_sha256=c['teacher_sha256'],torch=version['torch'],torchvision=version['torchvision'],numpy=version['numpy'],source_path=str(pp)))
    if protocol_bases:
        require(all(x==protocol_bases[0] for x in protocol_bases),f'Incompatible training/source protocol within {root}')
        require(all(x==runtime_versions[0] for x in runtime_versions),f'Incompatible recorded library versions within {root}')
    for dataset,seed,model,teacher,path in expected:
        key=(dataset,seed,model,teacher)
        if teacher and key in configs:
            tc=configs.get((dataset,seed,teacher,None))
            require(tc is not None and data[(dataset,seed,teacher,None)]['epoch']==plan['epochs'],f'Missing or unfinished teacher for {path}')
    return dict(root=root,plan=plan,expected=expected,rows=rows,data=data,histories=histories,missing=absent)

def validation_stats(campaign):
    rows=campaign['rows']; complete=[r for r in rows if r['complete']]
    grouped=defaultdict(list); summary=[]; paired=[]
    for row in complete:
        grouped[(row['dataset'],row['model'],row['teacher'],row['protocol_id'])].append(row)
    for (dataset,model,teacher,protocol),values in sorted(grouped.items()):
        seeds=[r['seed'] for r in values]
        require(len(seeds)==len(set(seeds)),f'Duplicate seeds in validation group {dataset,model,teacher}')
        mean,sd,low,high=interval([r['best_validation_accuracy_percent'] for r in values])
        summary.append(dict(campaign=campaign['root'].name,dataset=dataset,model=model,teacher=teacher,protocol_id=protocol,n_complete_seeds=len(values),n_planned_seeds=len(campaign['plan']['seeds']),mean_best_validation_accuracy_percent=mean,seed_sd_percent=sd,nominal_ci_low_percent=low,nominal_ci_high_percent=high,seeds=json.dumps(seeds),scope='checkpoint-selecting validation; exploratory, unadjusted intervals'))
        if teacher!='CE':
            controls={r['seed']:r for r in complete if r['dataset']==dataset and r['model']==model and r['teacher']=='CE' and r['protocol_id']==protocol}
            require(set(seeds)<=set(controls),f'Missing complete matched CE control for {dataset,model,teacher}')
            delta=[r['best_validation_accuracy_percent']-controls[r['seed']]['best_validation_accuracy_percent'] for r in values]
            mean,sd,low,high=interval(delta)
            paired.append(dict(campaign=campaign['root'].name,dataset=dataset,student=model,teacher=teacher,protocol_id=protocol,n=len(delta),seeds=json.dumps(seeds),paired_gains_pp=json.dumps(delta),mean_gain_pp=mean,sd_gain_pp=sd,nominal_ci_low_pp=low,nominal_ci_high_pp=high,scope='validation exploratory; paired seed t interval, 95%; multiple contrasts unadjusted; no test generalization claim'))
    return summary,paired

def test_stats(campaign):
    rows=[];count=0
    all_complete=len(campaign['rows'])==len(campaign['expected']) and all(r['complete'] for r in campaign['rows'])
    for dataset,seed,model,teacher,path in campaign['expected']:
        f=path/'test.json'
        if not f.exists():continue
        count+=1
        require(campaign['plan']['phase']=='confirm' and all_complete,f'Test outputs exist before campaign completion or in a pilot: {f}')
        require((campaign['root']/'test_opened.json').exists(),f'No test-opening audit record: {f}')
        d=load(f);key=(dataset,seed,model,teacher);c=campaign['data'][key]['config']
        require(d['config']==c,f'Test/training configuration differs: {f}')
        y=d['labels'];pred=d['predictions'];nclasses=10 if dataset=='CIFAR10' else 100
        require(len(y)==len(pred)==10000,f'Final tests must contain 10000 paired predictions: {f}')
        require(all(isinstance(x,int) and 0<=x<nclasses for x in y+pred),f'Invalid labels/predictions: {f}')
        acc=100*sum(a==b for a,b in zip(y,pred))/len(y)
        require(math.isclose(acc,d['accuracy'],abs_tol=1e-8),f'Final accuracy/predictions disagree: {f}')
        rows.append(dict(campaign=campaign['root'].name,dataset=dataset,seed=seed,model=model,teacher=teacher or 'CE',test_accuracy_percent=acc,n_test=10000,checkpoint_sha256=d.get('checkpoint_sha256'),source_path=str(f)))
    return rows,count

def plot_paired(campaign,paired,out):
    for dataset in campaign['plan']['datasets']:
        values=[r for r in paired if r['dataset']==dataset]
        if not values:continue
        values=sorted(values,key=lambda x:(int(x['student'][1:]),int(x['teacher'][1:])))
        fig,ax=plt.subplots(figsize=(8,4.5));seen_seed_labels=set()
        for i,row in enumerate(values):
            delta=json.loads(row['paired_gains_pp']);seeds=json.loads(row['seeds'])
            offsets=np.linspace(-.13,.13,len(delta))
            for j,(value,seed) in enumerate(zip(delta,seeds)):
                ax.scatter(i+offsets[j],value,color=['#2563eb','#ea580c','#7c3aed','#059669','#dc2626'][campaign['plan']['seeds'].index(seed)%5],s=35,zorder=3,label=f'Seed {seed}' if seed not in seen_seed_labels else None)
                seen_seed_labels.add(seed)
            if row['nominal_ci_low_pp'] is not None:
                ax.errorbar(i,row['mean_gain_pp'],yerr=[[row['mean_gain_pp']-row['nominal_ci_low_pp']],[row['nominal_ci_high_pp']-row['mean_gain_pp']]],fmt='D',color='#111827',capsize=5,zorder=4,label='Mean and nominal 95% paired-seed t interval' if i==0 else None)
        ax.axhline(0,color='#6b7280',linestyle='--',linewidth=1)
        ax.set_xticks(range(len(values)),[f"{r['student']} ← {r['teacher']}" for r in values])
        ax.set_ylabel('KD minus matched CE best validation accuracy (pp)')
        ax.set_title(f"{campaign['root'].name} · {dataset}\nExploratory validation; intervals unadjusted for multiple contrasts")
        ax.legend(fontsize=8,loc='best');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(out/f'{dataset}_paired_validation_gains.png',dpi=180);plt.close(fig)

def plot_curves(campaign,out):
    for dataset in campaign['plan']['datasets']:
        fig,axes=plt.subplots(4,2,figsize=(11,12),sharex=True)
        any_data=False
        for ax,(model,teacher) in zip(axes.flat,METHODS):
            for seed in campaign['plan']['seeds']:
                key=(dataset,seed,model,teacher);h=campaign['histories'].get(key)
                if not h or campaign['data'][key]['epoch']!=campaign['plan']['epochs']:continue
                any_data=True;ax.plot([x['epoch'] for x in h],[x['val_accuracy'] for x in h],label=f'Seed {seed}',linewidth=1.3)
            ax.set_title(f'{model}: '+('CE' if teacher is None else f'KD from {teacher}'));ax.set_ylabel('Validation accuracy (%)');ax.grid(alpha=.2)
            if ax.lines:ax.legend(fontsize=8)
        for ax in axes[-1]:ax.set_xlabel('Epoch')
        fig.suptitle(f"{campaign['root'].name} · {dataset}\nValidation histories of complete runs only; incomplete/missing runs excluded",fontsize=13)
        fig.tight_layout(rect=(0,0,1,.95))
        if any_data:fig.savefig(out/f'{dataset}_validation_learning_curves.png',dpi=150)
        plt.close(fig)

def self_test():
    """Fault-injection checks of metadata validation; no training or paper data."""
    import copy
    import tempfile
    checks=[]
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)/'pilot_test';root.mkdir()
        plan=dict(phase='pilot',datasets=['CIFAR10'],seeds=[42,123,456],train_size=9000,val_size=1000,epochs=3,temperature=2.,soft_weight=.25,split_seed=2026)
        (root/'plan.json').write_text(json.dumps(plan))
        for seed in plan['seeds']:
            for model,teacher in METHODS:
                name=f'{model}_CE' if teacher is None else f'{model}_KD_{teacher}'
                path=root/'CIFAR10'/f'seed_{seed}'/name;path.mkdir(parents=True)
                c=dict(dataset='CIFAR10',model=model,seed=seed,teacher_model=teacher,teacher_sha256='f'*64 if teacher else None,split_seed=2026,train_size=9000,val_size=1000,epochs=3,batch_size=128,lr=.001,weight_decay=.0001,fake=False,code_sha256='a'*64,models_sha256='b'*64,split_sha256='c'*64,temperature=2.,soft_weight=.25 if teacher else 0.)
                history=[dict(epoch=i,loss=2/i,val_accuracy=30+i,lr=.001/i,seconds=1.) for i in range(1,4)]
                (path/'progress.json').write_text(json.dumps(dict(config=c,epoch=3,best_val=33.,history=history,environment=dict(torch='test',torchvision='test',numpy='test'))))
        original_plan=(root/'plan.json').read_text()
        def expect_error(name,action):
            try:action()
            except ValueError:checks.append(name)
            else:raise AssertionError('Failed rejection: '+name)
        c=validate_campaign(root);require(len(c['rows'])==24,'Complete fixture coverage');checks.append('complete metadata accepted')
        bad=copy.deepcopy(plan);bad['seeds'].append(42);(root/'plan.json').write_text(json.dumps(bad));expect_error('duplicate planned seed rejected',lambda:validate_campaign(root));(root/'plan.json').write_text(original_plan)
        target=root/'CIFAR10'/'seed_42'/'W8_KD_W32'/'progress.json';original=target.read_text();bad=load(target);bad['config']['lr']=.02;target.write_text(json.dumps(bad));expect_error('incompatible LR rejected',lambda:validate_campaign(root));target.write_text(original)
        duplicate=root/'CIFAR10'/'seed_42'/'W8_CE_copy';duplicate.mkdir();(duplicate/'progress.json').write_text(original);expect_error('unexpected duplicate run folder rejected',lambda:validate_campaign(root));(duplicate/'progress.json').unlink();duplicate.rmdir()
        bad=load(target);bad['epoch']=2;bad['history']=bad['history'][:2];bad['best_val']=32.;target.write_text(json.dumps(bad));c=validate_campaign(root);summary,_=validation_stats(c);row=next(x for x in summary if x['model']=='W8' and x['teacher']=='W32');require(row['n_complete_seeds']==2,'Incomplete run must not enter statistics');checks.append('incomplete run excluded from comparison');target.write_text(original)
        bad=load(target);bad['best_val']=99.;target.write_text(json.dumps(bad));expect_error('inconsistent best validation rejected',lambda:validate_campaign(root));target.write_text(original)
        c=validate_campaign(root);tests,count=test_stats(c);require(tests==[] and count==0,'Missing test must remain absent');checks.append('absent tests remain absent, not zero accuracy')
    return dict(status='passed',checks=checks,scope='metadata validation and grouping fault injection only; no PyTorch execution')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path);parser.add_argument('--out',type=Path);parser.add_argument('--reference',type=Path);parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(),indent=2));return
    if args.root is None:parser.error('--root is required unless --self-test is used')
    root=args.root
    if args.out is None:args.out=root/'analysis_verified'
    single_campaign=(root/'plan.json').exists()
    campaigns=[root] if (root/'plan.json').exists() else sorted(p.parent for p in root.glob('*/plan.json'))
    require(bool(campaigns),'No immediate campaign plan.json found')
    require(len({p.resolve() for p in campaigns})==len(campaigns),'Duplicate campaign roots')
    args.out.mkdir(parents=True,exist_ok=True);results=[]; all_summary=[];all_paired=[]
    for path in campaigns:
        campaign=validate_campaign(path);out=args.out if single_campaign else args.out/path.name;out.mkdir(exist_ok=True)
        summary,paired=validation_stats(campaign);test_rows,ntest=test_stats(campaign)
        write_csv(out/'run_inventory.csv',campaign['rows']);write_csv(out/'validation_per_seed.csv',[r for r in campaign['rows'] if r['complete']]);write_csv(out/'validation_summary.csv',summary);write_csv(out/'paired_validation_gains.csv',paired);write_csv(out/'final_test_per_seed.csv',test_rows)
        if not test_rows:(out/'final_test_per_seed.csv').unlink(missing_ok=True)
        test_groups=defaultdict(list)
        for row in test_rows:test_groups[(row['dataset'],row['model'],row['teacher'])].append(row)
        test_summary=[]
        for (dataset,model,teacher),values in sorted(test_groups.items()):
            mean,sd,low,high=interval([r['test_accuracy_percent'] for r in values])
            test_summary.append(dict(campaign=path.name,dataset=dataset,model=model,teacher=teacher,n_tested_seeds=len(values),n_planned_seeds=len(campaign['plan']['seeds']),mean_test_accuracy_percent=mean,seed_sd_percent=sd,nominal_ci_low_percent=low,nominal_ci_high_percent=high,scope='full 10000-image test; across-seed interval on fixed test images; multiple comparisons unadjusted'))
        write_csv(out/'final_test_summary.csv',test_summary)
        if not test_summary:(out/'final_test_summary.csv').unlink(missing_ok=True)
        status=dict(campaign=path.name,phase=campaign['plan']['phase'],expected_runs=len(campaign['expected']),complete_runs=sum(r['complete'] for r in campaign['rows']),incomplete_runs=[dict(dataset=r['dataset'],seed=r['seed'],model=r['model'],teacher=r['teacher'],epoch=r['epoch'],planned_epochs=r['planned_epochs']) for r in campaign['rows'] if not r['complete']],not_started=campaign['missing'],test_files=ntest,test_status='No final test results present; no test claim made' if not ntest else 'Final test predictions checked; separate from validation',plan=campaign['plan'],limitations=['Weights/checkpoint tensors not loaded or validated.','Environment fields describe saved records; per-epoch version provenance is unavailable.','Intervals concern seed variability on fixed checkpoint-selecting validation data; no multiple-comparison adjustment.','Incomplete runs are inventory only and excluded from group statistics.'])
        (out/'status.json').write_text(json.dumps(status,indent=2));plot_paired(campaign,paired,out);plot_curves(campaign,out)
        results.append(status);all_summary.extend(summary);all_paired.extend(paired)
    if args.reference:
        reference=load(args.reference)
        for old in reference['summary']:
            new=[r for r in all_summary if r['campaign']=='pilot_v1' and r['model']==old['model'] and r['teacher']==old['teacher']]
            require(len(new)==1,f'Reference group missing: {old}')
            require(math.isclose(new[0]['mean_best_validation_accuracy_percent'],old['mean'],abs_tol=1e-9),'Independent mean mismatch')
            require(math.isclose(new[0]['seed_sd_percent'],old['sd'],abs_tol=1e-9),'Independent SD mismatch')
        for old in reference['paired']:
            new=[r for r in all_paired if r['campaign']=='pilot_v1' and r['student']==old['model'] and r['teacher']==old['teacher']][0]
            for actual,expected in [(new['mean_gain_pp'],old['mean']),(new['nominal_ci_low_pp'],old['ci'][0]),(new['nominal_ci_high_pp'],old['ci'][1])]:
                require(math.isclose(actual,expected,abs_tol=1e-9),'Independent paired mean/CI mismatch')
    (args.out/'analysis_status.json').write_text(json.dumps(dict(campaigns=results,independent_reference_verified=bool(args.reference)),indent=2))
    print(json.dumps([dict(campaign=r['campaign'],complete=r['complete_runs'],expected=r['expected_runs'],test_files=r['test_files']) for r in results],indent=2))
    print('Validation data and final-test data kept separate; no models or checkpoints modified.')
if __name__=='__main__':main()

"""EdgeVision research runner. Run --help; see GUIDE.md before final experiments."""
import argparse, copy, csv, hashlib, io, json, os, platform, random, shutil, subprocess, time
from pathlib import Path
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms
from legacy_models import MODELS, CIFAR10_MEAN, CIFAR10_STD

class WidthCNN(nn.Module):
    """Two-block family: change width without changing depth or pooling."""
    def __init__(self, width, num_classes=10):
        super().__init__()
        second = width * 3 // 2
        self.features = nn.Sequential(nn.Conv2d(3,width,3,padding=1,bias=False),nn.BatchNorm2d(width),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(width,second,3,padding=1,bias=False),nn.BatchNorm2d(second),nn.ReLU(),nn.MaxPool2d(2),nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Linear(second,num_classes)
    def forward(self,x):
        return self.classifier(self.features(x).flatten(1))

def build(name, dataset="CIFAR10"):
    n=10 if dataset=="CIFAR10" else 100
    return MODELS[name](num_classes=n) if name in MODELS else WidthCNN(int(name.removeprefix("W")),n)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

def digest_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def env():
    cpu = platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu = next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),cpu)
    return dict(python=platform.python_version(),torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,platform=platform.platform(),cpu=cpu,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,quantized_engines=list(torch.backends.quantized.supported_engines),threads=torch.get_num_threads())

def atomic_json(path,value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)); os.replace(tmp,path)

def atomic_save(path,value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,tmp)
    with tmp.open('rb') as f: os.fsync(f.fileno())
    # Readability check before replacing the previous checkpoint.
    torch.load(tmp,map_location='cpu',weights_only=False)
    if path.exists(): shutil.copy2(path,path.with_suffix('.previous.pt'))
    os.replace(tmp,path)

def loaders(cfg,data_dir,include_test=False):
    if cfg['fake']:
        g=torch.Generator().manual_seed(777)
        ds=TensorDataset(torch.randn(80,3,32,32,generator=g),torch.arange(80)%10)
        parts=(Subset(ds,range(40)),Subset(ds,range(40,60)),Subset(ds,range(60,80)))
        indices={'train':list(range(40)),'val':list(range(40,60))}
    else:
        dataset_cls=getattr(datasets,cfg['dataset'])
        classes=10 if cfg['dataset']=='CIFAR10' else 100
        mean,std=(CIFAR10_MEAN,CIFAR10_STD) if classes==10 else ((.5,)*3,(.5,)*3)
        aug=transforms.Compose([transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ToTensor(),transforms.Normalize(mean,std)])
        clean=transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean,std)])
        train=dataset_cls(data_dir,train=True,download=True,transform=aug)
        valid=dataset_cls(data_dir,train=True,download=False,transform=clean)
        rng=np.random.default_rng(cfg['split_seed']); ti=[]; vi=[]
        for label in range(classes):
            idx=np.flatnonzero(np.array(train.targets)==label); rng.shuffle(idx)
            nval=cfg['val_size']//classes; ntrain=cfg['train_size']//classes
            vi.extend(idx[:nval].tolist()); ti.extend(idx[nval:nval+ntrain].tolist())
        indices={'train':ti,'val':vi}
        parts=(Subset(train,ti),Subset(valid,vi),None)
        if include_test:
            test=dataset_cls(data_dir,train=False,download=True,transform=clean)
            parts=parts[:2]+(test,)
    if set(indices['train']) & set(indices['val']): raise RuntimeError('Overlapping split')
    ls=[DataLoader(ds,batch_size=cfg['batch_size'],shuffle=(i==0),num_workers=0) if ds is not None else None for i,ds in enumerate(parts)]
    return ls,indices

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); labels=[]; preds=[]; probs=[]
    for x,y in loader:
        p=model(x.to(device)).softmax(1).cpu()
        labels.extend(y.tolist()); preds.extend(p.argmax(1).tolist()); probs.extend(p.tolist())
    acc=100*float(np.mean(np.array(labels)==np.array(preds)))
    return acc,dict(labels=labels,predictions=preds,probabilities=probs)

def load_checkpoint(run):
    # These are our own generated checkpoints containing optimizer/config dictionaries.
    c=torch.load(Path(run)/'last.pt',map_location='cpu',weights_only=False)
    if c['config']['code_sha256']!=digest_file(__file__) or c['config']['models_sha256']!=digest_file(Path(__file__).with_name('legacy_models.py')):
        raise ValueError('Run was generated by different source code; restore that version before evaluation or resume.')
    return c

def train(a):
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    classes=10 if a.dataset=='CIFAR10' else 100
    if a.fake and a.dataset!='CIFAR10': raise ValueError('Smoke data supports CIFAR10 only')
    if a.train_size%classes or a.val_size%classes or not (0<a.train_size<=50000-a.val_size) or not (0<a.val_size<50000): raise ValueError('Use positive class-balanced sizes summing to at most 50000')
    if a.epochs<1 or a.batch_size<1 or a.temperature<=0 or not 0<=a.soft_weight<=1: raise ValueError('Invalid training arguments')
    cfg=dict(dataset=a.dataset,model=a.model,seed=a.seed,split_seed=a.split_seed,train_size=a.train_size,val_size=a.val_size,epochs=a.epochs,batch_size=a.batch_size,lr=a.lr,weight_decay=a.weight_decay,teacher_model=None,teacher_sha256=digest_file(Path(a.teacher)/'best.pt') if a.teacher else None,temperature=a.temperature,soft_weight=a.soft_weight if a.teacher else 0.,fake=a.fake,code_sha256=digest_file(__file__),models_sha256=digest_file(Path(__file__).with_name('legacy_models.py')))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seed_all(a.seed); model=build(a.model,a.dataset).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs)
    ls,indices=loaders(cfg,a.data_dir); tr,va,_=ls
    split_hash=hashlib.sha256(json.dumps(indices,sort_keys=True).encode()).hexdigest()
    cfg['split_sha256']=split_hash
    teacher=None
    if a.teacher:
        tc=load_checkpoint(a.teacher)
        cfg['teacher_model']=tc['config']['model']
        for k in ['dataset','split_sha256','train_size','val_size','fake','split_seed']:
            if tc['config'][k]!=cfg[k]: raise ValueError('Teacher data protocol mismatch: '+k)
        if tc['epoch']!=tc['config']['epochs']: raise ValueError('Finish teacher training first')
        teacher=build(tc['config']['model'],tc['config']['dataset']).to(device)
        teacher.load_state_dict(torch.load(Path(a.teacher)/'best.pt',map_location=device,weights_only=True))
        teacher.eval()
        for p in teacher.parameters(): p.requires_grad_(False)
    epoch=0; history=[]; best=-1.; best_state=None
    if (out/'last.pt').exists():
        c=load_checkpoint(out)
        if c['config']!=cfg: raise ValueError('Configuration/source changed. Use a NEW output folder; never silently overwrite an experiment.')
        model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); sch.load_state_dict(c['scheduler'])
        epoch=c['epoch']; history=c['history']; best=c['best_val']; best_state=c['best_state']
        if any(c['environment'][k]!=env()[k] for k in ['torch','torchvision']): raise ValueError('PyTorch version changed; restore original environment or begin a new run.')
        print('Resuming after epoch',epoch,flush=True)
    elif any(out.glob('*.pt')): raise ValueError('Unexpected checkpoints without last.pt; use a new run folder')
    atomic_json(out/'split_indices.json',indices)
    stop=min(a.epochs,epoch+a.max_epochs_this_call) if a.max_epochs_this_call else a.epochs
    for e in range(epoch,stop):
        # Epoch-specific RNG gives stable augmentation/shuffle on a resumed epoch.
        seed_all(a.seed*100000+e); model.train(); loss_sum=0.; seen=0; started=time.perf_counter()
        for x,y in tr:
            x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True)
            logits=model(x); ce=nn.functional.cross_entropy(logits,y); loss=ce
            if teacher is not None:
                # no_grad avoids inference tensors being saved for backward by KL loss.
                with torch.no_grad(): t=teacher(x)
                kd=nn.functional.kl_div(nn.functional.log_softmax(logits/a.temperature,dim=1),nn.functional.softmax(t/a.temperature,dim=1),reduction='batchmean')*a.temperature**2
                loss=(1-a.soft_weight)*ce+a.soft_weight*kd
            loss.backward(); opt.step(); loss_sum+=loss.item()*len(y); seen+=len(y)
        sch.step(); val,_=evaluate(model,va,device)
        if val>best:
            best=val; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row=dict(epoch=e+1,loss=loss_sum/seen,val_accuracy=val,lr=opt.param_groups[0]['lr'],seconds=time.perf_counter()-started)
        history.append(row)
        payload=dict(config=cfg,epoch=e+1,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),best_val=best,best_state=best_state,history=history,environment=env())
        atomic_save(out/'last.pt',payload)
        atomic_save(out/'best.pt',best_state)
        atomic_json(out/'progress.json',dict(config=cfg,epoch=e+1,best_val=best,history=history,environment=env()))
        print(json.dumps(row),flush=True)
    if best_state is not None:
        atomic_save(out/'best.pt',best_state)
        # Heal progress after a disconnect between checkpoint and JSON publication.
        checkpoint=load_checkpoint(out)
        atomic_json(out/'progress.json',dict(config=cfg,epoch=checkpoint['epoch'],best_val=best,history=history,environment=env()))
    print('Saved',out,'| complete:',stop==a.epochs,'| validation only; test is a separate command',flush=True)

def test(a):
    c=load_checkpoint(a.run)
    if c['config']['fake']: raise ValueError('Synthetic smoke data cannot be used for paper evaluation')
    if c['epoch']!=c['config']['epochs']: raise ValueError('Finish the run before final evaluation')
    if (Path(a.run)/'test.json').exists(): print('Existing final test file retained'); return
    model=build(c['config']['model'],c['config']['dataset']); model.load_state_dict(torch.load(Path(a.run)/'best.pt',map_location='cpu',weights_only=True))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); model.to(device)
    ls,_=loaders(c['config'],a.data_dir,True); acc,p=evaluate(model,ls[2],device)
    atomic_json(Path(a.run)/'test.json',dict(config=c['config'],accuracy=acc,best_val=c['best_val'],parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=digest_file(Path(a.run)/'best.pt'),environment=env(),**p))
    print('Full 10000-image test accuracy:',acc)

class QuantWrapper(nn.Module):
    def __init__(self,model):
        super().__init__(); self.quant=torch.ao.quantization.QuantStub(); self.model=model; self.dequant=torch.ao.quantization.DeQuantStub()
    def forward(self,x): return self.dequant(self.model(self.quant(x)))

def benchmark(a):
    torch.set_num_threads(a.threads); c=load_checkpoint(a.run); cfg=c['config']
    if cfg['fake'] or c['epoch']!=cfg['epochs']: raise ValueError('Use a completed real-data run')
    seed_all(2026)
    m=build(cfg['model'],cfg['dataset']).eval(); m.load_state_dict(torch.load(Path(a.run)/'best.pt',map_location='cpu',weights_only=True))
    variants={'fp32':m}
    calibration_indices=[]
    if a.int8:
        if a.engine not in torch.backends.quantized.supported_engines: raise ValueError('Unsupported INT8 engine')
        torch.backends.quantized.engine=a.engine
        q=copy.deepcopy(m)
        groups=[['features.0','features.1','features.2'],['features.4','features.5','features.6']]
        if cfg['model']=='SmallCNNv2': groups.append(['features.8','features.9','features.10'])
        torch.ao.quantization.fuse_modules(q,groups,inplace=True)
        q=QuantWrapper(q).eval(); q.qconfig=torch.ao.quantization.get_default_qconfig(a.engine)
        torch.ao.quantization.prepare(q,inplace=True)
        ls,idx=loaders(cfg,a.data_dir)
        # Calibration uses only training images, with deterministic evaluation transforms.
        mean,std=(CIFAR10_MEAN,CIFAR10_STD) if cfg['dataset']=='CIFAR10' else ((.5,)*3,(.5,)*3)
        tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize(mean,std)])
        ds=getattr(datasets,cfg['dataset'])(a.data_dir,train=True,download=False,transform=tf)
        rng=np.random.default_rng(2026); calibration_indices=rng.permutation(idx['train'])[:a.calibration].tolist()
        with torch.no_grad():
            for x,_ in DataLoader(Subset(ds,calibration_indices),batch_size=128): q(x)
        variants['int8']=torch.ao.quantization.convert(q,inplace=False).eval()
    x=torch.randn(a.batch,3,32,32); timings={name:[] for name in variants}; orders=[]
    with torch.inference_mode():
        for model in variants.values():
            for _ in range(a.warmup): model(x)
        rng=random.Random(2026)
        for _ in range(a.rounds):
            order=list(variants); rng.shuffle(order); orders.append(order)
            for name in order:
                start=time.perf_counter()
                for _ in range(a.repeats): variants[name](x)
                timings[name].append(1000*(time.perf_counter()-start)/a.repeats)
    records={}
    ls,_=loaders(cfg,a.data_dir,True) if a.evaluate_test else (None,None)
    for name,model in variants.items():
        buf=io.BytesIO(); torch.save(model.state_dict(),buf)
        v=timings[name]
        records[name]=dict(round_mean_ms_per_batch=v,median_round_mean_ms_per_batch=float(np.median(v)),serialized_state_bytes=len(buf.getvalue()))
        if a.evaluate_test:
            acc,p=evaluate(model,ls[2],'cpu'); records[name].update(test_accuracy=acc,labels=p['labels'],predictions=p['predictions'])
    # Unique filenames retain multiple sessions instead of overwriting latency history.
    dest=Path(a.run)/('benchmark_'+time.strftime('%Y%m%dT%H%M%S')+f'_t{a.threads}_b{a.batch}.json')
    atomic_json(dest,dict(config=cfg,environment=env(),settings=vars(a),orders=orders,calibration_indices=calibration_indices,records=records,definition='forward only; distribution of round means, not individual request p95'))
    print(dest); print({k:v['median_round_mean_ms_per_batch'] for k,v in records.items()})

def summarize(a):
    rows=[]
    for p in Path(a.root).rglob('test.json'):
        d=json.loads(p.read_text()); cfg=d['config']
        rows.append(dict(run=str(p.parent),dataset=cfg['dataset'],model=cfg['model'],seed=cfg['seed'],teacher=cfg['teacher_model'] or 'none',temperature=cfg['temperature'],soft_weight=cfg['soft_weight'],train_size=cfg['train_size'],val_size=cfg['val_size'],split_sha256=cfg['split_sha256'],accuracy=d['accuracy'],best_val=d['best_val'],parameters=d['parameters']))
    out=Path(a.root)/'summary.csv'
    if not rows: print('No final test results yet'); return
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(out)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    tr=sub.add_parser('train');tr.add_argument('--dataset',choices=['CIFAR10','CIFAR100'],default='CIFAR10');tr.add_argument('--model',default='W8',choices=list(MODELS)+['W8','W16','W32','W64']);tr.add_argument('--out',required=True);tr.add_argument('--seed',type=int,default=42);tr.add_argument('--split-seed',type=int,default=2026);tr.add_argument('--train-size',type=int,default=9000);tr.add_argument('--val-size',type=int,default=1000);tr.add_argument('--epochs',type=int,default=30);tr.add_argument('--batch-size',type=int,default=128);tr.add_argument('--lr',type=float,default=.001);tr.add_argument('--weight-decay',type=float,default=1e-4);tr.add_argument('--teacher');tr.add_argument('--temperature',type=float,default=2);tr.add_argument('--soft-weight',type=float,default=.25);tr.add_argument('--max-epochs-this-call',type=int,default=0);tr.add_argument('--fake',action='store_true');tr.add_argument('--data-dir',default='/content/data')
    ev=sub.add_parser('test');ev.add_argument('--run',required=True);ev.add_argument('--data-dir',default='/content/data')
    bm=sub.add_parser('benchmark');bm.add_argument('--run',required=True);bm.add_argument('--data-dir',default='/content/data');bm.add_argument('--int8',action='store_true');bm.add_argument('--engine',default='x86');bm.add_argument('--evaluate-test',action='store_true');bm.add_argument('--calibration',type=int,default=1000);bm.add_argument('--threads',type=int,default=1);bm.add_argument('--batch',type=int,default=1);bm.add_argument('--rounds',type=int,default=15);bm.add_argument('--warmup',type=int,default=100);bm.add_argument('--repeats',type=int,default=500)
    su=sub.add_parser('summarize');su.add_argument('--root',required=True)
    a=p.parse_args();os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    {'train':train,'test':test,'benchmark':benchmark,'summarize':summarize}[a.cmd](a)
if __name__=='__main__':main()

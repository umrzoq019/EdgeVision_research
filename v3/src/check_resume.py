"""Run in Colab first. Verifies uninterrupted vs epoch-resumed CPU training."""
import os,subprocess,sys,tempfile
from pathlib import Path
import torch
with tempfile.TemporaryDirectory() as temp:
    base=Path(temp);env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    def run(out,limit=0):
        cmd=[sys.executable,'research.py','train','--fake','--model','W8','--epochs','2','--batch-size','20','--out',str(out)]
        if limit:cmd+=['--max-epochs-this-call',str(limit)]
        subprocess.run(cmd,env=env,check=True)
    run(base/'full');run(base/'resume',1);run(base/'resume')
    full=torch.load(base/'full/last.pt',map_location='cpu',weights_only=False)
    resumed=torch.load(base/'resume/last.pt',map_location='cpu',weights_only=False)
    assert full['epoch']==resumed['epoch']==2
    for key in full['model']:assert torch.equal(full['model'][key],resumed['model'][key]),key
    assert full['best_val']==resumed['best_val']
    # KD forward/backward and teacher protocol checks using synthetic data.
    subprocess.run([sys.executable,'research.py','train','--fake','--model','W8','--epochs','2','--batch-size','20','--teacher',str(base/'full'),'--out',str(base/'kd')],env=env,check=True)
    print('PASS: epoch-resumed CPU weights equal uninterrupted weights; KD smoke finished.')

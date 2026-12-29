"""Temporal ResNet-18 + control history, predicting independently measured relations.

Image windows end BEFORE the target observation. Splits are whole recording
groups, never shuffled adjacent frames. ResNet-18 is a frozen ImageNet feature
extractor; a small recurrent head learns the cross-modal response. The full
candidate is checkpointed but never takes over the dish controller.

    python3 relational_resnet.py --data runs/relations --out runs/relations_models

The official backbone must already be at --weights. --download fetches it
explicitly. --auto skips small/unchanged datasets and serialises training.
"""
import argparse
from collections import OrderedDict
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs/relations_models/resnet18-f37072fd.pth"
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def split_groups(groups, seed=0):
    names = sorted(set(groups))
    if len(names) < 3:
        raise ValueError("Need at least three separate recording groups for train/validation/test")
    random.Random(seed).shuffle(names)
    hold = max(1, len(names) // 5)
    return {"train": names[2*hold:], "validation": names[hold:2*hold], "test": names[:hold]}


def scan(data):
    from relational_motion import METRICS, SCHEMA
    rows=[]
    for path in sorted(Path(data).glob('*/*.npz')):
        with np.load(path,allow_pickle=False) as d:
            if int(d['schema'])!=SCHEMA or tuple(d['metrics'])!=METRICS:
                raise ValueError(f"Incompatible recording schema: {path}")
            if 'frame_times' not in d or 'frame_drives' not in d:
                raise ValueError(f"Missing frame timing/control history: {path}")
            group=str(d['source_group']) if 'source_group' in d else path.parent.name
            # Timing must prove the image window ends before its target.
            valid=(d['frame_times'][:,-1]<d['t']) & np.all(np.diff(d['frame_times'],axis=1)>0,axis=1)
            valid &= np.all(np.isfinite(d['target']),axis=1)
            ids=np.flatnonzero(valid)
            if len(ids):rows.append((path,group,ids))
    return rows


def make_backbone():
    # Standard ResNet-18 naming matches the official torchvision checkpoint;
    # keeping it here avoids adding/upgrading torchvision in the finder env.
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self,inputs,outputs,stride=1):
            super().__init__()
            self.conv1=nn.Conv2d(inputs,outputs,3,stride,1,bias=False)
            self.bn1=nn.BatchNorm2d(outputs)
            self.relu=nn.ReLU(inplace=True)
            self.conv2=nn.Conv2d(outputs,outputs,3,1,1,bias=False)
            self.bn2=nn.BatchNorm2d(outputs)
            self.downsample=nn.Sequential(nn.Conv2d(inputs,outputs,1,stride,bias=False),nn.BatchNorm2d(outputs)) if stride!=1 or inputs!=outputs else None
        def forward(self,x):
            identity=x if self.downsample is None else self.downsample(x)
            return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))+identity)

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1=nn.Conv2d(3,64,7,2,3,bias=False)
            self.bn1=nn.BatchNorm2d(64)
            self.relu=nn.ReLU(inplace=True)
            self.maxpool=nn.MaxPool2d(3,2,1)
            self.layer1=nn.Sequential(Block(64,64),Block(64,64))
            self.layer2=nn.Sequential(Block(64,128,2),Block(128,128))
            self.layer3=nn.Sequential(Block(128,256,2),Block(256,256))
            self.layer4=nn.Sequential(Block(256,512,2),Block(512,512))
            self.avgpool=nn.AdaptiveAvgPool2d((1,1))
        def forward(self,x):
            x=self.maxpool(self.relu(self.bn1(self.conv1(x))))
            return torch.flatten(self.avgpool(self.layer4(self.layer3(self.layer2(self.layer1(x))))),1)
    return Backbone()


def make_head():
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.recurrent=nn.GRU(515,48,batch_first=True)
            self.readout=nn.Sequential(nn.Linear(60,48),nn.ReLU(),nn.Linear(48,6))
            nn.init.zeros_(self.readout[-1].weight)
            nn.init.zeros_(self.readout[-1].bias)
        def forward(self,sequence,context,previous):
            _,hidden=self.recurrent(sequence)
            return previous+self.readout(torch.cat([hidden[-1],context,previous],dim=1))
    return Head()


def extract_features(rows,backbone,cache):
    import torch
    mean=torch.tensor([.485,.456,.406])[None,:,None,None]
    std=torch.tensor([.229,.224,.225])[None,:,None,None]
    out=[]
    backbone.eval()
    with torch.inference_mode():
        for path,group,ids in rows:
            destination=cache/path.parent.name/path.name
            destination.parent.mkdir(parents=True,exist_ok=True)
            with np.load(path,allow_pickle=False) as d:
                frames=d['frames'][ids]
                flat=frames.reshape(-1,128,128)
                features=[]
                for start in range(0,len(flat),8):
                    image=torch.from_numpy(flat[start:start+8].copy()).float()[:,None].repeat(1,3,1,1)/255
                    features.append(backbone((image-mean)/std).numpy())
                features=np.concatenate(features).reshape(len(ids),4,512)
                drives=d['frame_drives'][ids].copy()
                drives[:,:,0]=np.log1p(np.maximum(drives[:,:,0],0))/6
                offsets=d['frame_times'][ids]-d['frame_times'][ids,-1,None]
                sequence=np.concatenate([features,drives,offsets[:,:,None]],axis=2).astype(np.float32)
                np.savez_compressed(destination,sequence=sequence,context=d['context'][ids].astype(np.float32),
                                    previous=d['previous'][ids].astype(np.float32),target=d['target'][ids].astype(np.float32))
            out.append((destination,group,np.arange(len(ids))))
    return out


def dataset(rows,groups):
    from torch.utils.data import Dataset
    class Data(Dataset):
        def __init__(self):
            self.index=[(p,int(i)) for p,g,ids in rows if g in groups for i in ids]
            self.cache=OrderedDict()
        def __len__(self):return len(self.index)
        def __getitem__(self,index):
            path,i=self.index[index]
            if path not in self.cache:
                with np.load(path,allow_pickle=False) as d:self.cache[path]={k:d[k] for k in d.files}
                if len(self.cache)>2:self.cache.popitem(last=False)
            d=self.cache[path]
            return tuple(d[k][i].copy() for k in ['sequence','context','previous','target'])
    return Data()


def evaluate(head,loader,scale):
    import torch
    total=baseline=count=0
    head.eval()
    with torch.inference_mode():
        for sequence,context,previous,target in loader:
            prediction=head(sequence,context,previous)
            total+=float((((prediction-target)/scale)**2).sum())
            baseline+=float((((previous-target)/scale)**2).sum())
            count+=target.numel()
    return {'normalised_mse':total/max(count,1),'persistence_mse':baseline/max(count,1),
            'skill_vs_persistence':1-total/baseline if baseline>1e-12 else None,'samples':count//6}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'runs/relations')
    p.add_argument('--out',type=Path,default=ROOT/'runs/relations_models')
    p.add_argument('--weights',type=Path,default=WEIGHTS)
    p.add_argument('--download',action='store_true')
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--min-samples',type=int,default=64)
    p.add_argument('--auto',action='store_true')
    p.add_argument('--after-pid',type=int)
    p.add_argument('--seed',type=int,default=0)
    args=p.parse_args()
    if args.after_pid:
        # Background training is deferred until the finder has released its
        # devices and exited. Never train alongside a still-running parent.
        for _ in range(120):
            try:os.kill(args.after_pid,0)
            except ProcessLookupError:break
            except PermissionError:return
            time.sleep(.5)
        else:return
    args.out.mkdir(parents=True,exist_ok=True)
    if args.auto:
        import fcntl
        lock=(args.out/'training.lock').open('w')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        try:os.nice(10)
        except OSError:pass  # some app sandboxes disallow changing scheduling priority
    rows=scan(args.data)
    groups=[g for _,g,_ in rows]
    count=sum(len(ids) for _,_,ids in rows)
    if len(set(groups))<3 or count<args.min_samples:
        message=f'Collecting data: {count} valid windows in {len(set(groups))} recording groups; need {args.min_samples} windows and 3 groups.'
        if args.auto:
            (args.out/'status.json').write_text(json.dumps({'status':'collecting','message':message}))
            print(message);return
        raise SystemExit(message)
    fingerprint=hashlib.sha256('\n'.join(f'{p}:{p.stat().st_size}:{p.stat().st_mtime_ns}' for p,_,_ in rows).encode()).hexdigest()
    latest=args.out/'latest.json'
    if args.auto and latest.exists() and json.loads(latest.read_text()).get('data_fingerprint')==fingerprint:
        return
    if args.auto and len(list(args.out.glob('*/candidate.pt')))>=5:
        (args.out/'status.json').write_text(json.dumps({'status':'checkpoint budget reached',
             'message':'Five candidate checkpoints are preserved; clear space explicitly before further automatic training.'}))
        return
    if not args.weights.exists() and not args.download:
        raise SystemExit('Pretrained ResNet-18 weights are missing. Run once with --download.')
    import torch
    from torch.utils.data import DataLoader
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not args.weights.exists():
        args.weights.parent.mkdir(parents=True,exist_ok=True)
        if sys.platform=='darwin':
            # Use macOS's certificate trust, rather than requiring a separate
            # Python.org CA installation. TLS verification stays enabled.
            temp=args.weights.with_suffix('.download')
            subprocess.run(['/usr/bin/curl','--fail','--location','--silent','--show-error',
                            '--output',str(temp),WEIGHTS_URL],check=True)
            if not hashlib.sha256(temp.read_bytes()).hexdigest().startswith('f37072fd'):
                raise ValueError('ResNet-18 download checksum did not match')
            os.replace(temp,args.weights)
        else:
            torch.hub.download_url_to_file(WEIGHTS_URL,str(args.weights),hash_prefix='f37072fd')
    backbone=make_backbone()
    state=torch.load(args.weights,map_location='cpu',weights_only=True)
    state={k:v for k,v in state.items() if not k.startswith('fc.')}
    backbone.load_state_dict(state,strict=True)
    backbone.requires_grad_(False)
    run=args.out/(time.strftime('%Y%m%d-%H%M%S')+'-'+fingerprint[:8]+'-'+uuid.uuid4().hex[:6])
    run.mkdir(parents=True,exist_ok=True)
    split=split_groups(groups,args.seed)
    cached=extract_features(rows,backbone,run/'features')
    datasets={k:dataset(cached,v) for k,v in split.items()}
    loaders={k:DataLoader(v,batch_size=8,shuffle=k=='train',num_workers=0) for k,v in datasets.items()}
    train_targets=np.stack([datasets['train'][i][-1] for i in range(len(datasets['train']))])
    scale=torch.from_numpy(np.maximum(train_targets.std(axis=0),.01).astype(np.float32))
    head=make_head()
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
    initial=evaluate(head,loaders['validation'],scale)
    best=initial['normalised_mse'];best_state=copy.deepcopy(head.state_dict());best_epoch=0
    for epoch in range(args.epochs):
        head.train()
        for sequence,context,previous,target in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            loss=(((head(sequence,context,previous)-target)/scale)**2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1)
            optimizer.step()
        validation=evaluate(head,loaders['validation'],scale)
        if validation['normalised_mse']<best:
            best=validation['normalised_mse'];best_state=copy.deepcopy(head.state_dict());best_epoch=epoch+1
    head.load_state_dict(best_state)
    metrics={k:evaluate(head,loaders[k],scale) for k in loaders}
    from relational_motion import METRICS,SCHEMA
    checkpoint=run/'candidate.pt'
    torch.save({'schema':SCHEMA,'metrics':list(METRICS),'backbone':backbone.state_dict(),
                'head':head.state_dict(),'scale':scale,'split':split},checkpoint)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report={'schema':SCHEMA,'model':'frozen ResNet-18 + GRU + frequency/control/timing history',
            'checkpoint':str(checkpoint),'data_fingerprint':fingerprint,'split':split,'evaluation':metrics,
            'selected_epoch':best_epoch,'epochs':args.epochs,'samples':count,
            'peak_process_mb':round(peak/(1024*1024 if os.sys.platform=='darwin' else 1024),1),
            'status':('no validation improvement; persistence baseline retained' if best_epoch==0
                      else 'experimental candidate; not connected to controller'),
            'limitations':'Targets are optical tracking estimates, not physical ground truth. Small same-rig clip tests do not establish cross-session or cross-hardware reliability.'}
    (run/'report.json').write_text(json.dumps(report,indent=2))
    temp=latest.with_suffix('.tmp');temp.write_text(json.dumps(report,indent=2));os.replace(temp,latest)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

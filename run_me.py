"""BSDS500 unsupervised segmentation. Run from this directory."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse, csv, json, random, time, platform
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
import sklearn, scipy, PIL, matplotlib, pandas as pd, threadpoolctl
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED=42
K=8
LONG_EDGE=240
SAMPLE=1500
WEIGHTS=[0.25,0.5,1.0]
METHODS=["K-means","GMM","Ward"]
ROOT=Path(__file__).resolve().parent
R=ROOT/"results"
S=ROOT/"splits"

def resize_image(path):
    im=Image.open(path).convert("RGB")
    w,h=im.size
    scale=LONG_EDGE/max(w,h)
    return np.asarray(im.resize((round(w*scale),round(h*scale)),Image.Resampling.BILINEAR))

def read_refs(path, shape):
    raw=np.atleast_1d(loadmat(path,squeeze_me=True,struct_as_record=False)["groundTruth"])
    h,w=shape
    return [np.asarray(Image.fromarray(a.Segmentation.astype(np.int32)).resize((w,h),Image.Resampling.NEAREST)) for a in raw]

def features(im, weight):
    h,w=im.shape[:2]
    x=im.reshape(-1,3).astype(np.float64)/255
    if weight:
        yy,xx=np.mgrid[:h,:w]
        x=np.column_stack([x,weight*xx.ravel()/max(w-1,1),weight*yy.ravel()/max(h-1,1)])
    return x

def segment(im, method, weight):
    start=time.perf_counter()
    x=features(im,weight)
    rng=np.random.default_rng(SEED)
    sample=x[rng.choice(len(x),min(SAMPLE,len(x)),replace=False)]
    if method=="K-means":
        model=KMeans(n_clusters=K,init="k-means++",n_init=5,max_iter=100,tol=1e-4,random_state=SEED).fit(sample)
        labels=model.predict(x)
    elif method=="GMM":
        model=GaussianMixture(n_components=K,covariance_type="diag",init_params="kmeans",n_init=2,max_iter=100,tol=1e-3,reg_covar=1e-5,random_state=SEED).fit(sample)
        labels=model.predict(x)
    elif method=="Ward":
        model=AgglomerativeClustering(n_clusters=K,linkage="ward").fit(sample)
        centers=np.stack([sample[model.labels_==i].mean(0) for i in range(K)])
        labels=cdist(x,centers,"sqeuclidean").argmin(1)
    else: raise ValueError(method)
    return labels.reshape(im.shape[:2]),time.perf_counter()-start

def boundary(labels):
    b=np.zeros(labels.shape,bool)
    edge=labels[1:]!=labels[:-1]
    b[1:]|=edge; b[:-1]|=edge
    edge=labels[:,1:]!=labels[:,:-1]
    b[:,1:]|=edge; b[:,:-1]|=edge
    return b

def metrics(pred,ref):
    _,p=np.unique(pred,return_inverse=True); _,g=np.unique(ref,return_inverse=True)
    p=p.ravel();g=g.ravel()
    a=int(p.max())+1; b=int(g.max())+1
    n=np.bincount(p*b+g,minlength=a*b).reshape(a,b).astype(np.float64)
    j=n/(n.sum(1)[:,None]+n.sum(0)[None,:]-n)
    i,h=linear_sum_assignment(-j)
    miou=j[i,h].sum()/max(a,b)
    comb=lambda v: (v*(v-1)/2).sum()
    t=comb(n); u=comb(n.sum(1));v=comb(n.sum(0));total=len(p)*(len(p)-1)/2
    expected=u*v/total; denom=(u+v)/2-expected
    ari=(t-expected)/denom if denom else 1.0
    bp,bg=boundary(pred),boundary(ref)
    tol=0.0075*np.hypot(*pred.shape)
    if bp.any() and bg.any():
        precision=(distance_transform_edt(~bg)[bp]<=tol).mean()
        recall=(distance_transform_edt(~bp)[bg]<=tol).mean()
        bf=2*precision*recall/(precision+recall) if precision+recall else 0.
    else: bf=float(not bp.any() and not bg.any())
    return miou,ari,bf

def image_rows(data, split, paths, choices):
    for j,path in enumerate(paths):
        im=resize_image(path)
        refs=read_refs(data/"groundTruth"/split/(path.stem+".mat"),im.shape[:2])
        for method,weight in choices:
            pred,dt=segment(im,method,weight)
            m=np.mean([metrics(pred,g) for g in refs],axis=0)
            yield dict(split=split,image=path.stem,method=method,weight=weight,miou=m[0],ari=m[1],boundary_f=m[2],seconds=dt,regions=np.unique(pred).size,annotations=len(refs))
        if (j+1)%10==0: print(split,j+1,"/",len(paths),flush=True)

def aggregate(df):
    return df.groupby(["method","weight"],sort=False,as_index=False)[["miou","ari","boundary_f","seconds","regions"]].mean()

def write_manifest(data):
    for split,count in [("train",200),("val",100),("test",200)]:
        paths=sorted((data/"images"/split).glob("*.jpg"))
        assert len(paths)==count and all((data/"groundTruth"/split/(p.stem+".mat")).is_file() for p in paths)
        (S/(split+".txt")).write_text("\n".join(p.stem for p in paths)+"\n")
    sets=[set((S/(s+".txt")).read_text().split()) for s in ["train","val","test"]]
    assert not any(sets[i]&sets[j] for i in range(3) for j in range(i))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True,help="BSR/BSDS500/data")
    parser.add_argument("--stage",choices=["validate","test","figures","all"],default="all")
    args=parser.parse_args();data=args.data.resolve()
    R.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
    random.seed(SEED);np.random.seed(SEED)
    write_manifest(data)
    with threadpool_limits(limits=1):
        if args.stage in ("validate","all"):
            train=sorted((data/"images/train").glob("*.jpg"))
            # Sanity check only: no parameter selection on training examples.
            for method in METHODS:
                p,_=segment(resize_image(train[0]),method,0)
                assert p.shape==resize_image(train[0]).shape[:2]
            val=sorted((data/"images/val").glob("*.jpg"))
            # All 100 validation images; fixed k, compare spatial weights independently.
            df=pd.DataFrame(image_rows(data,"val",val,[(m,w) for m in METHODS for w in [0]+WEIGHTS]))
            df.to_csv(R/"validation_per_image.csv",index=False)
            agg=aggregate(df);agg.to_csv(R/"validation_summary.csv",index=False)
            selected={m:float(agg[(agg.method==m)&(agg.weight>0)].sort_values(["miou","weight"],ascending=[False,True]).iloc[0].weight) for m in METHODS}
            config=dict(seed=SEED,k=K,long_edge=LONG_EDGE,sample=SAMPLE,spatial_weights=WEIGHTS,selected_weights=selected,selection_metric="validation mean Hungarian-matched IoU",python=platform.python_version(),packages={x.__name__:x.__version__ for x in [np,scipy,sklearn,PIL,pd,matplotlib,threadpoolctl]},platform=platform.platform(),processor=platform.processor(),threads=1,source="https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html")
            (R/"config.json").write_text(json.dumps(config,indent=2))
            print("SELECTED",selected,flush=True)
        if args.stage in ("test","all"):
            config=json.loads((R/"config.json").read_text())
            choices=[(m,w) for m in METHODS for w in [0,config["selected_weights"][m]]]
            df=pd.DataFrame(image_rows(data,"test",sorted((data/"images/test").glob("*.jpg")),choices))
            df.to_csv(R/"test_per_image.csv",index=False)
            aggregate(df).to_csv(R/"metrics_results.csv",index=False)
            print(aggregate(df).to_string(index=False),flush=True)
        if args.stage in ("figures","all"):
            figures(data)
def figures(data):
    df=pd.read_csv(R/"test_per_image.csv")
    config=json.loads((R/"config.json").read_text())
    agg=pd.read_csv(R/"metrics_results.csv")
    # select representative examples by mean mIoU across configurations, not for tuning
    ranks=df.groupby("image").miou.mean().sort_values()
    ids=[str(ranks.index[i]) for i in [len(ranks)//10,len(ranks)//2,len(ranks)*9//10]]
    fig,axes=plt.subplots(3,8,figsize=(13,6),layout="constrained")
    for row,ident in enumerate(ids):
        im=resize_image(data/"images/test"/(ident+".jpg"))
        gt=read_refs(data/"groundTruth/test"/(ident+".mat"),im.shape[:2])[0]
        axes[row,0].imshow(im); axes[row,0].set_ylabel(ident)
        axes[row,1].imshow(gt,cmap="tab20",interpolation="nearest")
        for c,(m,w) in enumerate([(m,w) for m in METHODS for w in [0,config["selected_weights"][m]]],2):
            pred,_=segment(im,m,w)
            # use mean source colors to visualize clusters, with thin black boundaries
            colors=np.stack([im[pred==i].mean(axis=0) if np.any(pred==i) else np.zeros(3) for i in range(K)])
            out=colors[pred].astype(np.uint8)
            out[boundary(pred)]=np.clip(out[boundary(pred)]*.4,0,255)
            axes[row,c].imshow(out)
        for a in axes[row]: a.set_xticks([]);a.set_yticks([])
    for a,t in zip(axes[0],["Input","Reference","K-means\nRGB","K-means\nRGB+XY","GMM\nRGB","GMM\nRGB+XY","Ward\nRGB","Ward\nRGB+XY"]): a.set_title(t,fontsize=9)
    fig.savefig(R/"segmentation_examples.png",dpi=175);plt.close(fig)
    (R/"examples.json").write_text(json.dumps(ids))
    fig,axs=plt.subplots(1,3,figsize=(10,3),layout="constrained")
    names=[f"{m}\n{'RGB' if w==0 else 'RGB+XY'}" for m,w in zip(agg.method,agg.weight)]
    for a,key,title in zip(axs,["miou","ari","boundary_f"],["Matched mIoU","Adjusted Rand","Boundary F"]):
        a.bar(range(len(names)),agg[key],color=["#7897b5","#326e8c"]*3);a.set_xticks(range(len(names)),names,rotation=55,ha="right",fontsize=7);a.set_title(title);a.set_ylim(0,max(.1,float(agg[key].max())*1.15))
    fig.savefig(R/"metrics_comparison.png",dpi=160);plt.close(fig)
if __name__=="__main__": main()

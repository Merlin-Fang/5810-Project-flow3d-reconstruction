"""E4 native-coordinate coarse metrics, visibility proxies and representation audits."""
import numpy as np
from scipy.spatial import cKDTree
from .metrics import chamfer_distance


def shape(points):
    box=np.quantile(points,.99,axis=0)-np.quantile(points,.01,axis=0)
    l,w=max(box[0],box[2]),min(box[0],box[2]);h=box[1]
    return dict(bbox=box,L_over_W=float(l/max(w,1e-9)),H_over_L=float(h/max(l,1e-9)),centroid=np.asarray(points).mean(0))


def representation(x):
    x=np.asarray(x,dtype=np.float64);center=x-x.mean(0)
    gram=center@center.T if len(x)<x.shape[1] else center.T@center
    eig=np.maximum(np.linalg.eigvalsh(gram/max(len(x),1)),0);eig=eig[eig>max(float(eig.max())*1e-10,1e-20)];p=eig/eig.sum() if eig.size else eig
    unit=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
    rms=float(np.sqrt(np.square(x).mean()));spread=float(np.sqrt(np.square(center).mean()))
    return dict(rms=rms,spread_rms=spread,relative_spread=spread/max(rms,1e-20),mean_pairwise_cosine=float((np.square(unit.sum(0)).sum()-np.square(unit).sum())/max(len(x)*(len(x)-1),1)),effective_rank=float(np.exp(-np.sum(p*np.log(p)))) if len(p) else 0.)


def cloud_metrics(prediction,coarse,full,partial=None):
    result=chamfer_distance(prediction,coarse)
    result.update({'full_'+k:v for k,v in chamfer_distance(prediction,full).items()})
    result.update(shape(prediction));gt=shape(full)
    result.update(GT_L_over_W=gt['L_over_W'],GT_H_over_L=gt['H_over_L'])
    nearest=cKDTree(prediction).query(prediction,k=2)[0][:,1]
    result.update(near_duplicate_fraction_at_0001=float(np.mean(nearest<.001)),minimum_point_spacing=float(nearest.min()))
    if partial is not None:
        dgt=cKDTree(partial).query(full)[0];gt_to_pred=cKDTree(prediction).query(full)[0];pred_to_gt,nearest_gt=cKDTree(full).query(prediction)
        proxy=[]
        for threshold in [.01,.02,.04]:
            visible=dgt<=threshold
            for region,mask in [('visible_proximity',visible),('missing_proximity',~visible)]:
                assigned=mask[nearest_gt]
                proxy.append(dict(threshold=threshold,region=region,gt_points=int(mask.sum()),pred_points=int(assigned.sum()),gt_to_prediction_mean=float(gt_to_pred[mask].mean()) if np.any(mask) else None,gt_to_prediction_p90=float(np.quantile(gt_to_pred[mask],.9)) if np.any(mask) else None,prediction_to_gt_mean=float(pred_to_gt[assigned].mean()) if np.any(assigned) else None,coverage_002=float(np.mean(gt_to_pred[mask]<=.02)) if np.any(mask) else None,coverage_004=float(np.mean(gt_to_pred[mask]<=.04)) if np.any(mask) else None))
        result['visibility_proxy']=proxy
    return result


def summarize(records):
    return {k:float(np.mean([r[k] for r in records])) for k,v in records[0].items() if isinstance(v,(int,float,np.number)) and k not in ['seed','validation_index'] and all(r[k] is not None for r in records)}

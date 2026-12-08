"""Clone the reviewed HONA inference configuration for an inspected new input."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--vehicle',type=Path,required=True)
    p.add_argument('--gpu-uuid',default='GPU-629bacc6-5fca-fb0f-4ec0-dbfe023e7e33');a=p.parse_args();v=a.vehicle.resolve()
    review=json.loads((v/'preprocessing_review.json').read_text());assert review['passed'], 'Inspect geometry before authorizing inference'
    prepared=v/review['prepared_partial'];partial=prepared/'model_input.npz'
    with np.load(partial,allow_pickle=False) as f:
        assert f['partial'].shape==(1,2048,3) and f['partial'].dtype==np.float32 and f['mask'].dtype==bool
        assert f['mask'].shape==(1,2048) and f['mask'].all() and np.isfinite(f['partial']).all()
        points=f['partial'][f['mask']]
    base=ROOT/'colmap/phase3_model_compare_20261204_211335/config.json'
    cfg=json.loads(base.read_text());cfg['preservation'].update({str(partial):digest(partial),str(prepared/'preprocessing_audit.json'):digest(prepared/'preprocessing_audit.json')})
    run=v/'completion';run.mkdir(exist_ok=False)
    cfg.update(output=str(run),input=str(partial),input_sha256=digest(partial),vehicle=v.name,gpu_uuid=a.gpu_uuid,
               inherited_configuration=str(base),inherited_configuration_sha256=digest(base),preprocessing_review=review)
    cfg['environment'].update(JAX_COMPILATION_CACHE_DIR=str(run/'compilation_cache'),MPLCONFIGDIR=str(v/'matplotlib_cache'))
    (run/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    shutil.copyfile(partial,run/'input_arrays.npz');shutil.copyfile(prepared/'preprocessing_audit.json',run/'input_preprocessing_audit.json')
    np.save(run/'input_partial.npy',points,allow_pickle=False)
    print(json.dumps({'input':str(partial),'sha256':cfg['input_sha256'],'models_and_settings':'identical to HONA','seed':cfg['seed']}))

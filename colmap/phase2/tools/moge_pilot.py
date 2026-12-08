"""One-image pretrained MoGe-2 observation, no completion-model inference."""
import argparse,hashlib,json,shutil,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
import torch


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--image',default='IMG_7279.jpeg');p.add_argument('--size',type=int,default=512)
    p.add_argument('--source',type=Path,help='Explicit single photograph; defaults to the original HONA directory')
    p.add_argument('--mask-config',type=Path,help='Vehicle-specific normalized silhouette polygons and optional exclusions')
    p.add_argument('--tokens',type=int,default=1200);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    if a.size>640 or a.tokens>1200:raise ValueError('Initial pilot limited to <=640px, <=1200 tokens')
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('One visible CUDA GPU required')
    torch.backends.cudnn.benchmark=False
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(3*1024**3/total,0)
    from moge.model.v2 import MoGeModel
    checkpoint=root/'phase2/checkpoints/moge2_vits/model.pt'
    source=a.source.resolve() if a.source else root/'HONA_2048'/a.image
    if source.name!=a.image:raise ValueError('Source filename must match --image')
    image=Image.open(source).convert('RGB');original_size=image.size
    shutil.copyfile(source,out/'original.jpeg')
    mask_config=a.mask_config or root/'setup/vehicle_rois.json'
    mask_spec=json.loads(mask_config.read_text());poly=mask_spec['polygons'][a.image]
    mask=Image.new('L',image.size);ImageDraw.Draw(mask).polygon([(x*image.width,y*image.height) for x,y in poly],fill=255)
    for hole in mask_spec.get('exclusions',{}).get(a.image,[]):
        ImageDraw.Draw(mask).polygon([(x*image.width,y*image.height) for x,y in hole],fill=0)
    mask.save(out/'vehicle_mask_original.png')
    image.thumbnail((a.size,a.size),Image.Resampling.LANCZOS);mask=mask.resize(image.size,Image.Resampling.NEAREST)
    vehicle_mask=binary_erosion(np.array(mask)>0,iterations=2)
    rgb=np.array(image);image.save(out/'input_rgb.png');Image.fromarray(vehicle_mask.astype('u1')*255).save(out/'vehicle_mask.png')
    config=dict(image=a.image,source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                mask_config=str(mask_config.resolve()),mask_config_sha256=hashlib.sha256(mask_config.read_bytes()).hexdigest(),
                original_size=original_size,input_size=image.size,num_tokens=a.tokens,
                checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                source_revision='925b8ed835a7a9cdb7578ba15c658a0afc969030',model='Ruicheng/moge-2-vits-normal',
                inference_mode=True,precision='official FP16 autocast; FP32 output geometry',torch_version=torch.__version__,
                torch_cuda_version=torch.version.cuda,allocator_limit_bytes=3*1024**3,
                coordinate_system='OpenCV camera: X right, Y down, Z forward; model-estimated metric scale, not measured ground truth',
                evaluation_setting='genuine single-image observation: geometry, camera intrinsics and mask prediction use only this photograph',
                foreground_mask='manual vehicle silhouette and optional background holes, resized with nearest-neighbor and eroded by two pixels; intersect model valid mask')
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    model=MoGeModel.from_pretrained(checkpoint).eval().to('cuda')
    model.encoder.enable_pytorch_native_sdpa()
    tensor=torch.from_numpy(rgb.copy()).permute(2,0,1).float().div(255).to('cuda')
    torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    with torch.inference_mode():
        result=model.infer(tensor,num_tokens=a.tokens,use_fp16=True,apply_mask=False)
    torch.cuda.synchronize();elapsed=time.monotonic()-start
    prediction={k:v.detach().cpu().numpy() for k,v in result.items()}
    for key,name in [('points','point_map.npy'),('depth','depth.npy'),('mask','model_valid_mask.npy'),('normal','normal_map.npy')]:
        if key in prediction:np.save(out/name,prediction[key],allow_pickle=False)
    np.save(out/'intrinsics_normalized.npy',prediction['intrinsics'],allow_pickle=False)
    valid=vehicle_mask&prediction['mask']&np.isfinite(prediction['points']).all(-1)&(prediction['depth']>0)
    np.save(out/'foreground_valid_mask.npy',valid,allow_pickle=False)
    np.savez_compressed(out/'foreground_raw.npz',xyz=prediction['points'][valid].astype('f4'),rgb=rgb[valid],uv=np.column_stack(np.nonzero(valid)[::-1]).astype('i4'))
    (out/'inference_receipt.json').write_text(json.dumps(dict(inference_seconds=elapsed,foreground_pixels=int(valid.sum()),
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        intrinsics_normalized=prediction['intrinsics'].tolist()),indent=2)+'\n')
    print(json.dumps(dict(inference_seconds=elapsed,foreground_pixels=int(valid.sum()),torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())))


if __name__=='__main__':main()

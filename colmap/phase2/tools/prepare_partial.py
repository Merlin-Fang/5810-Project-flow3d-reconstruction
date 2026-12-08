"""Auditable real-camera -> native-PCN similarity from visible semantic landmarks.

This is a proposed real-data transform, not a change to training preprocessing.
Hidden-side centering uses an explicit training-shape width prior, not the
partial point centroid. The remaining pose/scale uncertainty requires review.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from geometry import write_ply,visualize


def sample_landmark(points,uv):
    x,y=uv;patch=points[y-2:y+3,x-2:x+3].reshape(-1,3)
    patch=patch[np.isfinite(patch).all(1)&(patch[:,2]>0)]
    if not len(patch):raise ValueError('No valid depth near landmark')
    return np.median(patch,axis=0)


def fps(x,n):
    count=min(len(x),n);order=np.lexsort((x[:,2],x[:,1],x[:,0]));p=x[order]
    distance=np.full(len(p),np.inf);chosen=[];index=0
    for _ in range(count):
        chosen.append(index);distance=np.minimum(distance,np.sum((p-p[index])**2,axis=1));distance[chosen]=-1;index=int(np.argmax(distance))
    return order[np.array(chosen)]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--spec',type=Path,help='Reviewed vehicle-specific landmarks and dimension-ratio prior');a=p.parse_args()
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    spec=json.loads(a.spec.read_text()) if a.spec else None
    expected_image=Path(spec['image']).name if spec else 'IMG_7279.jpeg'
    if json.loads((a.run/'config.json').read_text())['image']!=expected_image:raise ValueError('Landmark image does not match geometry source')
    image=Image.open(a.run/'input_rgb.png').convert('RGB')
    if image.size!=(512,384):raise ValueError('Unexpected landmark image size')
    landmarks=dict(rear_hub=[109,265],front_hub=[376,287],rear_contact=[109,294],front_contact=[378,320],
                   rear_bumper=[69,230],front_bumper=[458,266],roof=[236,151])
    if spec:landmarks=spec['landmarks_pixels_512']
    length=spec['native_full_length'] if spec else .8800203204154968
    width=(spec['native_full_width'] if 'native_full_width' in spec else length*spec['assumed_width_m']/spec['assumed_length_m']) if spec else .37810343503952026
    points=np.load(a.run/'point_map.npy',allow_pickle=False)
    lm={k:sample_landmark(points,v) for k,v in landmarks.items()}
    for key,samples in (spec.get('landmark_groups',{}) if spec else {}).items():
        lm[key]=np.mean([sample_landmark(points,uv) for uv in samples],axis=0)
    forward=lm['front_hub']-lm['rear_hub'];forward/=np.linalg.norm(forward)
    up=(lm['rear_hub']-lm['rear_contact']+lm['front_hub']-lm['front_contact'])/2
    up-=up.dot(forward)*forward;up/=np.linalg.norm(up)
    side=np.cross(forward,up);side/=np.linalg.norm(side);up=np.cross(side,forward)
    rotation=np.stack([forward,up,side])
    span=(lm['front_bumper']-lm['rear_bumper']).dot(forward)
    if span<=0:raise ValueError('Invalid landmark length')
    rear_extension=float(spec.get('rear_extension_fraction_of_body_length',0)) if spec else 0.
    rear_endpoint=lm['rear_bumper']-forward*(rear_extension*span)
    span*=1+rear_extension
    scale=float(length/span)
    # Whole-length center from visible front/rear bumper landmarks; vertical
    # center from road contact and roof; side offset from explicit width prior.
    midpoint=(lm['front_bumper']+rear_endpoint)/2
    center_native_axes=rotation@midpoint
    center_native_axes[1]=((lm['rear_contact']+lm['front_contact'])/2+lm['roof']).dot(up)/2
    visible_side=(lm['rear_hub']+lm['front_hub']).dot(side)/2
    # Infer which right-handed side faces the camera; never reflect the vehicle.
    visible_sign=float(np.sign(-((lm['rear_hub']+lm['front_hub'])/2).dot(side))) if spec else 1.
    if visible_sign==0:raise ValueError('Ambiguous visible side')
    center_native_axes[2]=visible_side-visible_sign*width/(2*scale)
    center=rotation.T@center_native_axes
    transform=np.eye(4);transform[:3,:3]=scale*rotation;transform[:3,3]=-scale*rotation@center
    inverse=np.linalg.inv(transform)
    raw=np.load(a.run/'inspection/vehicle_clean.npz',allow_pickle=False);xyz=raw['xyz'];rgb=raw['rgb'];uv=raw['uv']
    processed=xyz@transform[:3,:3].T+transform[:3,3]
    chosen=fps(processed,2048);partial=np.zeros((1,2048,3),np.float32);mask=np.zeros((1,2048),bool)
    partial[0,:len(chosen)]=processed[chosen];mask[0,:len(chosen)]=True
    np.savez(out/'model_input.npz',partial=partial,mask=mask)
    np.save(out/'processed_points.npy',processed.astype('f4'),allow_pickle=False)
    np.save(out/'source_indices.npy',chosen,allow_pickle=False)
    np.save(out/'source_uv.npy',uv[chosen],allow_pickle=False)
    np.save(out/'source_flat_pixel_indices.npy',uv[chosen,1]*image.width+uv[chosen,0],allow_pickle=False)
    np.save(out/'transform.npy',transform,allow_pickle=False);np.save(out/'inverse_transform.npy',inverse,allow_pickle=False)
    write_ply(out/'vehicle_native.ply',processed,rgb);write_ply(out/'partial_2048.ply',partial[0,mask[0]],rgb[chosen])
    visualize(out/'full_views',processed,rgb,'MoGe single-image observation · proposed PCN coordinates',vertical_axis='y')
    visualize(out/'partial_views',partial[0,mask[0]],rgb[chosen],'Model review candidate · 2048 observed points · +X front / +Y up',vertical_axis='y')
    draw=ImageDraw.Draw(image)
    for name,(x,y) in landmarks.items():draw.ellipse((x-3,y-3,x+3,y+3),fill='yellow');draw.text((x+4,y-13),name,fill='red')
    for name,samples in (spec.get('landmark_groups',{}) if spec else {}).items():
        for x,y in samples:draw.ellipse((x-2,y-2,x+2,y+2),fill='cyan')
    image.save(out/'landmarks.png')
    recovered=partial[0,mask[0]].astype('f8')@inverse[:3,:3].T+inverse[:3,3]
    error=float(np.max(np.abs(recovered-xyz[chosen])))
    assert np.allclose(np.linalg.det(rotation),1,atol=1e-6)
    assert np.allclose(np.linalg.svd(transform[:3,:3])[1],scale,atol=1e-7)
    assert error<1e-5 and len(np.unique(chosen))==len(chosen) and partial.dtype==np.float32 and mask.dtype==bool
    audit=dict(status='candidate prepared for review; no completion inference',source=str(a.run),evaluation_setting='genuine single-image geometry; alignment uses only same-image landmarks and explicit training distribution size priors',
        front_sign_evidence='First four training car targets visually show hood/front at +X; pcn_orientation_audit/training_axes.png',
        target_convention='+X forward, +Y up, right-handed +Z',visible_side_native_z_sign=visible_sign,landmarks_pixels=landmarks,
        landmark_camera_xyz={k:v.tolist() for k,v in lm.items()},rear_endpoint_camera_xyz=rear_endpoint.tolist(),rear_extension_fraction_of_body_length=rear_extension,
        rotation=rotation.tolist(),scale=scale,whole_vehicle_center_camera=center.tolist(),
        transform=transform.tolist(),inverse_transform=inverse.tolist(),uniform_scale_singular_values=np.linalg.svd(transform[:3,:3])[1].tolist(),
        centering='visible bumper midpoint longitudinally; contact/roof midpoint vertically; visible wheel-hub side shifted inward by half the explicit whole-vehicle width prior',
        priors=dict(full_length=length,full_width=width,source=spec['prior_rationale'] if spec else 'Phase 1 first-64-training-object native-coordinate summary',vehicle_spec=spec),
        limitations=['Monocular depth, scale and orientation are estimated, not measured','Hidden-side center uses an explicit approximate width prior; vehicle proportions can differ from training cars','Bumper, roof and wheel landmarks are manual and approximate; they do not prove metric calibration','Native training data were not renormalized; this is a separately audited proposed real-data similarity'],
        sampling='deterministic exact FPS, lexicographic XYZ start, 2048 unique indices; real observations only; zero-pad and mask if fewer',
        source_clean_points=len(xyz),input_points=int(mask.sum()),partial_shape=list(partial.shape),mask_shape=list(mask.shape),
        inverse_roundtrip_max_abs_error=error,processed_min_xyz=processed.min(0).tolist(),processed_max_xyz=processed.max(0).tolist())
    (out/'preprocessing_audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps({k:audit[k] for k in ['scale','source_clean_points','input_points','inverse_roundtrip_max_abs_error','processed_min_xyz','processed_max_xyz']},indent=2))


if __name__=='__main__':main()

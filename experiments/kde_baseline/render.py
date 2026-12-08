"""Reuse historical scientific renderer and exact representative IDs; CPU only."""
import ast,json,os,argparse
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/cis5180_kde_matplotlib')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from team_completion.evaluation import load_development_data
from team_completion.artifacts import digest,json_write
ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'runs/CIS5180_CVAE16K_three_seed_evaluation_20261118_164430'
FM=ROOT/'runs/CIS5180_FM_RFNet16K_final_evaluation_20261119'
AUD=ROOT/'runs/CIS5180_CVAE_ablations_20261119/analysis_audit_20261119'
source=(OLD/'figures.py').read_text();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='panel')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(OLD/'figures.py'),'exec'),globals())
legacy_panel=panel
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
VIEWS=[(20,-55),(0,-90)]
read=lambda p:json.loads(Path(p).read_text())
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);arg=parser.parse_args();out=arg.run.resolve();figdir=out/'figures';figdir.mkdir(exist_ok=False)
 data=load_development_data(ROOT/'data/pcn/processed/cars_official_v1');ids=list(data.val_ids)
 records=[r for r in read(FM/'visualization_selection.json') if r['role']=='historical representative'];assert [r['index'] for r in records]==[99,93,79,85]
 clouds={'KDE16K':np.load(out/'predictions.npy',mmap_mode='r'),'CVAE16K':np.load(OLD/'seed0/prior_predictions.npy',mmap_mode='r'),'FM+RFNet16K':np.load(FM/'rfnet_actual_B1.npy',mmap_mode='r')}
 metrics={'KDE16K':read(out/'per_car_metrics.json'),'CVAE16K':read(FM/'PCN_CVAE_seed0_per_car.json'),'FM+RFNet16K':read(FM/'FM_RFNet_per_car.json')}
 metadata=[];pngs=[]
 def arrays(i):
  ex=data.example('val',ids[i],view=0);return [ex.observation,ex.target]+[v[i] for v in clouds.values()]
 def titles(i):
  return ['Partial','GT16K']+[f'{name}\nCD-L1 {metrics[name][i]["chamfer_l1" if name=="KDE16K" else "CD_L1"]:.5f}' for name in clouds]
 def bounds(a):
  lo=np.min([p.min(0) for p in a],0);hi=np.max([p.max(0) for p in a],0);margin=np.maximum(.04*(hi-lo),.012);return lo-margin,hi+margin
 def panel(ax,p,b,view,title):
  legacy_panel(ax,p,1,view,None);lo,hi=b;span=hi-lo
  ax.set(xlim=(lo[0],hi[0]),ylim=(lo[2],hi[2]),zlim=(lo[1],hi[1]));ax.set_box_aspect((span[0],span[2],span[1]),zoom=1.2)
  if title:ax.set_title(title,fontsize=21,pad=5)
 def save(fig,name,dpi=300):
  path=figdir/name;path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path.with_suffix('.png'),dpi=dpi);fig.savefig(path.with_suffix('.pdf'),dpi=dpi);plt.close(fig)
  pngs.append(str(path.with_suffix('.png').relative_to(out)));print('FIGURE',name,flush=True)
 def sheet(reps,name):
  fig=plt.figure(figsize=(19.5,7.4*len(reps)+.6));outer=fig.add_gridspec(len(reps),1,left=.004,right=.996,bottom=.018,top=.99,hspace=.05)
  for k,r in enumerate(reps):
   i=r['index'];a=arrays(i);b=bounds(a);sub=outer[k].subgridspec(4,5,height_ratios=[.20,.40,1,1],wspace=.01,hspace=0)
   label=chr(65+[99,93,79,85].index(i))
   heading=fig.add_subplot(sub[0,:]);heading.set_axis_off();heading.text(.01,.5,f'{label}. {ids[i]}',fontsize=19,va='center')
   for j,title in enumerate(titles(i)):
    header=fig.add_subplot(sub[1,j]);header.set_axis_off();header.text(.5,.5,title,ha='center',va='center',fontsize=21)
   for v,view in enumerate(VIEWS):
    for j,(p,title) in enumerate(zip(a,titles(i))):
     ax=fig.add_subplot(sub[v+2,j],projection='3d');panel(ax,p,b,view,None)
   metadata.append(dict(figure=name,index=i,object_id=ids[i],role='exact historical representative, unchanged selection',native_bounds=[b[0].tolist(),b[1].tolist()],cameras=VIEWS))
  fig.text(.99,.005,'Same selected seed-0 neural checkpoints | one fixed2026 sample | native Y up | every point shown; shared bounds per car',ha='right',fontsize=14)
  save(fig,name,dpi=240 if len(reps)==4 else 300)
 sheet(records,'five_column_comparison')
 sheet(records[:2],'five_column_comparison_part1')
 sheet(records[2:],'five_column_comparison_part2')
 for r in records:
  i=r['index'];sheet([r],f'individual/{i:03d}_{ids[i].split("/")[-1]}')
 # Aggregate chart uses audited neural means and training-seed sample SD, not per-car spread.
 models=read(AUD/'integrated_model_summary.json')['models'];kde=read(out/'summary.json')
 chart=[dict(model='KDE16K (no training; one fixed draw)',mean=kde['chamfer_l1'],sd=None),
  *[dict(model=r['model']+f' (n={r["n_training_seeds"]} train seed'+('s)' if r['n_training_seeds']>1 else ')'),mean=r['chamfer_l1'],sd=r['training_seed_sample_SD_CD_L1']) for r in [models[0],models[2],models[1],models[3]]]]
 fig,ax=plt.subplots(figsize=(12.5,5.8),layout='constrained');y=np.arange(5);colors=['#919aa4','#bb8341','#4d8cab','#43794f','#8f5988']
 ax.barh(y,[r['mean'] for r in chart],color=colors,height=.62,xerr=[r['sd'] or 0 for r in chart],capsize=4,error_kw={'lw':1,'color':'#222'})
 ax.set(yticks=y,yticklabels=[r['model'] for r in chart],xlabel='Mean canonical CD-L1 vs full GT16K (lower is better)',xlim=(0,.0355),title='Same100 development cars ·16,384 outputs · native coordinates · no best-of-K');ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
 for i,r in enumerate(chart):ax.text(r['mean']+.0004,i,f"{r['mean']:.9f}"+(f" ± {r['sd']:.9f}" if r['sd'] is not None else ''),va='center',fontsize=10)
 ax.text(.99,-.17,'Error bars: sample SD across3 independent training seeds, not a confidence interval.\nSingle-seed methods have no training-seed uncertainty estimate; KDE is observation-only.',ha='right',va='top',transform=ax.transAxes,fontsize=9)
 save(fig,'aggregate_CD_L1',dpi=300)
 json_write(out/'aggregate_comparison.json',chart)
 json_write(figdir/'protocol.json',dict(columns=['Partial','GT16K','KDE16K','CVAE16K','FM2048 + RFNet16K'],objects=metadata,
  shared_bounds='Union of all five displayed native clouds, margin4% >=.012; same equal physical axis scale/zoom1.2; no independent KDE crop/rescale',
  all_points_shown=True,coordinate_alignment=False,coordinate_clipping=False,height_color_scale=[-.2,.35],marker_area=.65,alpha=.95,axes='plotX,Z,Y; nativeYup',
  cameras=VIEWS,source_renderer=str(OLD/'figures.py'),source_sha256=digest(OLD/'figures.py'),original_final_renderer_sha256=digest(FM/'figures.py'),
  original_historical_ids=True,display_checkpoints=dict(CVAE='seed0/update_00050000',FM='seed0/update_00050000',RFNet='seed0/update_00120000'),FM_sampler='Euler50',
  figures=pngs,no_neural_inference=True,all_PNGs_have_matching_PDF=True))
 print('KDE_FIGURES_COMPLETE',flush=True)
if __name__=='__main__':main()

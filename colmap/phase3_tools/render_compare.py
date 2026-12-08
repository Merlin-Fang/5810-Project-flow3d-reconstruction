"""Four panels, one native frame/scale/view, no prediction postprocessing."""
import argparse,json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import proj3d

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from team_completion.artifacts import export_ply


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--figures',type=Path);a=p.parse_args();run=a.run
    figures=a.figures or run
    figures.mkdir(parents=True,exist_ok=True)
    for name in ['comparison_row.png','comparison_row_large.png','comparison_row.pdf','comparison_three_views.png','comparison_three_views_large.png','comparison_three_views.pdf','visualization.json']:
        if (figures/name).exists():raise FileExistsError(figures/name)
    names=['Input partial','KDE','CVAE','FM + RFNet'];keys=['input_partial','kde_output','cvae_output','fm_rfnet_output']
    arrays=[np.load(run/(k+'.npy'),allow_pickle=False) for k in keys]
    for key,x in zip(keys,arrays):
        assert x.dtype==np.float32 and x.ndim==2 and x.shape[1]==3 and np.isfinite(x).all()
        if key!='input_partial':assert x.shape==(16384,3)
    if not (run/'input_partial.ply').exists():export_ply(run/'input_partial.ply',arrays[0])
    extent=max(.5,max(float(np.abs(x).max()) for x in arrays))*1.07
    norm=Normalize(-.2,.35)
    def panel(ax,xyz,elevation,azimuth):
        # Repository rendering convention: display X,Z,Y so native Y is up.
        ax.scatter(xyz[:,0],xyz[:,2],xyz[:,1],c=xyz[:,1],norm=norm,cmap='viridis',
                   s=.85,alpha=1.,depthshade=False,linewidths=0,rasterized=True)
        ax.set(xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-extent,extent))
        ax.set_box_aspect((1,1,1));ax.set_proj_type('ortho');ax.view_init(elevation,azimuth)
        ax.set_axis_off();ax.set_facecolor('white')
    def frame(fig,axes,clouds):
        # One camera zoom for the whole figure, with every projected point inside
        # its panel. Native origin, limits and model coordinates stay unchanged.
        zoom=2.0
        while True:
            for ax in axes:ax.set_box_aspect((1,1,1),zoom=zoom)
            fig.canvas.draw()
            bounds=[];fits=True
            for ax,xyz in zip(axes,clouds):
                x,y,_=proj3d.proj_transform(xyz[:,0],xyz[:,2],xyz[:,1],ax.get_proj())
                pixel=ax.transData.transform(np.column_stack((x,y)))
                uv=(pixel-np.array([ax.bbox.x0,ax.bbox.y0]))/np.array([ax.bbox.width,ax.bbox.height])
                bounds.append([uv.min(axis=0).tolist(),uv.max(axis=0).tolist()])
                fits &= bool((uv>=.035).all() and (uv<=.965).all())
            if fits:return zoom,bounds
            zoom*=.97
            if zoom<.5:raise RuntimeError('Unable to frame all projected points')
    fig=plt.figure(figsize=(16,4.7),facecolor='white')
    axes=[]
    for i,(name,xyz) in enumerate(zip(names,arrays)):
        ax=fig.add_subplot(1,4,i+1,projection='3d');panel(ax,xyz,20,-55)
        axes.append(ax)
        ax.set_title(name,fontsize=20,fontweight='semibold',pad=7)
        ax.text2D(.5,.91,f'{len(xyz):,} points',transform=ax.transAxes,ha='center',fontsize=11,color='#58616b')
    fig.subplots_adjust(left=.01,right=.99,bottom=.07,top=.88,wspace=0)
    fig.text(.5,.025,'Single-image MoGe-2 partial · qualitative real-world comparison · native coordinates, common scale and view · no ground truth',ha='center',fontsize=10,color='#59636e')
    zoom,projected_bounds=frame(fig,axes,arrays)
    fig.savefig(figures/'comparison_row.png',dpi=200,facecolor='white')
    fig.savefig(figures/'comparison_row_large.png',dpi=400,facecolor='white')
    fig.savefig(figures/'comparison_row.pdf',dpi=300,facecolor='white');plt.close(fig)
    views=[(20,-55),(0,-90),(90,-90)];fig=plt.figure(figsize=(16,11),facecolor='white')
    axes=[];clouds=[]
    for row,(elev,azim) in enumerate(views):
        for col,(name,xyz) in enumerate(zip(names,arrays)):
            ax=fig.add_subplot(3,4,row*4+col+1,projection='3d');panel(ax,xyz,elev,azim)
            axes.append(ax);clouds.append(xyz)
            ax.set_title(name if row==0 else ['','Side view','Top view'][row],fontsize=15,pad=0)
    fig.subplots_adjust(left=.01,right=.99,bottom=.03,top=.95,wspace=0,hspace=0)
    companion_zoom,companion_bounds=frame(fig,axes,clouds)
    fig.savefig(figures/'comparison_three_views.png',dpi=200,facecolor='white')
    fig.savefig(figures/'comparison_three_views_large.png',dpi=300,facecolor='white')
    fig.savefig(figures/'comparison_three_views.pdf',dpi=300,facecolor='white');plt.close(fig)
    (figures/'visualization.json').write_text(json.dumps(dict(panels=names,point_counts=[len(x) for x in arrays],
        common_symmetric_native_limits=[-extent,extent],common_origin=[0,0,0],
        display_axes=['X','Z','Y'],native_vertical_axis='Y',elevation=20,azimuth=-55,projection='orthographic',
        camera_zoom=zoom,projected_panel_bounds_fraction=projected_bounds,
        all_projected_points_inside_panel=True,companion_camera_zoom=companion_zoom,
        companion_projected_panel_bounds_fraction=companion_bounds,
        marker_area=.85,color='shared native-Y viridis scale [-0.2,0.35]',
        prediction_filtering=False,point_subsampling=False,model_specific_centering_or_scaling=False,
        all_points_inside_limits=True,main_figure_panels=4,main_figure_rows=1),indent=2)+'\n')
    print('Saved four-panel PNG, large PNG, PDF and three-view companion; no coordinates changed.')


if __name__=='__main__':main()

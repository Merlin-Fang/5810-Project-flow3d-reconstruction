"""Matched plots use all points, identical bounds/markers/cameras; no model imports."""
from pathlib import Path
import numpy as np
from .common import atomic

PRESPECIFIED = [99, 98, 93, 79, 46, 85, 58, 62]


def selection(scores):
    order = np.argsort(scores)
    chosen = [(i, 'prespecified existing eight-car cohort') for i in PRESPECIFIED]
    for index, why in [(int(order[0]), 'explicit score-selected easiest'),
                       (int(order[len(order)//2]), 'explicit score-selected median'),
                       (int(order[-1]), 'explicit score-selected hardest')]:
        if index not in [x[0] for x in chosen]: chosen.append((index, why))
    return chosen


def matched(out, ids, partials, targets, methods, scores, selected=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps, ImageDraw
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    selected = selected or selection(scores)
    thumbnails = []; records = []
    for i, why in selected:
        arrays = [partials[i], targets[i]] + [np.asarray(x[i]) for x in methods.values()]
        names = ['Partial', 'GT16K'] + list(methods)
        limit = max(.55, max(float(np.abs(x).max()) for x in arrays)*1.025)
        fig = plt.figure(figsize=(3.2*len(names), 8.4))
        for row, (elev, azim) in enumerate([(20,-55),(0,-90),(90,-90)]):
            for col,(name,xyz) in enumerate(zip(names,arrays)):
                ax = fig.add_subplot(3,len(names),row*len(names)+col+1,projection='3d')
                ax.scatter(xyz[:,0],xyz[:,2],xyz[:,1],s=.65,c=xyz[:,1],cmap='viridis',vmin=-.2,vmax=.35,linewidths=0)
                ax.set(xlim=(-limit,limit),ylim=(-limit,limit),zlim=(-limit,limit))
                ax.set_box_aspect((1,1,1),zoom=1.5);ax.view_init(elev=elev,azim=azim);ax.set_axis_off()
                if row==0:ax.set_title(name,fontsize=9)
        fig.suptitle(f'{ids[i]} | {why} | Y up, native bounds ±{limit:.3f}',fontsize=10)
        fig.subplots_adjust(left=.005,right=.995,bottom=.005,top=.89,wspace=.01,hspace=-.1)
        path=out/f'{i:03d}_{ids[i].split("/")[-1]}.png';fig.savefig(path,dpi=140);plt.close(fig)
        with Image.open(path) as im:
            thumb=ImageOps.contain(im.convert('RGB'),(1100,520));thumbnails.append(thumb.copy())
        records.append(dict(index=i,object_id=ids[i],reason=why,figure=path.name,shared_bound=limit))
    sheet=Image.new('RGB',(2200,550*((len(thumbnails)+1)//2)),'white')
    for j,im in enumerate(thumbnails):sheet.paste(im,((j%2)*1100,(j//2)*550))
    sheet.save(out/'contact_sheet.png')
    atomic(out/'selection_and_protocol.json',dict(objects=records,axes='X,Z,Y; Y up',
        cameras=[[20,-55],[0,-90],[90,-90]],marker_area=.65,all_points_shown=True,coordinate_clipping=False))

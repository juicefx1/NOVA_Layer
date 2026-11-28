import sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path.home()/"mnt/NOVA_Layer/02_Source/tools"))
from research_fusion_benchmark import index, load_alpha
from nova_layer.app.shot_analysis import analyze_shot, recommend
R=Path.home()/"mnt/NOVA_Layer/06_Test"
clips=[("short_hair","benchmarks/short_hair","frames",100,121),("long_hair","benchmarks/long_hair","frames",180,203)]
for n,a,b in [("kb_102_013_man",60,83),("kb_101_056_flyaway",20,43),("kb_102_008_messy",8,31),("kb_116_028_longback",10,33),("kb_102_014_green",10,33)]:
    clips.append((n+" (comp)","benchmarks/"+n,"frames",a,b)); clips.append((n+" (plate)","benchmarks/"+n,"plate",a,b))
clips += [("fighter (green)","reports/greenscreen/fighter","frames",90,119),("presenter (green)","reports/greenscreen/presenter","frames",100,129)]
for name,rel,fr,a,b in clips:
    D=R/rel; frames=index(D/fr); masks=index(D/"masks")
    nums=[a,a+1,(a+b)//2,(a+b)//2+1,b-1,b]
    samples=[(np.asarray(Image.open(frames[k]).convert("RGB")), load_alpha(masks[k])>0.5) for k in nums]
    f=analyze_shot(samples, frame_numbers=nums); rep=recommend(f)
    p=rep.recommendation("edge_region").value+"px "+rep.recommendation("temporal_smoothing").value; r=rep.recommendation("matting_input_resample").value
    print(f"{name:28s} deform={f.deformation:.3f} screen={f.screen:5s} cov={f.screen_coverage:.2f} detail={f.edge_detail:.2f} scale={f.crop_to_model_scale:.2f} shift={f.motion_shift:.3f} iou={f.motion_iou:.3f} -> {p:14s} {r}")

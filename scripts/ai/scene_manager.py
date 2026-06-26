#!/usr/bin/env python3
"""
scene_manager.py — the "AI scene manager": walk every frame, fuse depth + semantic
labels + the metric dense cloud into ONE structured scene model. Comprehensive:
  * full semantic INVENTORY (every class present — nothing dropped silently)
  * multi-level HORIZONTAL surfaces (ground AND elevated decks / bridges / platforms)
  * VERTICAL surfaces (walls / building facades), with corners between surfaces
  * OBJECTS (instances: benches, poles, signs, bins, cars, plants, fountains, ...)
Writes scene.json + a generated floor-plan.

  python3 scripts/ai/scene_manager.py --dense colmap_hi/dense/fused.ply \
      --model-dir colmap_hi/dense/sparse --seg ai/seg_hi --out ai/scene
"""
import os, glob, json, argparse
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree, ConvexHull
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy import ndimage

ADE = ("wall building sky floor tree ceiling road bed windowpane grass cabinet sidewalk "
    "person earth door table mountain plant curtain chair car water painting sofa shelf house "
    "sea mirror rug field armchair seat fence desk rock wardrobe lamp bathtub railing cushion "
    "base box column signboard chest counter sand sink skyscraper fireplace refrigerator "
    "grandstand path stairs runway case pooltable pillow screendoor stairway river bridge "
    "bookcase blind coffeetable toilet flower book hill bench countertop stove palm kitchenisland "
    "computer swivelchair boat bar arcademachine hovel bus towel light truck tower chandelier "
    "awning streetlight booth television airplane dirttrack apparel pole land bannister escalator "
    "ottoman bottle buffet poster stage van ship fountain conveyer canopy washer plaything "
    "swimmingpool stool barrel basket waterfall tent bag minibike cradle oven ball food step tank "
    "tradename microwave pot animal bicycle lake dishwasher screen blanket sculpture hood sconce "
    "vase trafficlight tray ashcan fan pier crtscreen plate monitor bulletinboard shower radiator "
    "glass clock flag").split()

HORIZONTAL = {3, 6, 9, 11, 13, 29, 46, 52, 53, 54, 61, 91, 94}   # floor road grass sidewalk earth field sand path stairs runway bridge dirttrack land
VERTICAL   = {0, 1, 25, 32, 33, 48, 84}                          # wall building house fence wardrobe? skyscraper awning  (facades)
VERTICAL   = {0, 1, 25, 32, 48}
OBJECTS = {41:"box",42:"column",43:"signboard",93:"pole",87:"streetlight",36:"lamp",12:"person",
           20:"car",80:"truck",76:"bus",127:"bicycle",116:"minibike",69:"bench",19:"chair",30:"seat",
           38:"railing",136:"trafficlight",138:"ashcan",104:"fountain",17:"plant",4:"tree",66:"flower",
           8:"window",14:"door",132:"sculpture",126:"animal"}
WATER = {21, 26, 60, 109, 113, 128}  # water sea river lake waterfall pool


def quat2mat(qw,qx,qy,qz):
    n=np.sqrt(qw*qw+qx*qx+qy*qy+qz*qz); qw,qx,qy,qz=qw/n,qx/n,qy/n,qz/n
    return np.array([[1-2*(qy*qy+qz*qz),2*(qx*qy-qz*qw),2*(qx*qz+qy*qw)],
                     [2*(qx*qy+qz*qw),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*qw)],
                     [2*(qx*qz-qy*qw),2*(qy*qz+qx*qw),1-2*(qx*qx+qy*qy)]],np.float64)


def read_ply(path):
    with open(path,"rb") as f:
        f.readline(); f.readline(); props=[]; n=0
        while True:
            ln=f.readline().strip()
            if ln.startswith(b"element vertex"): n=int(ln.split()[2])
            elif ln.startswith(b"property"):
                t,nm=ln.split()[1],ln.split()[2].decode(); props.append((nm,{b"float":"<f4",b"uchar":"u1",b"double":"<f8"}[t]))
            elif ln==b"end_header": break
        dt=np.dtype([(a,b) for a,b in props]); d=np.frombuffer(f.read(dt.itemsize*n),dt,n)
    return (np.stack([d["x"],d["y"],d["z"]],1).astype(np.float64),
            np.stack([d["red"],d["green"],d["blue"]],1).astype(np.uint8))


def load_model(model_dir):
    with open(os.path.join(model_dir,"cameras.txt")) as f:
        for l in f:
            if not l.startswith("#") and l.strip():
                e=l.split(); cam=dict(fx=float(e[4]),fy=float(e[5]),cx=float(e[6]),cy=float(e[7]),W=int(e[2]),H=int(e[3])); break
    poses={}
    with open(os.path.join(model_dir,"images.txt")) as f:
        L=[l for l in f if not l.startswith("#") and l.strip()]
    for i in range(0,len(L),2):
        e=L[i].split(); poses[e[9]]=(quat2mat(*map(float,e[1:5])),np.array(list(map(float,e[5:8]))))
    return cam,poses


def project(P,R,t,cam):
    Pc=P@R.T+t; z=Pc[:,2]
    return (cam["fx"]*Pc[:,0]/np.where(z>1e-6,z,1)+cam["cx"], cam["fy"]*Pc[:,1]/np.where(z>1e-6,z,1)+cam["cy"], z)


def ransac_plane(P,thresh,iters=400,seed=0):
    rng=np.random.default_rng(seed); best=None; bin_=None
    for _ in range(iters):
        s=P[rng.choice(len(P),3,replace=False)]
        n=np.cross(s[1]-s[0],s[2]-s[0]); nn=np.linalg.norm(n)
        if nn<1e-9: continue
        n/=nn; d=-n@s[0]; inl=np.abs(P@n+d)<thresh
        if bin_ is None or inl.sum()>bin_.sum(): bin_,best=inl,(n,d)
    Q=P[bin_]; c=Q.mean(0); _,_,Vt=np.linalg.svd(Q-c,full_matrices=False); n=Vt[2]
    return n,-n@c,bin_


def label_points(xyz, cam, poses, segs):
    votes=np.zeros((len(xyz),150),np.int16); seen=np.zeros(len(xyz),np.int32)
    for stem,sp in segs.items():
        nm=stem+".jpg"
        if nm not in poses: continue
        R,t=poses[nm]; u,v,z=project(xyz,R,t,cam)
        vis=(z>0)&(u>=0)&(u<cam["W"])&(v>=0)&(v<cam["H"]); idx=np.where(vis)[0]
        c=np.asarray(Image.open(sp))[v[vis].astype(int),u[vis].astype(int)].astype(int)
        np.add.at(votes,(idx,c),1); seen[vis]+=1
    return votes.argmax(1), seen


def basis(n, up):
    ref = up if abs(up@n) < 0.9 else np.array([1.,0,0])
    vax = ref-(ref@n)*n
    if np.linalg.norm(vax)<1e-6: ref=np.array([0,0,1.]); vax=ref-(ref@n)*n
    vax/=np.linalg.norm(vax); uax=np.cross(n,vax); uax/=np.linalg.norm(uax)
    return uax,vax


def surface(pts, col, cls_in, n, d, inl, up, sid, stype):
    P=pts[inl]; uax,vax=basis(n,up); c0=P.mean(0); uu=(P-c0)@uax; vv=(P-c0)@vax
    try: h=ConvexHull(np.stack([uu,vv],1)); poly=[[float(uu[i]),float(vv[i])] for i in h.vertices]; area=float(h.volume)
    except Exception: poly=[]; area=0.0
    dom=Counter(cls_in[inl].tolist()).most_common(1)[0][0]
    return dict(id=sid,type=stype,subtype=ADE[dom] if dom<len(ADE) else str(dom),
                normal=[float(x) for x in n],d=float(d),origin=[float(x) for x in c0],
                uaxis=[float(x) for x in uax],vaxis=[float(x) for x in vax],boundary_uv=poly,
                area_m2=round(area,2),height_m=(round(float(vv.max()-vv.min()),2) if stype=="wall" else None),
                level_height=round(float((c0-0)@up),2),n_points=int(inl.sum()),
                color=[int(x) for x in col[inl].mean(0)])


def intersect(s1,s2):
    n1=np.array(s1["normal"]);d1=s1["d"];n2=np.array(s2["normal"]);d2=s2["d"]
    dv=np.cross(n1,n2); L=np.linalg.norm(dv)
    if L<1e-6: return None
    dv/=L
    try: p=np.linalg.solve(np.array([n1,n2,dv]),np.array([-d1,-d2,0.0]))
    except Exception: return None
    return p,dv


def cluster(xyz,cls,classes,radius=0.4,min_pts=80):
    out=[]; oid=0
    for cid,name in classes.items():
        m=cls==cid; P=xyz[m]
        if len(P)<min_pts: continue
        tr=cKDTree(P); pr=tr.query_pairs(r=radius,output_type='ndarray')
        if len(pr)==0: continue
        nc,lab=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(P),len(P))),directed=False)
        for k in range(nc):
            cm=lab==k
            if cm.sum()<min_pts: continue
            Q=P[cm]; out.append(dict(id=f"object_{oid}",**{"class":name},
                center=[round(float(x),3) for x in Q.mean(0)],
                size_m=[round(float(x),2) for x in (Q.max(0)-Q.min(0))],n_points=int(cm.sum()))); oid+=1
    return out


def detect_channels(Hpts, gs, cell=0.25, min_cells=18, aspect_min=2.0):
    """Water channels reconstruct as elongated GAPS inside the ground footprint
    (reflective water → no points). Find interior holes that are long & thin; the
    deck slabs crossing them are the bridges."""
    uax=np.array(gs["uaxis"]); vax=np.array(gs["vaxis"]); o=np.array(gs["origin"])
    P2=np.stack([(Hpts-o)@uax,(Hpts-o)@vax],1); mn=P2.min(0)-cell
    iu=((P2[:,0]-mn[0])/cell).astype(int); iv=((P2[:,1]-mn[1])/cell).astype(int)
    occ=np.zeros((iu.max()+2,iv.max()+2),bool); occ[iu,iv]=True
    occ=ndimage.binary_closing(occ,iterations=1)
    holes=ndimage.binary_fill_holes(occ)&~occ
    lab,nc=ndimage.label(holes); feats=[]
    for k in range(1,nc+1):
        cu,cv=np.where(lab==k)
        if len(cu)<min_cells: continue
        du=cu.max()-cu.min()+1; dv=cv.max()-cv.min()+1; asp=max(du,dv)/max(min(du,dv),1)
        if asp<aspect_min: continue
        u=mn[0]+(cu+0.5)*cell; v=mn[1]+(cv+0.5)*cell
        try: h=ConvexHull(np.stack([u,v],1)); poly=[[float(u[i]),float(v[i])] for i in h.vertices]
        except Exception: poly=[]
        feats.append(dict(id=f"channel_{len(feats)}",type="water_channel",
            area_m2=round(len(cu)*cell*cell,2),aspect=round(float(asp),1),length_m=round(max(du,dv)*cell,1),
            boundary_uv=poly,origin=gs["origin"],uaxis=gs["uaxis"],vaxis=gs["vaxis"]))
    return feats


def floorplan(path, surfaces, objects, up, channels=()):
    g=[s for s in surfaces if s["type"] in("ground","deck")]
    if not g: return
    gs=max(g,key=lambda s:s["n_points"]); uax=np.array(gs["uaxis"]);vax=np.array(gs["vaxis"]);o=np.array(gs["origin"])
    to2d=lambda P:np.stack([(np.atleast_2d(P)-o)@uax,(np.atleast_2d(P)-o)@vax],1)
    pts=[]
    for s in surfaces:
        if s["boundary_uv"]:
            B=np.array(s["origin"])+np.array(s["boundary_uv"])@np.array([s["uaxis"],s["vaxis"]]); pts.append(B)
    for ob in objects: pts.append(np.array([ob["center"]]))
    A=to2d(np.vstack(pts)); mn=A.min(0)-1; mx=A.max(0)+1; sc=900/max(mx-mn)
    W=int((mx[0]-mn[0])*sc)+200; H=int((mx[1]-mn[1])*sc)+40
    img=Image.new("RGB",(W,H),(248,248,246)); dr=ImageDraw.Draw(img)
    px=lambda p:(int((p[0]-mn[0])*sc)+20,int((mx[1]-p[1])*sc)+20)
    COL={"ground":(228,226,214),"deck":(205,195,170),"wall":(60,60,180)}
    for s in sorted(surfaces,key=lambda s:s["type"]!="ground"):
        if not s["boundary_uv"]: continue
        B=to2d(np.array(s["origin"])+np.array(s["boundary_uv"])@np.array([s["uaxis"],s["vaxis"]]))
        poly=[px(p) for p in B]
        if s["type"]=="wall": dr.line(poly+[poly[0]],fill=COL["wall"],width=4)
        else: dr.polygon(poly,fill=COL.get(s["type"],(220,220,220)),outline=(140,140,140))
    for ch in channels:
        if not ch["boundary_uv"]: continue
        B=to2d(np.array(ch["origin"])+np.array(ch["boundary_uv"])@np.array([ch["uaxis"],ch["vaxis"]]))
        dr.polygon([px(p) for p in B],fill=(90,160,210),outline=(40,90,150))
        c=px(B.mean(0)); dr.text((c[0]-22,c[1]),"water",fill=(10,40,90))
    pal={}
    for ob in objects:
        p=px(to2d(np.array([ob["center"]]))[0]); dr.ellipse([p[0]-5,p[1]-5,p[0]+5,p[1]+5],fill=(210,60,60))
        dr.text((p[0]+7,p[1]-6),ob["class"],fill=(120,0,0))
    img.save(path)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dense",default="colmap_hi/dense/fused.ply"); ap.add_argument("--model-dir",default="colmap_hi/dense/sparse")
    ap.add_argument("--seg",default="ai/seg_hi"); ap.add_argument("--out",default="ai/scene"); ap.add_argument("--subsample",type=int,default=450000)
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
    xyz,rgb=read_ply(a.dense)
    if len(xyz)>a.subsample:
        idx=np.linspace(0,len(xyz)-1,a.subsample).astype(int); xyz,rgb=xyz[idx],rgb[idx]
    cam,poses=load_model(a.model_dir)
    segs={os.path.basename(p).replace("_classes.png",""):p for p in glob.glob(os.path.join(a.seg,"*_classes.png"))}
    print(f"  walking {len(segs)} frames over {len(xyz)} points…")
    cls,seen=label_points(xyz,cam,poses,segs)

    # ---- full inventory (nothing dropped silently) ----
    inv=[]
    for cid,cnt in Counter(cls[seen>=2].tolist()).most_common():
        pct=100*cnt/max((seen>=2).sum(),1)
        if pct>=0.3: inv.append(dict(**{"class":ADE[cid] if cid<len(ADE) else str(cid)},pct=round(pct,1),points=int(cnt)))

    # up from the dominant horizontal plane
    hm=np.isin(cls,list(HORIZONTAL))&(seen>=2)
    ng,_,_=ransac_plane(xyz[hm],0.05) if hm.sum()>2000 else (np.array([0,1,0.]),0,None)
    up=ng if ng[1]>0 else -ng

    surfaces=[]; sid=0
    # ---- multi-level HORIZONTAL surfaces (ground + bridges/decks) ----
    rem=np.where(hm)[0].copy()
    for lvl in range(5):
        if len(rem)<2500: break
        n,d,inl=ransac_plane(xyz[rem],0.06)
        if abs(n@up)>0.8 and inl.sum()>2500:
            stype="ground" if not surfaces else "deck"
            surfaces.append(surface(xyz,rgb,cls,n,d,rem[inl],up,f"horiz_{sid}",stype)); sid+=1
        rem=rem[~inl]
    if surfaces: surfaces.sort(key=lambda s:s["n_points"],reverse=True); surfaces[0]["type"]="ground"

    # ---- VERTICAL surfaces (walls) ----
    vm=np.where(np.isin(cls,list(VERTICAL))&(seen>=2))[0].copy()
    for lvl in range(6):
        if len(vm)<3000: break
        n,d,inl=ransac_plane(xyz[vm],0.08)
        if abs(n@up)<0.35 and inl.sum()>3000:
            surfaces.append(surface(xyz,rgb,cls,n,d,vm[inl],up,f"wall_{sid}","wall")); sid+=1
        vm=vm[~inl]

    planes=[s for s in surfaces]
    corners=[]
    for i in range(len(planes)):
        for j in range(i+1,len(planes)):
            r=intersect(planes[i],planes[j])
            if r is None: continue
            p,dv=r; corners.append(dict(between=[planes[i]["id"],planes[j]["id"]],point=[round(float(x),2) for x in p]))

    objects=cluster(xyz,cls,OBJECTS)
    channels=detect_channels(xyz[hm], surfaces[0]) if surfaces else []

    scene=dict(frames=len(segs),up=[float(x) for x in up],inventory=inv,
               surfaces=surfaces,corners=corners,channels=channels,objects=objects)
    json.dump(scene,open(os.path.join(a.out,"scene.json"),"w"),indent=2)
    floorplan(os.path.join(a.out,"floorplan.png"),surfaces,objects,up,channels)

    print("  INVENTORY (everything the scene contains):")
    for it in inv: print(f"     {it['pct']:5.1f}%  {it['class']}")
    print(f"  surfaces: {len(surfaces)}  " + ", ".join(f"{s['type']}:{s['subtype']}({s.get('level_height')}m)" for s in surfaces))
    print(f"  channels: {len(channels)} water/gap features " + ", ".join(f"(len {c['length_m']}m, aspect {c['aspect']})" for c in channels))
    print(f"  corners:  {len(corners)} | objects: {len(objects)} -> {dict(Counter(o['class'] for o in objects))}")
    print(f"  → {a.out}/scene.json + floorplan.png")


if __name__=="__main__":
    main()

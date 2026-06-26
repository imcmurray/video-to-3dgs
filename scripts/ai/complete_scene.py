#!/usr/bin/env python3
"""
complete_scene.py — extend GROUND + WALLS past what the video saw, texture them from
the real frames, and emit the extension as 3D-Gaussian-Splat .ply so it can be merged
INTO the trained splat (filling the void that breaks down when you look around).

Walls are honored as distinct architectural surfaces: each wall plane is extended
until it INTERSECTS the ground (floor) or another wall (corner) — not blob-dilated.

  python3 scripts/ai/complete_scene.py --dense colmap_hi/dense/fused.ply \
      --model-dir colmap_hi/dense/sparse --seg ai/seg_hi --images colmap_hi/dense/images --out ai/complete
"""
import os, glob, argparse
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

GROUND = {3, 6, 9, 11, 13, 29, 52, 91, 94}
WALL   = {0, 1, 32, 25, 48}
C0 = 0.28209479177387814
GAUSS_PROPS = (["x","y","z","scale_0","scale_1","scale_2","opacity",
                "rot_0","rot_1","rot_2","rot_3","f_dc_0","f_dc_1","f_dc_2"]
               + [f"f_rest_{i}" for i in range(45)])


def quat2mat(qw,qx,qy,qz):
    n=np.sqrt(qw*qw+qx*qx+qy*qy+qz*qz); qw,qx,qy,qz=qw/n,qx/n,qy/n,qz/n
    return np.array([[1-2*(qy*qy+qz*qz),2*(qx*qy-qz*qw),2*(qx*qz+qy*qw)],
                     [2*(qx*qy+qz*qw),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*qw)],
                     [2*(qx*qz-qy*qw),2*(qy*qz+qx*qw),1-2*(qx*qx+qy*qy)]],np.float64)


def mat2quat(m):
    t=m[0,0]+m[1,1]+m[2,2]
    if t>0:
        s=np.sqrt(t+1)*2; q=[0.25*s,(m[2,1]-m[1,2])/s,(m[0,2]-m[2,0])/s,(m[1,0]-m[0,1])/s]
    elif m[0,0]>m[1,1] and m[0,0]>m[2,2]:
        s=np.sqrt(1+m[0,0]-m[1,1]-m[2,2])*2; q=[(m[2,1]-m[1,2])/s,0.25*s,(m[0,1]+m[1,0])/s,(m[0,2]+m[2,0])/s]
    elif m[1,1]>m[2,2]:
        s=np.sqrt(1+m[1,1]-m[0,0]-m[2,2])*2; q=[(m[0,2]-m[2,0])/s,(m[0,1]+m[1,0])/s,0.25*s,(m[1,2]+m[2,1])/s]
    else:
        s=np.sqrt(1+m[2,2]-m[0,0]-m[1,1])*2; q=[(m[1,0]-m[0,1])/s,(m[0,2]+m[2,0])/s,(m[1,2]+m[2,1])/s,0.25*s]
    q=np.array(q); return q/np.linalg.norm(q)


def read_ply(path):
    with open(path,"rb") as f:
        f.readline(); f.readline(); props=[]; n=0
        while True:
            ln=f.readline().strip()
            if ln.startswith(b"element vertex"): n=int(ln.split()[2])
            elif ln.startswith(b"property"):
                t,nm=ln.split()[1],ln.split()[2].decode()
                props.append((nm,{b"float":"<f4",b"uchar":"u1",b"double":"<f8"}[t]))
            elif ln==b"end_header": break
        dt=np.dtype([(a,b) for a,b in props]); d=np.frombuffer(f.read(dt.itemsize*n),dt,n)
    return (np.stack([d["x"],d["y"],d["z"]],1).astype(np.float64),
            np.stack([d["red"],d["green"],d["blue"]],1).astype(np.uint8))


def write_ply(path,xyz,rgb,faces):
    with open(path,"w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n")
        for p,c in zip(xyz,rgb): f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        for fc in faces: f.write(f"3 {fc[0]} {fc[1]} {fc[2]}\n")


def write_gaussian_ply(path,arr):
    with open(path,"wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(arr)}\n".encode())
        for p in GAUSS_PROPS: f.write(f"property float {p}\n".encode())
        f.write(b"end_header\n"); f.write(arr.astype("<f4").tobytes())


def surface_gaussians(verts,col,uax,vax,n,step):
    if len(verts)==0: return np.zeros((0,59),np.float32)
    q=mat2quat(np.stack([uax,vax,n],1)); sp=max(step*0.9,0.02)
    g=np.zeros((len(verts),59),np.float32); g[:,0:3]=verts
    g[:,3]=np.log(sp); g[:,4]=np.log(sp); g[:,5]=np.log(0.02); g[:,6]=6.0
    g[:,7:11]=q; g[:,11:14]=(col.astype(np.float32)/255-0.5)/C0
    return g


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
    return (cam["fx"]*Pc[:,0]/np.where(z>1e-6,z,1)+cam["cx"],
            cam["fy"]*Pc[:,1]/np.where(z>1e-6,z,1)+cam["cy"], z)


def ransac_plane(P,thresh,iters=400,seed=0):
    rng=np.random.default_rng(seed); best=None; bin_=None
    for _ in range(iters):
        s=P[rng.choice(len(P),3,replace=False)]
        n=np.cross(s[1]-s[0],s[2]-s[0]); nn=np.linalg.norm(n)
        if nn<1e-9: continue
        n/=nn; d=-n@s[0]; inl=np.abs(P@n+d)<thresh
        if bin_ is None or inl.sum()>bin_.sum(): bin_,best=inl,(n,d)
    Q=P[bin_]; c=Q.mean(0); _,_,Vt=np.linalg.svd(Q-c,full_matrices=False)
    n=Vt[2]; return n,-n@c,bin_


def _fold(x,lo,hi):
    if hi<=lo: return np.full_like(x,(lo+hi)/2)
    p=hi-lo; y=(x-lo)%(2*p); y=np.where(y>p,2*p-y,y); return lo+y


def complete_plane(n,d,pts,cam,poses,images,up,mode='ground',dilate=3.0,
                   clips=(),max_ext=8.0,height_margin=1.2,down_ext=4.0,target_res=210):
    vax=up-(up@n)*n
    if np.linalg.norm(vax)<1e-6: vax=np.array([0,1,0.])-(np.array([0,1,0.])@n)*n
    vax/=np.linalg.norm(vax); uax=np.cross(n,vax); uax/=np.linalg.norm(uax)
    c0=pts.mean(0); uu=(pts-c0)@uax; vv=(pts-c0)@vax
    umin,umax,vmin,vmax=uu.min(),uu.max(),vv.min(),vv.max()
    if mode=='ground':
        eu_lo,eu_hi,ev_lo,ev_hi=umin-dilate,umax+dilate,vmin-dilate,vmax+dilate
    else:
        eu_lo,eu_hi,ev_lo,ev_hi=umin-max_ext,umax+max_ext,vmin-down_ext,vmax+height_margin
    span=max(eu_hi-eu_lo,ev_hi-ev_lo); step=max(span/target_res,0.03)
    us=np.arange(eu_lo,eu_hi+step,step); vs=np.arange(ev_lo,ev_hi+step,step)
    GU,GV=len(us),len(vs); UU,VV=np.meshgrid(us,vs); gu,gv=UU.ravel(),VV.ravel()
    world=c0+gu[:,None]*uax+gv[:,None]*vax; N=len(world)
    okt=cKDTree(np.stack([uu,vv],1)); dd,_=okt.query(np.stack([gu,gv],1))

    if mode=='ground':
        keep=dd<dilate
    else:                                    # WALL: extend until ground/other-wall intersections
        keep=np.abs(gu-(umin+umax)/2) <= (umax-umin)/2+max_ext
        for (cn,cd) in clips:
            val=world@cn+cd; ref=np.mean(pts@cn+cd)
            keep &= (val*np.sign(ref) >= -0.12)   # keep observed side, meet at the intersection line

    col=np.zeros((N,3),np.uint8); score=np.full(N,-1.0); seen=np.zeros(N,bool)
    for nm,(R,t) in poses.items():
        ip=os.path.join(images,nm)
        if not os.path.exists(ip): continue
        Ccam=-R.T@t; u,v,z=project(world,R,t,cam)
        vis=keep&(z>1e-3)&(u>=0)&(u<cam["W"])&(v>=0)&(v<cam["H"])
        if not vis.any(): continue
        ray=world-Ccam; rn=np.linalg.norm(ray,axis=1,keepdims=True); rd=ray/np.where(rn>0,rn,1)
        sc=np.abs(rd@n)/(1+0.05*z); upd=vis&(sc>score)
        if not upd.any(): continue
        img=np.asarray(Image.open(ip).convert("RGB"))
        col[upd]=img[np.clip(v[upd].astype(int),0,cam["H"]-1),np.clip(u[upd].astype(int),0,cam["W"]-1)]
        score[upd]=sc[upd]; seen[upd]=True

    need=keep&~seen; have=keep&seen
    if need.any() and have.any():
        sgu,sgv=gu[have],gv[have]; skt=cKDTree(np.stack([sgu,sgv],1))
        fu=_fold(gu[need],sgu.min(),sgu.max()); fv=_fold(gv[need],sgv.min(),sgv.max())
        _,nn=skt.query(np.stack([fu,fv],1)); col[need]=col[have][nn]

    idxmap=-np.ones(N,int); idxmap[keep]=np.arange(int(keep.sum())); faces=[]
    for i in range(GV-1):
        for j in range(GU-1):
            a=i*GU+j; b=a+1; c=a+GU; e=c+1
            if keep[a] and keep[b] and keep[c]: faces.append((idxmap[a],idxmap[b],idxmap[c]))
            if keep[b] and keep[e] and keep[c]: faces.append((idxmap[b],idxmap[e],idxmap[c]))
    return dict(verts=world[keep],col=col[keep],faces=np.array(faces),seen=int(seen.sum()),
                nkeep=int(keep.sum()),uax=uax,vax=vax,n=n,step=step,dd=dd[keep])


def label(xyz,cam,poses,segs):
    gv=np.zeros(len(xyz),np.int32); wv=np.zeros(len(xyz),np.int32); seen=np.zeros(len(xyz),np.int32)
    for stem,sp in segs.items():
        nm=stem+".jpg"
        if nm not in poses: continue
        R,t=poses[nm]; u,v,z=project(xyz,R,t,cam)
        vis=(z>0)&(u>=0)&(u<cam["W"])&(v>=0)&(v<cam["H"]); idx=np.where(vis)[0]
        c=np.asarray(Image.open(sp))[v[vis].astype(int),u[vis].astype(int)]
        seen[vis]+=1; gv[idx[np.isin(c,list(GROUND))]]+=1; wv[idx[np.isin(c,list(WALL))]]+=1
    return ((seen>=2)&(gv>=0.5*np.maximum(seen,1)), (seen>=2)&(wv>=0.5*np.maximum(seen,1)))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dense",default="colmap_hi/dense/fused.ply")
    ap.add_argument("--model-dir",default="colmap_hi/dense/sparse")
    ap.add_argument("--seg",default="ai/seg_hi"); ap.add_argument("--images",default="colmap_hi/dense/images")
    ap.add_argument("--out",default="ai/complete"); ap.add_argument("--subsample",type=int,default=600000)
    ap.add_argument("--ground-dilate",type=float,default=3.0); ap.add_argument("--wall-ext",type=float,default=8.0)
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)

    xyz,rgb=read_ply(a.dense)
    if len(xyz)>a.subsample:
        idx=np.linspace(0,len(xyz)-1,a.subsample).astype(int); xyz,rgb=xyz[idx],rgb[idx]
    cam,poses=load_model(a.model_dir)
    segs={os.path.basename(p).replace("_classes.png",""):p for p in glob.glob(os.path.join(a.seg,"*_classes.png"))}
    ground,walls=label(xyz,cam,poses,segs)
    print(f"  cloud {len(xyz)} | ground {ground.sum()} wall {walls.sum()} | frames {len(segs)}")

    ng,dg,ig=ransac_plane(xyz[ground],0.05); up=ng if ng[1]>0 else -ng

    # fit ALL wall planes first (needed as mutual clip planes)
    rem=xyz[walls].copy(); wplanes=[]
    for k in range(4):
        if len(rem)<3000: break
        n,d,inl=ransac_plane(rem,0.08)
        if inl.sum()>3500 and abs(n@up)<0.35:
            wplanes.append((n,d,rem[inl].copy()))
            print(f"    wall plane {len(wplanes)}: {inl.sum()} pts (verticality {1-abs(n@up):.2f})")
        rem=rem[~inl]

    gauss=[]
    # ground (dilation)
    g=complete_plane(ng,dg,xyz[ground][ig],cam,poses,a.images,up,mode='ground',dilate=a.ground_dilate)
    write_ply(f"{a.out}/ext_ground.ply",g["verts"],g["col"],g["faces"])
    ext=g["dd"]>0.4; gauss.append(surface_gaussians(g["verts"][ext],g["col"][ext],g["uax"],g["vax"],g["n"],g["step"]))
    print(f"  ground: {g['nkeep']} verts, {len(g['faces'])} faces, {ext.sum()} extension gaussians")

    # walls: each extended until it meets the ground or another wall
    V=[];C=[];F=[];off=0
    for i,(n,d,wp) in enumerate(wplanes):
        clips=[(ng,dg)]+[(wplanes[j][0],wplanes[j][1]) for j in range(len(wplanes)) if j!=i]
        w=complete_plane(n,d,wp,cam,poses,a.images,up,mode='wall',clips=clips,max_ext=a.wall_ext)
        V.append(w["verts"]);C.append(w["col"]);F.append(w["faces"]+off);off+=len(w["verts"])
        ext=w["dd"]>0.4; gauss.append(surface_gaussians(w["verts"][ext],w["col"][ext],w["uax"],w["vax"],w["n"],w["step"]))
        print(f"    wall {i+1}: {w['nkeep']} verts, {ext.sum()} extension gaussians (clipped to {len(clips)} planes)")
    if V:
        write_ply(f"{a.out}/ext_walls.ply",np.vstack(V),np.vstack(C),np.vstack(F))

    allg=np.vstack(gauss) if gauss else np.zeros((0,59),np.float32)
    write_gaussian_ply(f"{a.out}/completion_gaussians.ply",allg)
    print(f"  → completion_gaussians.ply: {len(allg)} splats (extension only)")


if __name__=="__main__":
    main()

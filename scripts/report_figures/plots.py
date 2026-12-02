import numpy as np, sys, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
S=sys.argv[1]; O="reports/reporte_latex/figures/"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.3})
h=np.load(S+"/hgb.npz"); d=np.load(S+"/dl.npz"); stems=list(h["stems"])
img=h["img"]; gt=h["gt"].astype(bool)
sc={"HGB":h["score"],"U-Net":d["unet"],"YOLO11-seg (fine-tune)":d["yolo"]}
COL={"HGB":"#2a6fb0","U-Net":"#3a9a5b","YOLO11-seg (fine-tune)":"#d9822b"}
thr_default={"HGB":float(h["thr"]),"U-Net":0.5,"YOLO11-seg (fine-tune)":None}

# ---- barrido de umbral sobre las 30 imágenes
grid=np.linspace(0,1,501)
res={}
for k,s in sc.items():
    pos=np.histogram(s[gt],bins=grid)[0][::-1].cumsum()[::-1]; neg=np.histogram(s[~gt],bins=grid)[0][::-1].cumsum()[::-1]
    tp,fp=pos.astype(float),neg.astype(float); P=gt.sum(); prec=tp/np.maximum(tp+fp,1); rec=tp/P; dice=2*tp/np.maximum(tp+fp+P,1)
    # AP (regla del rectángulo)
    r=np.r_[rec,0]; ap=float(np.sum((r[:-1]-r[1:])*prec)); res[k]=dict(prec=prec,rec=rec,dice=dice,ap=ap)
    i=dice.argmax(); print(k,"AP",round(ap,3),"bestDice",round(dice[i],3),"thr",grid[i],"P",round(prec[i],3),"R",round(rec[i],3))
    t=thr_default[k]
    if t is not None:
        j=int(np.searchsorted(grid,t)); print("  @",round(t,3),"dice",round(dice[j],3),"P",round(prec[j],3),"R",round(rec[j],3))
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
for k in sc:
    ax[0].plot(res[k]["rec"],res[k]["prec"],color=COL[k],label=f"{k} (AP={res[k]['ap']:.2f})")
    ax[1].plot(grid[:-1],res[k]["dice"],color=COL[k],label=k)
ax[0].axhline(gt.mean(),color="k",ls=":",lw=1,label=f"azar = {gt.mean():.3f}"); ax[0].set_xlabel("recall"); ax[0].set_ylabel("precisión"); ax[0].set_title("Curvas precisión–recall"); ax[0].legend(frameon=False,fontsize=8.5); ax[0].set_ylim(0,1.02)
ax[1].set_xlabel("umbral sobre el mapa de probabilidad / confianza"); ax[1].set_ylabel("Dice de píxel"); ax[1].set_title("Dice según el umbral"); ax[1].legend(frameon=False,fontsize=8.5)
plt.tight_layout(); plt.savefig(O+"comparacion_curvas.png",dpi=170); plt.close()

# ---- imagen de ejemplo común
stem=sys.argv[2]; i=[n for n,s in enumerate(stems) if s.startswith(stem)][0]
im=img[i]; g=gt[i]
def overlay(pred):
    rgb=np.stack([im]*3,-1).astype(float)/255*.75
    tp=pred&g; fp=pred&~g; fn=~pred&g
    for m,c in [(tp,(.1,.75,.2)),(fp,(.9,.15,.15)),(fn,(.15,.45,.95))]: rgb[m]=c
    return rgb
def dsc(p): return 2*(p&g).sum()/max(p.sum()+g.sum(),1)
rows=[("HGB",float(h["thr"])),("U-Net",0.5),("YOLO11-seg (fine-tune)",0.25)]
fig,ax=plt.subplots(3,4,figsize=(15,9.6))
for r,(k,t) in enumerate(rows):
    s=sc[k][i]; p=s>=t
    ax[r,0].imshow(im,cmap="gray"); ax[r,0].set_title(f"{k}\nimagen original",fontsize=10)
    ax[r,1].imshow(g,cmap="gray"); ax[r,1].set_title("máscara real (etiqueta rasterizada)",fontsize=10)
    ax[r,2].imshow(s,cmap="magma",vmin=0,vmax=1); ax[r,2].set_title("mapa de probabilidad" if k!="YOLO11-seg (fine-tune)" else "puntaje YOLO (máscara × confianza)",fontsize=10)
    ax[r,3].imshow(overlay(p)); ax[r,3].set_title(f"umbral {t:.2f} · Dice {dsc(p):.2f}\nverde TP · rojo FP · azul FN",fontsize=10)
    for a in ax[r]: a.axis("off")
plt.tight_layout(); plt.savefig(O+"ejemplo_tres_modelos.png",dpi=130); plt.close()

# ---- umbrales sobre la misma imagen
ths={"HGB":[0.5,0.8,0.9,0.97],"U-Net":[0.3,0.5,0.7,0.9]}
fig,ax=plt.subplots(2,5,figsize=(16,6.4))
for r,(k,tl) in enumerate(ths.items()):
    ax[r,0].imshow(sc[k][i],cmap="magma",vmin=0,vmax=1); ax[r,0].set_title(f"{k}: probabilidad",fontsize=10)
    for c,t in enumerate(tl):
        p=sc[k][i]>=t; ax[r,c+1].imshow(overlay(p)); ax[r,c+1].set_title(f"umbral {t:.2f} · Dice {dsc(p):.2f}\nprec {(p&g).sum()/max(p.sum(),1):.2f} · rec {(p&g).sum()/g.sum():.2f}",fontsize=9.5)
    for a in ax[r]: a.axis("off")
plt.tight_layout(); plt.savefig(O+"umbrales_misma_imagen.png",dpi=130); plt.close()
print("ejemplo:",stems[i],"gt%",round(g.mean()*100,2))

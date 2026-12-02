import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.3})
O="reports/reporte_latex/figures/"
B,G,R,K="#2a6fb0","#d9822b","#3a9a5b","#888888"
h=pd.read_csv("Unet_resnet34/historial.csv")
fig,ax=plt.subplots(1,2,figsize=(10,3.4))
ax[0].plot(h.epoch,h.loss,color=B); ax[0].set_xlabel("época"); ax[0].set_ylabel("pérdida de entrenamiento (BCE + Dice)"); ax[0].set_title("Pérdida")
ax[1].plot(h.epoch,h.val_ap,color=B,label="PR-AUC (validación)"); ax[1].plot(h.epoch,h.val_dice05,color=G,label="Dice @0.5 (validación)")
ax[1].axvline(14,color=K,ls="--",lw=1); ax[1].text(14.4,0.31,"mejor época (14)",color=K,fontsize=9)
ax[1].set_xlabel("época"); ax[1].set_title("Validación"); ax[1].legend(frameon=False,loc="lower right")
plt.tight_layout(); plt.savefig(O+"unet_historial.png",dpi=170); plt.close()

c=pd.read_csv("Unet_resnet34/curva_pr.csv")
fig,ax=plt.subplots(figsize=(4.8,3.6)); ax.plot(c.recall,c.precision,color=B,label="U-Net ResNet34 (AP=0.523)")
ax.axhline(0.0247,color="k",ls=":",lw=1,label="azar = 0.025"); ax.set_xlabel("recall"); ax.set_ylabel("precisión"); ax.set_ylim(0,1.02); ax.set_title("Curva PR de U-Net (validación)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(O+"unet_pr.png",dpi=170); plt.close()

names=["Clásica\n(Sato)","HGB","U-Net\numbral 0.5","U-Net\numbral F1"]
dice=[.1535,.2832,.5104,.5474]; iou=[.0831,.1650,.3427,.3769]; pr=[.1008,.3084,.3941,.5171]; rc=[.3222,.2618,.7243,.5816]
fig,ax=plt.subplots(figsize=(8.5,3.6)); x=np.arange(4); w=.2
for i,(v,l,col) in enumerate([(dice,"Dice",B),(iou,"IoU",G),(pr,"Precisión",R),(rc,"Recall",K)]):
    b=ax.bar(x+(i-1.5)*w,v,w,label=l,color=col)
    for r,val in zip(b,v): ax.text(r.get_x()+w/2,val+.01,f"{val:.2f}",ha="center",fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0,.85); ax.set_title("Métricas de píxel de la clase miotubo en validación"); ax.legend(frameon=False,ncol=4,loc="upper left")
plt.tight_layout(); plt.savefig(O+"comparacion_pixel.png",dpi=170); plt.close()

fig,ax=plt.subplots(figsize=(4.8,3.6))
u=pd.read_csv("Unet_resnet34/por_imagen_umbral_0.5.csv").Dice
hh=pd.read_csv("reports/metricas_por_imagen_val.csv"); a=hh[hh.modelo=="A_clasica"].Dice; b=hh[hh.modelo=="B_pixeles"].Dice
bp=ax.boxplot([a,b,u],tick_labels=["Clásica","HGB","U-Net 0.5"],patch_artist=True,medianprops=dict(color="k"))
for p,col in zip(bp["boxes"],[G,B,R]): p.set_facecolor(col); p.set_alpha(.6)
ax.set_ylabel("Dice por imagen"); ax.set_title("Dispersión por imagen (30 imágenes)")
plt.tight_layout(); plt.savefig(O+"dice_por_imagen.png",dpi=170); plt.close()

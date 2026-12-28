import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, koreanize_matplotlib
C1,C2,T2="#257de0","#f47230","#666666"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":13,"axes.titleweight":"bold","axes.unicode_minus":False})
deg=np.arange(0,360,3); th=np.deg2rad(deg); cmap="twilight"
P={"A (1°)":1,"B (359°)":359}; Q={"C (60°)":60,"D (300°)":300}
fig,ax=plt.subplots(1,4,figsize=(22,5.8),gridspec_kw=dict(width_ratios=[1,1.4,1.4,1]))

def mark(a,x,y,lab,c,dx=0,dy=0):
    a.plot(x,y,"o",ms=13,color=c,mec="white",mew=2,zorder=5); a.annotate(lab,(x,y),(x+dx,y+dy),fontsize=11,fontweight="bold",color="#191919",zorder=6)

# 1 intrinsic: circle
a=ax[0]; a.scatter(np.cos(th),np.sin(th),c=deg,cmap=cmap,s=35,zorder=3)
for (l,d),off in zip(P.items(),[(0.12,0.08),(0.12,-0.2)]): r=np.deg2rad(d); mark(a,np.cos(r),np.sin(r),l,C2,*off)
for (l,d),off in zip(Q.items(),[(0.05,0.12),(0.05,-0.22)]): r=np.deg2rad(d); mark(a,np.cos(r),np.sin(r),l,C1,*off)
a.set_aspect("equal"); a.set_xlim(-1.4,1.7); a.set_ylim(-1.4,1.4); a.axis("off")
a.set_title("① 진짜 구조: 원 (내재 차원 1)\n색 = 회전 각도")

# 2 cut 1D
a=ax[1]; a.scatter(deg,np.zeros_like(deg),c=deg,cmap=cmap,s=35)
mark(a,1,0,"A (1°)",C2,-8,0.25); mark(a,359,0,"B (359°)",C2,-50,0.25)
a.annotate("",(355,-0.32),(5,-0.32),arrowprops=dict(arrowstyle="<->",color=C2,lw=2)); a.text(180,-0.5,"실제로는 2° 차이인데 358만큼 떨어짐",ha="center",color="#191919",fontsize=11)
a.set_ylim(-0.8,0.8); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("잠재 좌표 z (1차원)")
a.set_title("② 1차원 잠재 공간 (끊어서 펴기)\n문제: 이웃이 양 끝으로 찢어짐")

# 3 project 1D (x only)
a=ax[2]; a.scatter(np.cos(th),np.zeros_like(th)+0.02*np.sin(th)*0,c=deg,cmap=cmap,s=35)
x=np.cos(np.deg2rad(60)); mark(a,x,0,"C (60°)",C1,-0.15,0.25); mark(a,x,0,"",C1); a.text(x-0.15,-0.33,"D (300°)",fontsize=11,fontweight="bold")
a.annotate("C와 D가 같은 점으로 겹침\n(실제로는 120° 차이)",(x,0),(-0.6,0.45),arrowprops=dict(arrowstyle="->",color=T2),fontsize=11)
a.set_ylim(-0.8,0.8); a.set_xlim(-1.15,1.15); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("잠재 좌표 z = cos θ (1차원)")
a.set_title("③ 1차원 잠재 공간 (눌러서 펴기)\n문제: 다른 점이 한 점으로 뭉개짐")

# 4 2D latent
a=ax[3]; a.scatter(np.cos(th),np.sin(th),c=deg,cmap=cmap,s=35,zorder=3)
for (l,d),off in zip(P.items(),[(0.12,0.08),(0.12,-0.2)]): r=np.deg2rad(d); mark(a,np.cos(r),np.sin(r),l,C2,*off)
for (l,d),off in zip(Q.items(),[(0.05,0.12),(0.05,-0.22)]): r=np.deg2rad(d); mark(a,np.cos(r),np.sin(r),l,C1,*off)
a.set_aspect("equal"); a.set_xlim(-1.4,1.7); a.set_ylim(-1.4,1.4); a.set_xlabel("$z_1$ = cos θ"); a.set_ylabel("$z_2$ = sin θ"); a.grid(color="#e6e6e6")
a.set_title("④ 2차원 잠재 공간 (cos θ, sin θ)\n이웃 유지 + 겹침 없음")
fig.tight_layout(); fig.savefig("/tmp/claude-0/s/593979874205/scratchpad/log_figs/circle_latent.png",dpi=200)

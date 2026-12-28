import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, koreanize_matplotlib
from matplotlib.patches import Ellipse
C1,C2,T2,G="#257de0","#f47230","#666666","#b5b5b5"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#ececec","axes.titlesize":13,"axes.titleweight":"bold","axes.unicode_minus":False})
M=np.array([55,60,65,70,75,80,85,90.]); S=np.array([62,55,72,64,74,82,80,91.]); names=list("ABCDEFGH")
X=np.c_[M,S]; mu=X.mean(0); C=np.cov(X.T,bias=True)
w,v=np.linalg.eigh(C); l1,l2=w[1],w[0]; v1=v[:,1]*np.sign(v[0,1]); v2=v[:,0]*np.sign(v[0,0])
fig,ax=plt.subplots(2,2,figsize=(16,14)); ax=ax.ravel()

# 1 data + eigenvectors
a=ax[0]; a.scatter(M,S,s=90,color="#555",zorder=3)
for n,x,y in zip(names,M,S): a.annotate(n,(x,y),(x+0.9,y-2.6),fontsize=11)
ang=np.degrees(np.arctan2(v1[1],v1[0]))
a.add_patch(Ellipse(mu,4*np.sqrt(l1),4*np.sqrt(l2),angle=ang,fill=False,ec=G,ls="--",lw=1.5))
for vec,l,c,lab in [(v1,l1,C1,f"고유벡터 1 ({v1[0]:.2f}, {v1[1]:.2f})\n고유값 λ₁ = {l1:.0f}"),(v2,l2,C2,f"고유벡터 2 ({v2[0]:.2f}, {v2[1]:.2f})\n고유값 λ₂ = {l2:.0f}")]:
    e=mu+vec*2*np.sqrt(l); a.annotate("",e,mu,arrowprops=dict(arrowstyle="-|>",color=c,lw=3,mutation_scale=22))
a.text(88,99,f"고유벡터 1 = ({v1[0]:.2f}, {v1[1]:.2f})\n$\\lambda_1$ = {l1:.0f}  → '종합 이과 실력'",color=C1,fontsize=11,fontweight="bold",ha="right")
a.text(82,52,f"고유벡터 2 = ({v2[0]:.2f}, {v2[1]:.2f})\n$\\lambda_2$ = {l2:.0f}  → '수학 쪽 성향'",color=C2,fontsize=11,fontweight="bold")
a.plot(*mu,"x",color="#191919",ms=10,mew=2); a.annotate("평균 (72.5, 72.5)",mu,(mu[0]-2,mu[1]-8),fontsize=10,color=T2)
a.set_xlim(45,100); a.set_ylim(45,102); a.set_aspect("equal"); a.set_xlabel("수학 점수"); a.set_ylabel("과학 점수")
a.set_title("① 데이터와 고유벡터: 화살표 길이 ∝ √고유값")

# 2 C acting on directions
a=ax[1]
for d in range(0,180,15):
    t=np.deg2rad(d); u=np.array([np.cos(t),np.sin(t)]); cu=C@u/l1
    is_e=abs(d-round(ang))<8 or abs(d-round(ang+90))<8
    if is_e: continue
    a.annotate("",u,(0,0),arrowprops=dict(arrowstyle="-|>",color=G,lw=1.2)); a.annotate("",cu,(0,0),arrowprops=dict(arrowstyle="-|>",color="#888",lw=1.2,ls="--"))
u=np.array([1,0.]); cu=C@u/l1
a.annotate("",u,(0,0),arrowprops=dict(arrowstyle="-|>",color="#191919",lw=2.2)); a.annotate("",cu,(0,0),arrowprops=dict(arrowstyle="-|>",color="#191919",lw=2.2,ls="--"))
a.text(1.02,-0.08,"u = (1, 0)",fontsize=10); a.text(cu[0]+0.03,cu[1]+0.02,"Cu: 방향이 0° → 41°로 꺾임",fontsize=10)
for vec,l,c,lab in [(v1,l1,C1,"고유벡터 1: Cv = 242·v\n방향 그대로, 길이만 늘어남"),(-v2,l2,C2,"")]:
    a.annotate("",C@vec/l1,(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=4,alpha=0.45,mutation_scale=22))
    a.annotate("",vec,(0,0),arrowprops=dict(arrowstyle="-|>",color=c,lw=2.2))
a.text(0.12,1.0,"고유벡터 1: Cv = 242·v\n방향 그대로, 길이만 늘어남",color=C1,fontsize=11,fontweight="bold")
a.text(-1.15,0.82,"고유벡터 2: Cv = 12·v\n방향 그대로, 거의 안 늘어남",color=C2,fontsize=11,fontweight="bold")
a.text(-1.15,-0.22,"실선 = 원래 방향 u (길이 1)\n점선 = 행렬을 곱한 Cu (÷242로 축소해 그림)",fontsize=10,color=T2)
a.set_xlim(-1.2,1.25); a.set_ylim(-0.35,1.25); a.set_aspect("equal"); a.set_title("② 공분산 행렬 C를 곱하면: 대부분은 방향이 꺾이고,\n고유벡터만 방향이 유지된다")

# 3 variance vs angle
a=ax[2]; th=np.linspace(0,180,721); var=[np.array([np.cos(np.deg2rad(t)),np.sin(np.deg2rad(t))])@C@np.array([np.cos(np.deg2rad(t)),np.sin(np.deg2rad(t))]) for t in th]
a.plot(th,var,"#191919",lw=2)
a.plot(ang,l1,"o",ms=12,color=C1,mec="white",mew=2); a.annotate(f"최대 = $\\lambda_1$ = {l1:.0f}\n(고유벡터 1 방향, {ang:.0f}°)",(ang,l1),(ang+12,l1-10),fontsize=11,color="#191919")
a.plot(ang+90,l2,"o",ms=12,color=C2,mec="white",mew=2); a.annotate(f"최소 = $\\lambda_2$ = {l2:.0f}\n(고유벡터 2 방향, {ang+90:.0f}°)",(ang+90,l2),(50,20),fontsize=11,color="#191919")
for t,lab in [(0,"수학 축(0°): 131"),(90,"과학 축(90°): 123")]:
    vv=np.array([np.cos(np.deg2rad(t)),np.sin(np.deg2rad(t))])@C@np.array([np.cos(np.deg2rad(t)),np.sin(np.deg2rad(t))]); a.plot(t,vv,"o",ms=8,color="#888"); a.annotate(lab,(t,vv),(t+3,vv+12),fontsize=10,color=T2)
a.set_xlabel("투영 방향 각도 (°)"); a.set_ylabel("그 방향으로 투영했을 때의 분산"); a.set_xticks(range(0,181,30)); a.set_ylim(0,280)
a.set_title("③ 어느 방향으로 재느냐에 따라 분산이 달라진다\n고유값 = 분산의 최댓값과 최솟값")

# 4 new coordinates
a=ax[3]; Z=(X-mu)@np.c_[v1,v2]
a.axhline(0,color=C1,lw=1.5,alpha=0.6); a.axvline(0,color=C2,lw=1.5,alpha=0.6)
a.scatter(Z[:,0],Z[:,1],s=90,color="#555",zorder=3)
for n,(p,q) in zip(names,Z): a.annotate(f"{n} ({p:.1f}, {q:.1f})",(p,q),(p+0.8,q+0.9),fontsize=10)
a.set_xlim(-30,32); a.set_ylim(-30,30); a.set_aspect("equal")
a.set_xlabel(f"주성분 1 점수 = 종합 이과 실력  (분산 {l1:.0f}, {l1/(l1+l2):.1%})"); a.set_ylabel(f"주성분 2 점수 = 수학 쪽 성향  (분산 {l2:.0f}, {l2/(l1+l2):.1%})")
a.text(-28,-27,"오른쪽일수록 두 과목 모두 잘함\n위쪽일수록 과학보다 수학을 상대적으로 잘함",fontsize=10,color=T2)
a.set_title("④ 고유벡터를 새 좌표축으로: 가로축 하나로 95% 설명")
fig.tight_layout(pad=2); fig.savefig("/tmp/claude-0/s/593979874205/scratchpad/log_figs/eigen_students.png",dpi=180)
print(C@v1, l1*v1, C@v2, l2*v2, ang)

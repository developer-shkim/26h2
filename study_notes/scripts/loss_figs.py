import numpy as np, matplotlib
matplotlib.use("Agg")
import koreanize_matplotlib
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_regression
from sklearn.mixture import GaussianMixture
from scipy.stats import norm

C1,C2,C3="#257de0","#f47230","#00b894"; TX,TX2,GR="#191919","#666666","#e6e6e6"
plt.rcParams.update({"axes.edgecolor":"#bbbbbb","axes.labelcolor":TX,"xtick.color":TX2,"ytick.color":TX2,
  "axes.grid":True,"grid.color":GR,"grid.linewidth":0.8,"axes.spines.top":False,"axes.spines.right":False,
  "font.size":11,"axes.titlesize":12.5,"axes.titleweight":"bold","axes.titlelocation":"left","lines.linewidth":2,
  "axes.axisbelow":True,"axes.unicode_minus":False})
OUT="loss_figs/"
def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT+name,dpi=200,facecolor="white"); plt.close(fig)

# 1 MSE
x=np.arange(1,6); y=np.array([3,5,4,8,10.]); pa=2*x; pb=x+2
fig,ax=plt.subplots(1,3,figsize=(15,4.6))
for a,p,c,t,f in [(ax[0],pa,C1,"모델 A: $\\hat{y}$ = 2x",lambda v:2*v),(ax[1],pb,C2,"모델 B: $\\hat{y}$ = x + 2",lambda v:v+2)]:
    xx=np.linspace(0.5,5.5,50); a.plot(xx,f(xx),color=c)
    for xi,yi,pi in zip(x,y,p):
        a.plot([xi,xi],[yi,pi],color=TX2,lw=1.2,ls=(0,(3,2)))
        a.annotate(f"{(yi-pi):+.0f}",(xi+0.08,(yi+pi)/2),color=TX2,fontsize=10,va="center")
    a.scatter(x,y,s=60,color=TX,zorder=3,edgecolor="white",linewidth=1.5)
    mse=((y-p)**2).mean()
    a.set_title(f"{t}   MSE = {mse:.1f}"); a.set_xlabel("x (광고비, 백만원)"); a.set_ylabel("y (매출, 백만원)"); a.set_ylim(0,12)
d=np.array([10,10,10,50,50,50.]); cs=np.linspace(0,60,300)
ax[2].plot(cs,[((d-c)**2).mean() for c in cs],color=C3)
ax[2].scatter([30],[400],s=70,color=C3,edgecolor="white",linewidth=1.5,zorder=3)
ax[2].annotate("최소점 c = 30 (평균)\nMSE = 400\n→ 30 근처 고객은 0명",(30,400),xytext=(33,1150),color=TX,fontsize=10,
               arrowprops=dict(arrowstyle="-",color=TX2,lw=1))
for v in [10,50]: ax[2].axvline(v,color=TX2,lw=1,ls=(0,(2,2)))
ax[2].text(10,1950,"실제 고객 3명",ha="center",color=TX2,fontsize=9.5); ax[2].text(50,1950,"실제 고객 3명",ha="center",color=TX2,fontsize=9.5)
ax[2].set_ylim(0,2100)
ax[2].set_title("상수 하나로 예측할 때 MSE (구매액 10×3명, 50×3명)"); ax[2].set_xlabel("예측값 c (만원)"); ax[2].set_ylabel("MSE")
save(fig,"1_mse.png")

# 2 CE
A=np.array([0.9,0.8,0.6,0.3]); B=np.array([0.55,0.5,0.45,0.02])
fig,ax=plt.subplots(1,2,figsize=(13,4.8),gridspec_kw={"width_ratios":[1.5,1]})
pp=np.linspace(0.005,1,400); ax[0].plot(pp,-np.log(pp),color="#9a9a9a",lw=2)
ax[0].text(0.07,4.9,"CE = -ln(정답에 준 확률)",color=TX2,fontsize=10)
ax[0].scatter(A,-np.log(A),s=80,color=C1,edgecolor="white",linewidth=1.5,zorder=3,label="모델 A")
ax[0].scatter(B,-np.log(B),s=80,color=C2,edgecolor="white",linewidth=1.5,zorder=3,marker="D",label="모델 B")
ax[0].annotate("모델 B 고객4: 정답에 2%만 줌\n(자신 있게 틀림) → 3.91",(0.02,3.912),xytext=(0.18,3.6),fontsize=10,color=TX,arrowprops=dict(arrowstyle="-",color=TX2,lw=1))
ax[0].annotate("모델 A 고객1: 0.9 → 0.11",(0.9,0.105),xytext=(0.6,1.4),fontsize=10,color=TX,arrowprops=dict(arrowstyle="-",color=TX2,lw=1))
ax[0].set_xlabel("정답 클래스에 준 예측 확률"); ax[0].set_ylabel("Cross-Entropy (nat)"); ax[0].set_ylim(0,5.5)
ax[0].set_title("샘플 하나의 CE: 확률이 작을수록 벌점이 급격히 커짐"); ax[0].legend(frameon=False,loc="upper right")
names=["모델 A","모델 B"]; acc=[75,75]; ce=[(-np.log(A)).mean(),(-np.log(B)).mean()]
bars=ax[1].bar(names,ce,color=[C1,C2],width=0.5)
for b,v,a_ in zip(bars,ce,acc): ax[1].text(b.get_x()+b.get_width()/2,v+0.04,f"평균 CE {v:.2f}\n정확도 {a_}%",ha="center",va="bottom",color=TX,fontsize=10.5)
ax[1].set_ylim(0,1.95); ax[1].set_ylabel("평균 Cross-Entropy"); ax[1].set_title("정확도는 같아도 CE는 3배 차이"); ax[1].grid(axis="x",visible=False)
save(fig,"2_ce.png")

# 3 KL
P=np.array([.5,.3,.2]); Q1=np.array([.45,.35,.2]); Q2=np.array([.15,.25,.6]); cats=["할인형","프리미엄형","이벤트형"]
fig,ax=plt.subplots(1,2,figsize=(13,4.6))
w=0.26; idx=np.arange(3)
for i,(v,c,l) in enumerate([(P,C1,"P: 지난달 (기준)"),(Q1,C3,"Q1: 이번달 A지역"),(Q2,C2,"Q2: 이번달 B지역")]):
    bs=ax[0].bar(idx+(i-1)*(w+0.02),v,w,color=c,label=l)
    for b,val in zip(bs,v): ax[0].text(b.get_x()+w/2,val+0.01,f"{val:.2f}",ha="center",fontsize=9,color=TX)
ax[0].set_xticks(idx,cats); ax[0].set_ylabel("고객 비율"); ax[0].set_ylim(0,0.72); ax[0].legend(frameon=False,loc="upper left")
k1=(P*np.log(P/Q1)).sum(); k2=(P*np.log(P/Q2)).sum()
ax[0].set_title(f"고객 유형 분포: KL(P‖Q1) = {k1:.3f},  KL(P‖Q2) = {k2:.3f}"); ax[0].grid(axis="x",visible=False)
contrib=P*np.log(P/Q2)
bs=ax[1].bar(cats,contrib,color=C2,width=0.5)
for b,v in zip(bs,contrib): ax[1].text(b.get_x()+b.get_width()/2,v+(0.02 if v>=0 else -0.02),f"{v:+.3f}",ha="center",va="bottom" if v>=0 else "top",color=TX,fontsize=10.5)
ax[1].axhline(0,color=TX2,lw=1); ax[1].set_ylim(-0.32,0.72)
ax[1].set_title(f"KL(P‖Q2)의 항별 기여  p·ln(p/q)   합계 = {k2:.3f}"); ax[1].set_ylabel("기여도 (nat)"); ax[1].grid(axis="x",visible=False)
save(fig,"3_kl.png")
print("KL",k1,k2,(Q2*np.log(Q2/P)).sum(),contrib)

# 4 MI
rng=np.random.default_rng(0); n=500; xs=rng.uniform(-2,2,n)
sets=[("선형: y = x + 잡음",xs+rng.normal(0,0.4,n)),("곡선: y = x² + 잡음",xs**2+rng.normal(0,0.4,n)),("무관: y = 잡음",rng.normal(0,1.2,n))]
fig,ax=plt.subplots(1,3,figsize=(15,4.4))
for a,(t,yy) in zip(ax,sets):
    r=np.corrcoef(xs,yy)[0,1]; mi=mutual_info_regression(xs.reshape(-1,1),yy,random_state=0)[0]
    a.scatter(xs,yy,s=14,color=C1,alpha=0.55,edgecolor="none")
    a.set_title(t); a.set_xlabel("x"); a.set_ylabel("y")
    a.text(0.03,0.97,f"상관계수 ρ = {r:+.2f}\n상호정보량 MI ≈ {mi:.2f} nat",transform=a.transAxes,va="top",fontsize=10.5,color=TX,
           bbox=dict(boxstyle="round,pad=0.35",fc="white",ec="#cccccc"))
    print(t,r,mi)
fig.text(0.995,0.01,"시뮬레이션 데이터 (n=500, seed 0), MI는 k-NN 추정값",ha="right",fontsize=8.5,color=TX2)
save(fig,"4_mi.png")

# 5 Likelihood
fig,ax=plt.subplots(1,2,figsize=(13,4.6))
ps=np.linspace(0.01,0.99,400); ll=7*np.log(ps)+3*np.log(1-ps)
ax[0].plot(ps,ll,color=C1); ax[0].scatter([0.7],[7*np.log(.7)+3*np.log(.3)],s=70,color=C1,edgecolor="white",linewidth=1.5,zorder=3)
ax[0].scatter([0.5],[10*np.log(.5)],s=60,color="#9a9a9a",edgecolor="white",linewidth=1.5,zorder=3)
ax[0].annotate("p = 0.7에서 최대\nlog L = -6.11",(0.7,-6.11),xytext=(0.72,-12),fontsize=10,color=TX,arrowprops=dict(arrowstyle="-",color=TX2,lw=1))
ax[0].annotate("p = 0.5: log L = -6.93",(0.5,-6.93),xytext=(0.3,-14.5),fontsize=10,color=TX,arrowprops=dict(arrowstyle="-",color=TX2,lw=1))
ax[0].set_ylim(-25,-4); ax[0].set_xlabel("가정한 전환율 p"); ax[0].set_ylabel("log-likelihood")
ax[0].set_title("방문 10번 중 7번 구매: 어떤 p가 이 데이터를 가장 잘 설명하나")
rng=np.random.default_rng(1); dat=np.concatenate([rng.normal(10,3,100),rng.normal(50,5,100)]).reshape(-1,1)
g1=GaussianMixture(1,random_state=0).fit(dat); g2=GaussianMixture(2,random_state=0).fit(dat)
L1=g1.score(dat)*len(dat); L2=g2.score(dat)*len(dat)
ax[1].hist(dat.ravel(),bins=30,density=True,color="#d4d4d4",edgecolor="white")
gx=np.linspace(-10,75,500).reshape(-1,1)
ax[1].plot(gx,np.exp(g1.score_samples(gx)),color=C2,label=f"정규분포 1개   log L = {L1:.0f}")
ax[1].plot(gx,np.exp(g2.score_samples(gx)),color=C1,label=f"정규분포 2개 혼합   log L = {L2:.0f}")
ax[1].legend(frameon=False,loc="upper center"); ax[1].set_ylim(0,0.085)
ax[1].set_xlabel("월 구매액 (만원)"); ax[1].set_ylabel("밀도"); ax[1].set_title("같은 데이터, 두 모델: 혼합 모델의 likelihood가 훨씬 높음")
fig.text(0.995,0.01,"오른쪽: 시뮬레이션 데이터 (n=200, seed 1)",ha="right",fontsize=8.5,color=TX2)
save(fig,"5_likelihood.png")
print("LL",L1,L2,g1.bic(dat),g2.bic(dat),g1.means_.ravel(),np.sqrt(g1.covariances_.ravel()))

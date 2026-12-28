import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, koreanize_matplotlib
C1,C2,C3,C4="#257de0","#f47230","#00b894","#f2a600"; T2="#666666"
plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","axes.titlesize":13,"axes.titleweight":"bold","axes.unicode_minus":False})
fig,ax=plt.subplots(2,4,figsize=(21,9.5)); ax=ax.ravel()

# 1 basic shape
a=ax[0]; x=np.linspace(0.005,8,800)
for f,c,n in [(np.log2,C1,"$\log_2 x$ (밑 2)"),(np.log,C2,"ln x (밑 e)"),(np.log10,C3,"$\log_{10} x$ (밑 10)")]:
    a.plot(x,f(x),c,lw=2,label=n)
a.axvspan(-1,0,color="#dddddd"); a.text(-0.5,2.6,"x ≤ 0\n정의 안 됨",ha="center",color=T2,fontsize=9)
a.axhline(0,color="#999",lw=1); a.plot(1,0,"o",ms=9,color="#191919"); a.annotate("(1, 0): 모든 밑에서\nlog 1 = 0",(1,0),(2.6,-2.6),arrowprops=dict(arrowstyle="->",color=T2),fontsize=10)
a.annotate("x→0 이면 -∞",(0.08,-3.6),(1.0,-4.6),arrowprops=dict(arrowstyle="->",color=T2),fontsize=10)
a.set_xlim(-1,8); a.set_ylim(-5,3.5); a.set_title("① 기본 모양: 양수만, log 1 = 0"); a.set_xlabel("x"); a.legend(loc="lower right",fontsize=9)

# 2,3 likelihood argmax
p=np.linspace(0.001,0.999,999); L=p**7*(1-p)**3; lL=7*np.log(p)+3*np.log(1-p)
a=ax[1]; a.plot(p,L*1000,C1,lw=2); a.axvline(0.7,color=C2,ls="--",lw=1.5); a.text(0.05,L.max()*1000*0.8,"최댓값\np = 0.7",color="#191919",fontsize=10)
a.set_title("② 우도 L(p) = $p^7(1-p)^3$"); a.set_xlabel("p"); a.set_ylabel("L(p) × 1000")
a=ax[2]; a.plot(p,lL,C1,lw=2); a.axvline(0.7,color=C2,ls="--",lw=1.5); a.set_ylim(-25,0); a.text(0.25,-3,"최댓값 위치 그대로\np = 0.7",fontsize=10)
a.set_title("③ log L(p): 단조 증가라 꼭대기 위치 같음"); a.set_xlabel("p"); a.set_ylabel("log L(p)")

# 4 product -> sum
a=ax[3]; vals=[np.log(0.5),np.log(0.2),np.log(0.1)]; left=0
for v,c,n in zip(vals,[C1,C2,C3],["ln 0.5","ln 0.2","ln 0.1"]):
    a.barh(1,v,left=left,color=c,edgecolor="white",lw=2,height=0.5); a.text(left+v/2,1,f"{n}\n{v:.2f}",ha="center",va="center",color="white",fontsize=9,fontweight="bold"); left+=v
a.barh(0,np.log(0.01),color="#888",height=0.5); a.text(np.log(0.01)/2,0,"ln(0.5×0.2×0.1) = ln 0.01\n= -4.61",ha="center",va="center",color="white",fontsize=9,fontweight="bold")
a.set_yticks([0,1],["곱한 뒤 log","log의 합"]); a.set_xlim(-5,0.2); a.set_title("④ 곱셈 → 덧셈: log(abc) = log a + log b + log c"); a.set_xlabel("값"); a.grid(axis="y",visible=False)

# 5 compression
a=ax[4]; xs=[1,10,100,1000,10000,100000]; a.bar(range(6),np.log10(xs),color=C1,width=0.6)
for i,v in enumerate(xs): a.text(i,np.log10(v)+0.1,f"{np.log10(v):.0f}",ha="center",fontsize=10)
a.set_xticks(range(6),[f"{v:,}" for v in xs],fontsize=9); a.set_ylim(0,5.8); a.set_xlabel("x (10배씩 증가)"); a.set_ylabel("$\log_{10} x$")
a.set_title("⑤ 큰 값 압축: x가 10배 → log는 +1"); a.grid(axis="x",visible=False)

# 6 -log q
a=ax[5]; q=np.linspace(0.005,1,500); a.plot(q,-np.log(q),C2,lw=2)
for qq in [0.9,0.5,0.1,0.01]:
    a.plot(qq,-np.log(qq),"o",ms=8,color=C2,mec="white",mew=2); a.text(qq+0.03,-np.log(qq)+0.15,f"q={qq} → {-np.log(qq):.2f}",fontsize=9)
a.set_title("⑥ 0 근처에서 가파름: -ln q (Cross-Entropy)"); a.set_xlabel("정답 칸에 준 확률 q"); a.set_ylabel("벌점 -ln q"); a.set_ylim(0,5.6)

# 7,8 skewed data
rng=np.random.default_rng(0); rev=rng.lognormal(3,1,2000)
a=ax[6]; a.hist(rev,bins=60,color=C3,edgecolor="white"); a.set_title("⑦ 로그 변환 전: 매출 (시뮬레이션)"); a.set_xlabel("월 매출 (만원)"); a.set_ylabel("고객 수")
a.text(0.45,0.85,"오른쪽 꼬리가 긴 분포\n대부분 왼쪽에 몰림",transform=a.transAxes,fontsize=10)
a=ax[7]; a.hist(np.log10(rev),bins=40,color=C3,edgecolor="white"); a.set_title("⑧ 로그 변환 후: $\log_{10}$(매출)"); a.set_xlabel("$\log_{10}$(월 매출)"); a.set_ylabel("고객 수")
a.text(0.02,0.85,"좌우 대칭에 가까워짐",transform=a.transAxes,fontsize=10)
fig.tight_layout(); fig.savefig("/tmp/claude-0/s/593979874205/scratchpad/log_figs/log_features.png",dpi=200)

import numpy as np
from scipy.spatial.distance import pdist
rng=np.random.default_rng(0)
for d in [2,10,100,1000]:
    D=pdist(rng.random((300,d)))
    print(d, round(D.mean(),3), round(D.std(),3), round(D.std()/D.mean(),3), round(D.max()/D.min(),2), 'sqrt(d/6)=',round(np.sqrt(d/6),3))
x=np.array([10,8,13,9,11,14,6,4,12,7,5.]);
ys={'I':[8.04,6.95,7.58,8.81,8.33,9.96,7.24,4.26,10.84,4.82,5.68],'II':[9.14,8.14,8.74,8.77,9.26,8.10,6.13,3.10,9.13,7.26,4.74],'III':[7.46,6.77,12.74,7.11,7.81,8.84,6.08,5.39,8.15,6.42,5.73]}
for k,y in ys.items():
    y=np.array(y); print(k, x.mean(), x.var(ddof=1), round(y.mean(),2), round(y.var(ddof=1),3), round(np.corrcoef(x,y)[0,1],3), np.polyfit(x,y,1).round(2))
x4=np.array([8,8,8,8,8,8,8,19,8,8,8.]); y4=np.array([6.58,5.76,7.71,8.84,8.47,7.04,5.25,12.50,5.56,7.91,6.89])
print('IV',x4.mean(),x4.var(ddof=1),round(y4.mean(),2),round(y4.var(ddof=1),3),round(np.corrcoef(x4,y4)[0,1],3))
print('A',.8*.9+.2*.6,'B',.3*.95+.7*.65)
x=np.array([-2,-1,0,1,2.]); y=x**2; print('corr',np.corrcoef(x,y)[0,1])
p=np.array([2,2,1])/5; print('H(Y) bits',-(p*np.log2(p)).sum(), 'H(X)',np.log2(5))
from scipy.stats import skew,kurtosis
d=np.array([1,2,3,4,10.]); print('mean',d.mean(),'std',d.std(),'skew',skew(d),'kurt',kurtosis(d))
d2=np.array([1,2,3,4,5.]); print('skew',skew(d2),'kurt',kurtosis(d2))
P=np.array([.5,.3,.2]);Q=np.array([.4,.4,.2]);print('KL',(P*np.log(P/Q)).sum(), (Q*np.log(Q/P)).sum())
from sklearn.random_projection import johnson_lindenstrauss_min_dim as jl
print('jl',jl(1000,eps=0.1),jl(1000,eps=0.2),jl(1000,eps=0.3), np.log(1000)/0.01, np.log(1000)/0.04)
# PCA small
X=np.array([[-2,-2.2],[-1,-0.8],[0,0.1],[1,0.9],[2,2.0]])
C=np.cov(X.T,ddof=0); w,v=np.linalg.eigh(C); print('cov',C.round(3),'eig',w.round(3),v.round(3))
lam=np.array([5,3,1,.5,.5]); print(np.cumsum(lam)/lam.sum())
# swiss roll geodesic
from scipy.integrate import quad
L,_=quad(lambda t: np.sqrt(1+t*t), 2*np.pi, 4*np.pi); print('arc',L, 'eucl',2*np.pi)
# silhouette tiny
from sklearn.metrics import silhouette_samples, davies_bouldin_score
P2=np.array([[0,0],[0,1],[4,0],[4,1]]); lab=[0,0,1,1]; print('sil',silhouette_samples(P2,lab), davies_bouldin_score(P2,lab))
# stress
hi=np.array([3,4,5.]); lo=np.array([3,4,4.]); print('stress',((hi-lo)**2).sum(), ((hi-lo)**2).sum()/(hi**2).sum())
# multicollinearity
t=np.array([20,25,30.]); print(2*t)
# hetero

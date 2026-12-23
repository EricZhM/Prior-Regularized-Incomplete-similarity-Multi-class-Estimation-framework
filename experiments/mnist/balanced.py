import numpy as np
def balanced_indices(labels, seed):
    """Select min count in each class, then shuffle. Keep original train/test separate."""
    y=np.asarray(labels).reshape(-1)
    if not np.array_equal(np.unique(y),np.arange(10)):
        raise ValueError("Expected MNIST classes 0..9")
    rng=np.random.default_rng(seed)
    groups=[np.flatnonzero(y==k) for k in range(10)]
    n=min(map(len,groups))
    return rng.permutation(np.concatenate([rng.choice(g,n,replace=False) for g in groups]))


def all_test_risk(probs,labels,alpha,block=512,eps=None):
    """Exact empirical product measure incl. diagonal, plus distinct-pair estimates.
    Set eps=None for ideal log loss. If zero true-class pairs occur, delta is +inf.
    eps numeric requests the matching probability clip for both model and oracle.
    """
    x=np.asarray(probs,dtype=np.float64); y=np.asarray(labels).reshape(-1)
    n=len(y); a=float(alpha);rho=0.2
    if n<10 or x.shape!=(n,10) or not np.array_equal(np.unique(y),np.arange(10)) or len(set(np.unique(y,return_counts=True)[1]))!=1:
        raise ValueError('E5 needs a balanced test split')
    if not 0<a<1 or block<=0 or (eps is not None and not 0<eps<min(a,1-a)):
        raise ValueError('Invalid alpha, epsilon or block')
    if (not np.isfinite(x).all()) or (x<0).any() or not np.allclose(x.sum(1),1,atol=2e-6,rtol=0):
        raise ValueError('Supply finite simplex probabilities in float32 or float64')
    x=x/x.sum(1,keepdims=True)
    sums=np.zeros((2,3),dtype=np.float64); zeros=0
    for lo in range(0,n,block):
        hi=min(lo+block,n)
        same=y[lo:hi,None]==y[None,:]
        q=np.clip(x[lo:hi]@x.T,0,1)
        zeros+=int(((q==0)&same).sum())
        p=a*q
        if eps is not None: p=np.clip(p,eps,1-eps)
        d=np.log1p(-(eps or 0.0))-np.log1p(-p)
        with np.errstate(divide='ignore'):
            d[same]=rho*(np.log(a)-np.log(p[same]))+(1-rho)*(np.log1p(-a)-np.log1p(-p[same]))
        sums[0]+=[d.sum(),q[same].sum(),q[~same].sum()]
        ii=np.arange(hi-lo);d[ii,lo+ii]=0;q[ii,lo+ii]=0
        sums[1]+=[d.sum(),q[same].sum(),q[~same].sum()]
    out={'alpha':a,'epsilon':eps,'zero_same_ordered_count':zeros}
    for i,mode in enumerate(['product','distinct']):
        ns=n*n//10-i*n; nd=n*n-n*n//10
        out[mode]={'delta_R':float(sums[i,0]/(ns+nd)), 'q_same':float(sums[i,1]/ns),
                   'q_diff':float(sums[i,2]/nd),'similarity_gap':float(sums[i,1]/ns-sums[i,2]/nd)}
    return out

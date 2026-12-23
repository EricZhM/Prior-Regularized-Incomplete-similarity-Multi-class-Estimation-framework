import argparse
import csv
from pathlib import Path
from decimal import Decimal as D, getcontext
getcontext().prec = 60
R = D('0.2')
C = R.sqrt()
E5 = [D(x) if x != 'sqrt' else C for x in '.35 .40 .425 .44 sqrt .46 .475 .50 .55 .60'.split()]
def write(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def risk(a,v):
    # Conditional loss differences, not clipped and not Monte Carlo.
    s=1-D('.9')*v
    d=v/10
    return (-R*s.ln()-(1-R)*((1-a*s)/(1-a)).ln())/10 - D('.9')*(1-a*d).ln()


def deriv(a,v):
    s=1-D('.9')*v
    return D('.09')*(a/(1-a*v/10)-(a*s-R)/(s*(1-a*s)))


def theory(folder):
    rows=[]; grid=[]
    for a in E5:
        slope=D('.09')*(R-a*a)/(1-a)
        assert abs(slope-deriv(a,D(0)))<D('1e-54')
        if a==C: slope=D(0)
        # F strictly convex. Solve dF/dv=0 on [0,1], with endpoint tests.
        lo=D(0); hi=D(1)
        if a<=C: v=lo
        elif deriv(a,hi)<=0: v=hi
        else:
            for _ in range(165):
                mid=(lo+hi)/2
                if deriv(a,mid)<0: lo=mid
                else: hi=mid
            v=(lo+hi)/2
        gap=risk(a,v)
        assert risk(a,D(0))==0
        assert (gap<0)==(a>C)
        assert abs((risk(a,D('1e-20'))/D('1e-20'))-slope)<D('1e-18')
        key='sqrt_0.2' if a==C else str(a)
        rows.append(dict(alpha_key=key,alpha=float(a),dF_dv_at_0=float(slope),v_star=float(v),
                         t_star=float((1-v).sqrt()),gap_star=float(1-v),delta_R_min_family=float(gap)))
        for i in range(1001):
            v0=D(i)/1000
            r=risk(a,v0)
            assert r>=gap-D('1e-50')
            grid.append(dict(alpha_key=key,alpha=float(a),v=float(v0),t=float((1-v0).sqrt()),q_same=float(1-D('.9')*v0),q_diff=float(v0/10),delta_R=float(r)))
    write(folder/'E5_analytic.csv',rows);write(folder/'E5_analytic_grid.csv',grid)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analytic reveal-rate recovery boundary')
    parser.add_argument('--output', type=Path, default=Path('outputs/boundary'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    theory(args.output)

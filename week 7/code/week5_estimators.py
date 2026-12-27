"""Week 5: observation-only rate estimation, with no detector or allocation.

Model: F=(1-p)H+pG. Only the explicitly named oracle accepts p or the
simulator parameters. The other estimators receive observations only.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib
import time
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from trust_calibration import HistogramAcceptance, oracle_acceptance
from trust_mpe import estimate_attack_rate


@dataclass(frozen=True)
class Scenario:
    name: str
    mu_h: float
    mu_g: float
    sigma: float = .14


SCENARIOS=(Scenario('current_gap',.63,.52), Scenario('separated_070',.70,.30),
           Scenario('separated_080',.80,.30))
RATES=(0.,.2,.4,.5,.6,.75,1.)
METHODS=('original_mpe','sumpe_estimated','sumpe_oracle','histogram_mle','cdf_calibrated')
TICE_CHECKPOINTS=(50,75,100,150,200,300,400,500,600,800,1000,1500,2000)


def rng(seed, scenario, rate, trial, role):
    """Disjoint SeedSequence coordinates, including calibration/evaluation roles."""
    return np.random.default_rng(np.random.SeedSequence([seed,scenario,rate,trial,role]))


def clipped_sample(generator,size,mean,std):
    return np.clip(generator.normal(mean,std,size),0,1)


def sample_history(seed,scenario_index,rate_index,trial,p,scenario,n=2000,m=4000):
    if not 0<=p<=1 or n<1 or m<30 or scenario.sigma<=0:
        raise ValueError('Invalid simulation configuration')
    def draw(role,size,mean):
        return clipped_sample(rng(seed,scenario_index,rate_index,trial,role),size,mean,scenario.sigma)
    reference=draw(11,m,scenario.mu_h)
    cal_h=draw(12,m,scenario.mu_h)
    cal_g=draw(13,m,scenario.mu_g)
    labels=rng(seed,scenario_index,rate_index,trial,14).random(n)<p
    potential_h=draw(15,n,scenario.mu_h)
    potential_g=draw(16,n,scenario.mu_g)
    mixture=np.where(labels,potential_g,potential_h)
    return dict(reference=reference,cal_h=cal_h,cal_g=cal_g,mixture=mixture,labels=labels)


def empirical_cdf(samples,grid):
    x=np.asarray(samples,dtype=float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('CDF input must be finite nonempty observations')
    return np.searchsorted(np.sort(x),grid,side='right')/len(x)


def dkw_radius(n,alpha):
    if n<1 or not 0<alpha<1:
        raise ValueError('Invalid DKW inputs')
    return float(np.sqrt(np.log(2/alpha)/(2*n)))


def invert_cdf_constraints(f,h,g,eps_f,eps_h,eps_g):
    """Invert |Fhat-Hhat-p(Ghat-Hhat)| <= eps_f+(1-p)eps_h+p eps_g.

    On the intersection of three DKW events, the true p is feasible, by the
    triangle inequality. This construction remains valid at endpoint atoms.
    A fixed finite threshold grid only makes the set more conservative.
    """
    f,h,g=map(lambda x:np.asarray(x,dtype=float),(f,h,g))
    if f.shape!=h.shape or h.shape!=g.shape or any(v<0 for v in [eps_f,eps_h,eps_g]):
        raise ValueError('Invalid CDF constraints')
    a=f-h; d=g-h; base=eps_f+eps_h; slope=eps_g-eps_h
    low,high=0.,1.
    # First inequality: (-d-slope)p <= base-a.
    # Second inequality: ( d-slope)p <= base+a.
    for coeff,right in zip(np.r_[-d-slope,d-slope],np.r_[base-a,base+a]):
        if abs(coeff)<1e-15:
            if right < -1e-12:
                return None,None,'empty_confidence_set'
        elif coeff>0:
            high=min(high,float(right/coeff))
        else:
            low=max(low,float(right/coeff))
    if low>high+1e-12:
        return None,None,'empty_confidence_set'
    return max(0.,low),min(1.,high),'ok'


class CalibratedCDF:
    """Independent labeled H/G calibration; no true p, means, or labels of F."""
    def __init__(self,cal_h,cal_g,alpha=.05,grid=None):
        self.grid=np.linspace(0,1,65) if grid is None else np.asarray(grid)
        self.h=empirical_cdf(cal_h,self.grid)
        self.g=empirical_cdf(cal_g,self.grid)
        self.mh,self.mg=len(cal_h),len(cal_g)
        self.alpha=alpha
        self.d=self.g-self.h
        eh=dkw_radius(self.mh,alpha/3); eg=dkw_radius(self.mg,alpha/3)
        self.separation_lower_bound=max(0.,float(np.max(abs(self.d))-eh-eg))

    def evaluate(self,mixture):
        f=empirical_cdf(mixture,self.grid)
        low,high,status=invert_cdf_constraints(f,self.h,self.g,
            dkw_radius(len(mixture),self.alpha/3),
            dkw_radius(self.mh,self.alpha/3),dkw_radius(self.mg,self.alpha/3))
        numerator=float(np.dot(self.d,f-self.h));denom=float(np.dot(self.d,self.d))
        p=float(np.clip(numerator/denom,0,1)) if denom>1e-20 and self.separation_lower_bound>0 else None
        return {'estimate':p,'status':'ok' if p is not None else 'insufficient_separation',
            'ci_low':low,'ci_high':high,'ci_status':status,
            'separation_lower_bound':self.separation_lower_bound}


def histogram_mle(model,mixture):
    """Concave histogram likelihood; root solving finds the EM fixed point.

    This is a standalone comparator, NEVER a fallback replacing failed SuMPE.
    The same bins/smoothing as Week 4.5's learned acceptance are used.
    """
    if not model.identifiable:
        raise ValueError('Calibration does not support H/G separation')
    counts=np.bincount(model.indices(mixture),minlength=len(model.h))
    d=model.g-model.h
    def score(p):
        return float(np.sum(counts*d/((1-p)*model.h+p*model.g)))
    if score(0)<=0:
        p=0.
    elif score(1)>=0:
        p=1.
    else:
        p=float(brentq(score,0,1,xtol=1e-12))
    idx=model.indices(mixture)
    acceptance=(1-p)*model.h[idx]/((1-p)*model.h[idx]+p*model.g[idx])
    return p,acceptance


def estimate_methods(mixture,reference,model,cdf,seed,*,include_tice=True,oracle=None):
    started=time.perf_counter()
    cdf_result=cdf.evaluate(mixture)
    rows=[dict(method='cdf_calibrated',status=cdf_result['status'],
               attack_rate_estimate=cdf_result['estimate'],error='',
               elapsed_seconds=time.perf_counter()-started)]
    started=time.perf_counter();acceptance=None;prior=None
    try:
        prior,acceptance=histogram_mle(model,mixture)
        rows.append(dict(method='histogram_mle',status='ok',attack_rate_estimate=prior,
                         error='',elapsed_seconds=time.perf_counter()-started))
    except (ValueError,RuntimeError,FloatingPointError) as e:
        rows.append(dict(method='histogram_mle',status='failed',attack_rate_estimate=None,
                         error=str(e),elapsed_seconds=time.perf_counter()-started))
    if include_tice:
        rows.append(estimate_attack_rate(mixture,reference,'original_mpe',seed=seed).to_dict())
        rows.append(estimate_attack_rate(mixture,reference,'sumpe_estimated',seed=seed+1,
                    acceptance_probability=acceptance,acceptance_prior_estimate=prior).to_dict())
        if oracle is not None:
            p,scenario=oracle
            a=oracle_acceptance(mixture,p,scenario.mu_h,scenario.mu_g,scenario.sigma)
            rows.append(estimate_attack_rate(mixture,reference,'sumpe_oracle',seed=seed+2,
                        acceptance_probability=a).to_dict())
    # An external confidence set for p, not a method-specific SuMPE interval.
    for row in rows:
        row.update(rate_ci_low=cdf_result['ci_low'],rate_ci_high=cdf_result['ci_high'],
            rate_ci_status=cdf_result['ci_status'],rate_ci_method='external_CDF_DKW_pointwise_95',
            own_method_ci_available=row['method']=='cdf_calibrated')
    return rows


def clipped_moments(mean,std):
    a,b=-mean/std,(1-mean)/std
    phi=lambda z:np.exp(-z*z/2)/np.sqrt(2*np.pi)
    q=ndtr(b)-ndtr(a)
    first=mean*q+std*(phi(a)-phi(b))+ndtr(-b)
    second=(mean*mean+std*std)*q+2*mean*std*(phi(a)-phi(b))\
        +std*std*(a*phi(a)-b*phi(b))+ndtr(-b)
    return float(first),float(np.sqrt(max(0.,second-first*first)))


def sha(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()

import numpy as np
import logging
import scipy
import scipy.signal
import scipy.optimize
from scipy.signal.windows import dpss

log = logging.getLogger(__name__)



def spectrum(t,field,N_windows=5,bounds=None):
	"""
	Compute the power spectral density using Welch method
	"""
	N_cmp=int(np.prod(np.shape(field))/len(t))
	mask=[True for q in t] if bounds==None else (t>np.datetime64(bounds[0])) & (t<np.datetime64(bounds[1]))
	
    
	dt=(t[1]-t[0])/np.timedelta64(1,'s')
	
	if N_cmp==1:
		field=np.squeeze(field)[mask]
		freq,Spec=scipy.signal.welch(field,1/dt,nperseg=len(t[mask])//N_windows)
		return freq,Spec
		
	for c in range(N_cmp):
		if c==0:
			freq,Spec=scipy.signal.welch(field[c][mask],1/dt,nperseg=len(t[mask])//N_windows)
		else:
			freq,S=scipy.signal.welch(field[c][mask],1/dt,nperseg=len(t[mask])//N_windows)
			Spec+=S
	return freq,Spec



def psd_multitaper(t,field,NW=4,K=None,bounds=None,bandwidth=None,low_bias=True):
	"""
	Power spectral density with the multitaper method (Thomson 1982), non-adaptive.
	Same estimate as mne.time_frequency.psd_array_multitaper(adaptive=False, low_bias=True,
	normalization='full'), built on scipy's DPSS tapers.

	Each component is demeaned, multiplied by K orthogonal unit-energy Slepian tapers and
	Fourier transformed; the K periodograms are averaged with the taper eigenvalues as weights.
	The averaging smooths the spectrum over a band of +-W = NW/(N dt) Hz around each frequency
	and reduces the variance by ~1/K, using the whole interval (no segmenting as in Welch).

	Args:
		t:        np.datetime64 array of the sample times (uniform cadence assumed)
		field:    (N,) scalar or (Ncmp,N) array; for Ncmp>1 the trace (sum of the component PSDs) is returned
		NW:       time-half-bandwidth product. Larger NW: smoother spectrum, coarser frequency resolution
		K:        number of tapers, default int(2*NW)
		bounds:   [start,end] (strings or np.datetime64) to select a sub-interval, as in spectrum()
		bandwidth: full bandwidth 2W in Hz; if given it sets NW=bandwidth*N*dt/2 (mne convention)
		low_bias: keep only tapers whose concentration ratio is >0.9

	Returns:
		freq: frequencies [Hz], from 0 to Nyquist
		Spec: one-sided PSD [units^2/Hz], sum(Spec)*df ~ variance (same normalisation as spectrum())
	"""
	t=np.asarray(t)
	mask=np.ones(len(t),dtype=bool) if bounds is None else (t>np.datetime64(bounds[0])) & (t<np.datetime64(bounds[1]))

	x=np.asarray(field,dtype=np.float64)
	x=x.reshape((-1,len(t)))[:,mask]
	if np.any(~np.isfinite(x)):
		raise ValueError("psd_multitaper: field contains NaN/inf in the selected interval")
	N=x.shape[1]
	steps=np.diff(t[mask])/np.timedelta64(1,'s')
	dt=np.median(steps)
	if np.amax(steps)>2*dt:
		log.warning("psd_multitaper: non-uniform cadence (largest gap %.3g s vs dt %.3g s, %d gaps): the FFT treats the data as contiguous" % (np.amax(steps),dt,np.sum(steps>2*dt)))

	if bandwidth is not None:
		NW=bandwidth*N*dt/2.
	if K is None:
		K=max(int(2*NW),1)

	tapers,ratios=dpss(N,NW,Kmax=K,norm=2,return_ratios=True)
	tapers=np.atleast_2d(tapers); ratios=np.atleast_1d(ratios)
	if low_bias:
		keep=ratios>0.9
		if not np.any(keep):
			log.warning("psd_multitaper: no taper with concentration >0.9, keeping the best one")
			keep=ratios==np.amax(ratios)
		tapers=tapers[keep]; ratios=ratios[keep]
	weights=ratios/np.sum(ratios)

	x=x-np.mean(x,axis=1,keepdims=True)
	Spec=np.zeros(N//2+1)
	for c in range(x.shape[0]):
		for k in range(len(tapers)):
			Spec+=weights[k]*np.abs(np.fft.rfft(tapers[k]*x[c]))**2

	## one-sided density: double all bins except DC (and Nyquist for even N)
	Spec*=2*dt
	Spec[0]/=2
	if N%2==0:
		Spec[-1]/=2
	freq=np.fft.rfftfreq(N,dt)
	return freq,Spec

def line(x,m,q): return m*x+q

def sliding_slope(x,y,factor,N=30):
	newf=np.logspace(np.log10(x[1]),np.log10(x[-1]),N)


	fr=[]
	slope=[]
	for q in range(len(newf)-1):
		i=np.argmin(abs(x-newf[q]))
		st_i=i-int(factor*i)
		end_i=i+int(factor*i)

		if end_i>len(y):
			break
		if end_i-st_i<5:
			continue
		else:
			fr_r=x[st_i:end_i]; sp_r=y[st_i:end_i];
			po,pc=scipy.optimize.curve_fit(line,np.log10(fr_r),np.log10(sp_r))
			fr.append(x[i]); slope.append(po[0])

		"""
		mm=(x>newf[i]) & (x<=newf[i+1])
		if np.sum(mm)>3:
			fr_r=x[mm]; sp_r=y[mm];
			#print(fr_r,sp_r)

			po,pc=scipy.optimize.curve_fit(line,np.log10(fr_r),np.log10(sp_r))
			#print(po)
			fr.append(np.sqrt(newf[i]*newf[i+1])); slope.append(po[0])
		"""

	return np.array(fr),np.array(slope)
	"""
	assert(factor<1)
	fr=[]
	slope=[]
	for i in range(len(y)):
		st_i=i-int(factor*i)
		end_i=i+int(factor*i)
		if end_i>len(y):
			break
		if end_i-st_i<3:
			continue
		else:
			fr_r=x[st_i:end_i]; sp_r=y[st_i:end_i];
			po,pc=scipy.optimize.curve_fit(line,np.log10(fr_r),np.log10(sp_r))
			fr.append(x[i]); slope.append(po[0])

	return np.array(fr),np.array(slope)
	"""

def log_smoothing(x,y,factor,N=200,error=False):
	newf=np.logspace(np.log10(x[1]),np.log10(x[-1]),N)
	ny=[]
	nx=[]
	sigma=[]
	last_i=-1
	for q in range(len(newf)-1):
		i=np.argmin(abs(x-newf[q]))
		if i==last_i:          # same data point as the previous bin: would be a duplicate
			continue
		last_i=i
		st_i=i-int(factor*i)
		end_i=i+int(factor*i)
		if end_i>len(y):
			break
		if end_i==st_i:
			nx.append(x[i])
			ny.append(y[i])
			sigma.append(1)
		else:
			ny.append(10**np.mean(np.log10(y[st_i:end_i])))
			nx.append(x[i])

			
			logs=np.std(np.log10(y[st_i:end_i]))
			sigma.append(10**logs)

	if error:
		return  np.array(nx),np.array(ny),np.array(sigma)
	else:
		return np.array(nx),np.array(ny)
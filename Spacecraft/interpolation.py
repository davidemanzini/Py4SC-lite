import numpy as np

import logging
log = logging.getLogger(__name__)


def interpolate_all(self,t_target):
	
	t_start=t_target[0]
	t_target_sec=(t_target-t_start)/np.timedelta64(1,'s')
	dt_target=np.median(t_target_sec[1:]-t_target_sec[:-1])

	msg=("Beginning interpolation with new timestep %.3f s" % dt_target)
	log.info(msg)
	
	self.D={}
	all_labels=[x for xs in self.labels for x in xs] ## oneliner to flatten out the labels list of lists
	for lbl in all_labels:
	
		field=self.rawD[lbl]
		t=(self.rawD['t'+lbl]-t_start)/np.timedelta64(1,'s')
		dt=np.median(t[1:]-t[:-1])
		sigma=0.25*dt_target/dt

		FILTER=dt<0.5*dt_target 

		N_cmp=int(np.prod(np.shape(field))/len(t))

		msg=("Interpolation of object " +lbl+": old dt= %.3f s" % dt)
		log.info(msg)
		if FILTER:
			log.info("Filtering to downsaple")

		if N_cmp==1:
			if FILTER:
				self.D[lbl]=np.interp(t_target_sec,t,gaussian_smooth(self.rawD[lbl],sigma))
			else:
				self.D[lbl]=np.interp(t_target_sec,t,field)


		if N_cmp==3:
			self.D[lbl]=np.zeros((3,len(t_target)))
			for c in range(N_cmp):
				if FILTER:
					self.D[lbl][c]=np.interp(t_target_sec,t,gaussian_smooth(self.rawD[lbl][c],sigma))
				else:
					self.D[lbl][c]=np.interp(t_target_sec,t,field[c])

		if N_cmp==9:
			self.D[lbl]=np.zeros((3,3,len(t_target)))
			for cx in range(3):
				for cy in range(3): 
					if FILTER:
						self.D[lbl][cx,cy]=np.interp(t_target_sec,t,gaussian_smooth(self.rawD[lbl][cx,cy],sigma))
					else:
						self.D[lbl][cx,cy]=np.interp(t_target_sec,t,field[cx,cy])
	self.time=t_target
	return


def interpolate_some(self,t_target,fields_to_interpolate):
	t_start=t_target[0]
	t_target_sec=(t_target-t_start)/np.timedelta64(1,'s')
	dt_target=np.median(t_target_sec[1:]-t_target_sec[:-1])

	msg=("Beginning interpolation with new timestep %.3f s" % dt_target)
	log.info(msg)
	
	self.D={}
	all_labels=fields_to_interpolate
	for lbl in all_labels:
	
		field=self.rawD[lbl]
		t=(self.rawD['t'+lbl]-t_start)/np.timedelta64(1,'s')
		dt=np.median(t[1:]-t[:-1])
		sigma=0.25*dt_target/dt

		FILTER=dt<0.5*dt_target 

		N_cmp=int(np.prod(np.shape(field))/len(t))

		msg=("Interpolation of object " +lbl+": old dt= %.3f s" % dt)
		log.info(msg)
		if FILTER:
			log.info("Filtering to downsaple")

		if N_cmp==1:
			if FILTER:
				self.D[lbl]=np.interp(t_target_sec,t,gaussian_smooth(self.rawD[lbl],sigma))
			else:
				self.D[lbl]=np.interp(t_target_sec,t,field)


		if N_cmp==3:
			self.D[lbl]=np.zeros((3,len(t_target)))
			for c in range(N_cmp):
				if FILTER:
					self.D[lbl][c]=np.interp(t_target_sec,t,gaussian_smooth(self.rawD[lbl][c],sigma))
				else:
					self.D[lbl][c]=np.interp(t_target_sec,t,field[c])

		if N_cmp==9:
			self.D[lbl]=np.zeros((3,3,len(t_target)))
			for cx in range(3):
				for cy in range(3): 
					if FILTER:
						self.D[lbl][cx,cy]=np.interp(t_target_sec,t,gaussian_smooth(self.rawD[lbl][cx,cy],sigma))
					else:
						self.D[lbl][cx,cy]=np.interp(t_target_sec,t,field[cx,cy])
	self.time=t_target
	return



		
def gaussian_kernel1d(sigma):
	radius = int(4*sigma + 0.5)
	x = np.arange(-radius, radius + 1)

	G=np.exp(-x**2/(2*sigma**2))
	return G/np.sum(G)


def gaussian_smooth(x,sigma):
	"""
	Gaussian low-pass filter used before downsampling.

	Normalised convolution: np.convolve(mode='same') treats samples beyond the ends of x as zeros,
	so within one kernel radius of either end the kernel weight on real data is <1 and the output
	is pulled toward 0 (about 1/2 at the first/last sample). Dividing by the same convolution of an
	array of ones rescales those edge samples to a weighted average of the data actually present.
	Away from the ends the weight is exactly 1, so the result there is unchanged.
	"""
	G=gaussian_kernel1d(sigma)
	r=len(G)//2
	norm=np.convolve(np.ones(len(x)),G,mode='same')
	norm[r:len(x)-r]=1.0   ## full overlap: leave interior bit-identical to the plain convolution
	return np.convolve(x,G,mode='same')/norm

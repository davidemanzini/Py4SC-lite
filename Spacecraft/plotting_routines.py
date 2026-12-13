import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import Spacecraft.spectra as spectra
import os 

from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D, art3d
from matplotlib.patches import Circle
import matplotlib.patches as mpatches



from Spacecraft.fetch_data import PY4SC_ROOT
plt.style.use(PY4SC_ROOT+'custom_plot_style.mplstyle')

import logging
log = logging.getLogger(__name__)

"""
To do: labels in plot
"""


def read_plotting_data(self):
	"""
	Read the style sheet in the mission folder to get the properties of the plots

	"""

	with open(self.mission_folder+'/style.csv','r') as file:
		lines=file.readlines()
	plotD={}
	for line in lines[1:]:
		terms=line.split(',')

		k=terms[0]
		plotD[k]={}
		plotD[k]['type']=terms[1]
		if terms[1]=='line':
			if terms[2]!='def':
				plotD[k]['colors']=terms[2]
			else:
				plotD[k]['colors']=None
			n_cmp=int(terms[3])
			plotD[k]['labels']=[]
			for c in range(n_cmp):
				plotD[k]['labels'].append(terms[4+c].strip())

			plotD[k]['components']=int(terms[3])

		if terms[1]=='spectrogram':
			plotD[k]['cmap']=terms[2].strip()
	self.plot_metadata=plotD 
	return 



def plot(self,fields,axes,**kwargs):
	"""
	Plotting routines for time_series
	"""
	## fill plot metadata dictionary
	if self.plot_metadata==None:
		self.read_plotting_data()

	bounds=kwargs.get('bounds',[self.StartTime,self.EndTime])
	

	for ind_f,f in enumerate(fields):

		mask= (self.rawD['t'+f]>np.datetime64(bounds[0])) & (self.rawD['t'+f]<np.datetime64(bounds[1]))
		
		PLOT_TYPE=self.plot_metadata[f]['type'] if f in self.plot_metadata.keys() else 'line'
		FANCY=f in self.plot_metadata.keys()
		

		if PLOT_TYPE=='line':
			N_cmp=int(np.prod(np.shape(self.rawD[f]))/len(self.rawD['t'+f]))

			# Scalar Quantity
			if N_cmp==1: 
				this_color=None if not FANCY else self.plot_metadata[f]['colors']
				axes[ind_f].plot(self.rawD['t'+f][mask],self.rawD[f][mask],color=this_color)
				try: axes[ind_f].set_ylabel(pretty_unit(self.units[f]))
				except: pass

			# Vector Quantity
			if N_cmp>=3: 
				for c in range(N_cmp):
					axes[ind_f].plot(self.rawD['t'+f][mask],self.rawD[f][c][mask])
				try: axes[ind_f].set_ylabel(pretty_unit(self.units[f]))
				except: pass
				
		if PLOT_TYPE=='spectrogram':
			if self.rawD['d1'+f].ndim==2:
				im=axes[ind_f].pcolormesh(self.rawD['t'+f][mask],self.rawD['d1'+f][:,mask],self.rawD[f][:,mask],cmap=self.plot_metadata[f]['cmap'],norm=mpl.colors.LogNorm())
			else:
				im=axes[ind_f].pcolormesh(self.rawD['t'+f][mask],self.rawD['d1'+f],self.rawD[f][:,mask],cmap=self.plot_metadata[f]['cmap'],norm=mpl.colors.LogNorm())
			axes[ind_f].set(yscale='log')

			cax = axes[ind_f].inset_axes([1.01,0,0.015,0.9])
			cb = plt.colorbar(im, cax=cax)


			try: axes[ind_f].set_ylabel(pretty_unit(self.units['d1'+f]))
			except: pass

		## Align ylabels
		fig=axes[-1].get_figure()
		fig.align_ylabels()
	do_labels(fields,axes,self.plot_metadata,self.units)
	do_xticks(axes,bounds)
	return


def pretty_unit(unit):
	replace=['^-3','^-2','^-1','^1','^2','^3','#/cm3','sec']
	correct=['$^{-3}$','$^{-2}$','$^{-1}$','$^{1}$','$^{2}$','$^{3}$','cm$^{-3}$','s']
	
	for i,pattern in enumerate(replace):
		unit=unit.replace(pattern,correct[i])
	return '['+unit+']'

def aux_labels(ax,lbs,clrs):

	N=len(lbs)
	if N<3:
		w0=1/(N+1)
		w=0+w0
	elif N==3:
		w0=0.6/(N-1)
		w=0.2
	else:
		w0=0.8/(N-1)
		w=0.1

	for l,c in zip(lbs,clrs):
		ax.text(1.03,w,l,color=c,transform=ax.transAxes,ha='center',va='center',fontsize=7)
		w+=w0
	return


def do_labels(fields,axes,plot_metadata,units):
	#PLOT_TYPE=self.plot_metadata[f]['type'] if f in self.plot_metadata.keys() else 'line'
	
	fig=axes[0].get_figure()
	all_axes=fig.get_axes()
	labels=[np.array([]) for ax in all_axes]
	clrs=[[] for ax in all_axes]
	for ind_f,f in enumerate(fields):
		PLOT_TYPE=plot_metadata[f]['type'] if f in plot_metadata.keys() else 'unknown'


		is_axis=[a==axes[ind_f] for a in all_axes]
		ii=np.where(is_axis)[0][0]
		if PLOT_TYPE=='line':
			labels[ii]=np.append(labels[ii],np.array(plot_metadata[f]['labels']))
			this_cls=plot_metadata[f]['colors']
			if this_cls is None:
				for icolor in range(plot_metadata[f]['components']):
					clrs[ii].append(plt.rcParams['axes.prop_cycle'].by_key()['color'][icolor])

			else:
				clrs[ii].append(this_cls)



		#if PLOT_TYPE=='spectrogram':
		#	this_lbl=pretty_unit(units[f])
		#	all_axes[ii].text(1.005,0.9,this_lbl[1:-1],color='k',transform=all_axes[ii].transAxes,ha='left',va='bottom',rotation=0,fontsize=4)

	for il in range(len(labels)):
		if len(labels[il])!=0:
			aux_labels(all_axes[il],labels[il],clrs[il])









def do_xticks(axes,bounds):
	"""
	Auxiliary function to draw the time ticks for spacecraft data.
	We typically aim to have around 5 major ticks. If the interval is short <240s
	we can display seconds as well, if it is longer we simply place ticks with integer minutes 

	"""
	fig=axes[-1].get_figure()
	N_major=5
	avail=np.array([1,2,5,10,15,20,30])

	DT=(np.datetime64(bounds[1])-np.datetime64(bounds[0]))/np.timedelta64(1,'s')
	dt_every=DT/(N_major+1)

	### Interval is fairly short
	if dt_every<40:  ## interval is <240
		dt_major=min(avail, key=lambda x: abs(x - dt_every))
		dt_minor=dt_major/5.

		tmp=np.datetime64(bounds[0],'m')
		if dt_major in [15,20,30]:
			start_times=[tmp+np.timedelta64(30*i,'s') for i in range(0,3)]
		if dt_major in [5,10]:
			start_times=[tmp+np.timedelta64(10*i,'s') for i in range(0,7)]
		if dt_major in [1,2]:
			start_times=[tmp+np.timedelta64(2*i,'s') for i in range(0,31)]

		start_time=min(start_times, key=lambda x: abs(x - np.datetime64(bounds[0])))


		maj_ticks=np.array([start_time+q*np.timedelta64(dt_major,'s') for q in range(int(DT/dt_major*2))])
		maj_ticks=maj_ticks[(maj_ticks>np.datetime64(bounds[0])) & (maj_ticks<np.datetime64(bounds[1]))]

		min_ticks=np.array([start_time+q*np.timedelta64(int(dt_minor*1000),'ms') for q in range(-len(maj_ticks+1)*5,len(maj_ticks+1)*5)])
		min_ticks=min_ticks[(min_ticks>np.datetime64(bounds[0])) & (min_ticks<np.datetime64(bounds[1]))]
		
		axes[-1].set_xticks(maj_ticks)
		axes[-1].set_xticks(min_ticks,minor=True)
		tick_labels=[]
		for q in maj_ticks:
			
			if dt_major in [15,20,30]:
				if (q==np.datetime64(q,'m')) or (q==np.datetime64(q,'m')+np.timedelta64(10,'s')):
					
					tick_labels.append(q.item().strftime('$%H:%M^{%S}$'))
				else:
					tick_labels.append(q.item().strftime('$^{%S}$'))
			if dt_major in [5,10]:
				if (q==np.datetime64(q,'m')) or (q==np.datetime64(q,'m')+np.timedelta64(30,'s')):
					tick_labels.append(q.item().strftime('$%H:%M^{%S}$'))
				else:
					tick_labels.append(q.item().strftime('$^{%S}$'))
			if dt_major in [1,2]:
				if (q in [np.datetime64(q,'m') +a*np.timedelta64(5,'s') for a in range(12)]):
					tick_labels.append(q.item().strftime('$%H:%M^{%S}$'))
				else:
					tick_labels.append(q.item().strftime('$^{%S}$'))

		axes[-1].set_xticklabels(tick_labels)
		axes[-1].text(0,0,(start_time.item().strftime('%Y %b %d')),ha='left',va='bottom',transform=fig.transFigure)
	
	elif dt_every<600: ## interval is <1hr
		N_major=4
		DT=(np.datetime64(bounds[1])-np.datetime64(bounds[0]))/(N_major+1)
		dt_major=np.timedelta64(DT,'m')
		if (DT-dt_major)>np.timedelta64(30,'s'):
			dt_major+=np.timedelta64(60,'s')

		dt_minor=dt_major/6

		start_time=np.datetime64(bounds[0],'m')+np.timedelta64(1,'m')

		maj_ticks=np.array([start_time+q*dt_major for q in range(N_major+2)])
		maj_ticks=maj_ticks[(maj_ticks>np.datetime64(bounds[0])) & (maj_ticks<np.datetime64(bounds[1]))]

		min_ticks=np.array([start_time+q*dt_minor for q in range(-len(maj_ticks+1)*6,len(maj_ticks+1)*6)])
		min_ticks=min_ticks[(min_ticks>np.datetime64(bounds[0])) & (min_ticks<np.datetime64(bounds[1]))]
		
		tick_labels=[]
		for q in maj_ticks:
			tick_labels.append(q.item().strftime('$%H:%M$'))

		axes[-1].set_xticks(maj_ticks)
		axes[-1].set_xticks(min_ticks,minor=True)
		axes[-1].set_xticklabels(tick_labels)
		axes[-1].text(0,0,(start_time.item().strftime('%Y %b %d')),ha='left',va='bottom',transform=fig.transFigure)


	else: ## interval is <1d
		N_major=4
		DT=(np.datetime64(bounds[1])-np.datetime64(bounds[0]))/(N_major+1)
		dt_major=np.timedelta64(DT,'h')
		if (DT-dt_major)>np.timedelta64(10,'m'):
			dt_major+=np.timedelta64(1,'h')

		dt_minor=dt_major/6

		start_time=np.datetime64(bounds[0],'h')+np.timedelta64(1,'h')

		maj_ticks=np.array([start_time+q*dt_major for q in range(N_major+2)])
		maj_ticks=maj_ticks[(maj_ticks>np.datetime64(bounds[0])) & (maj_ticks<np.datetime64(bounds[1]))]

		min_ticks=np.array([start_time+q*dt_minor for q in range(-len(maj_ticks+1)*6,len(maj_ticks+1)*6)])
		min_ticks=min_ticks[(min_ticks>np.datetime64(bounds[0])) & (min_ticks<np.datetime64(bounds[1]))]
		
		tick_labels=[]
		for q in maj_ticks:
			tick_labels.append(q.item().strftime('%b %d\n$%H:%M$'))

		axes[-1].set_xticks(maj_ticks)
		axes[-1].set_xticks(min_ticks,minor=True)
		axes[-1].set_xticklabels(tick_labels)
		#axes[-1].text(0,0,(start_time.item().strftime('%Y %b %d')),ha='left',va='bottom',transform=fig.transFigure)


	axes[-1].set_xlim([np.datetime64(bounds[0]),np.datetime64(bounds[1])])
	return



"""
Spectrum

"""

def plot_Spectrum(fs,Ss,slope=True,smooth=False,axes=None,**kwargs):
	"""

	Args:
	slope
	smooth

	Kwargs:
	xlabel
	ylabel
	smoothing_factor

	"""
	if axes is None:
		if slope :
			fig,axes=plt.subplots(2,1,sharex=True,figsize=(4.1, 0.8*4.1), gridspec_kw={'height_ratios': [1, 0.3]})
			ax1=axes[0]; ax2=axes[1]
		else:
			fig,axes=plt.subplots(figsize=(4.1, 0.6*4.1))
			ax1=axes; ax2=axes
	else:
		fig=axes[0].get_figure()
		ax1,ax2=(axes[0],axes[0]) if not slope else (axes[0],axes[1])
	
	colors=kwargs.get('colors',None)
	labels=kwargs.get('labels',None)
	if colors is None:
		colors = plt.rcParams['axes.prop_cycle'] 
		colors = colors.by_key()['color']
	for i in range(len(fs)):
		f=fs[i]
		S=Ss[i]
		label=None if labels is None else labels[i]
		color=colors[i]
		
		if smooth:
			ax1.plot(f,S,alpha=kwargs.get('alpha',0.2),color=color)
			newF,newS=spectra.log_smoothing(f,S,kwargs.get('smoothing_factor',0.3))
			ax1.plot(newF,newS,color=color,label=label)
		else:
			ax1.plot(f,S,color=color,label=label)

		if slope:
			new_f,my_slope=spectra.sliding_slope(f,S,kwargs.get('sliding_factor',0.3))
			ax2.plot(new_f,my_slope,color=color)

	if slope:
		ax2.axhline(-5/3,color='k',ls='--')
		ax2.axhline(-2.8,color='k',ls='--')
		ax2.axhline(-1,color='k',ls='--')
	ax1.set(yscale='log',ylabel=kwargs.get('ylabel','[nT$^2$/Hz]'))
	ax2.set(xscale='log',xlabel=kwargs.get('xlabel','Spacecraft frequency [Hz]'))
	if labels is not None:
		ax1.legend(frameon=False)
	return fig,axes


"""

Multispacecraft plot
"""

def plot_formation(self,mean=True,bounds=None,params=True):

	cols = ['k', 'C1', 'C2', 'C0']

	fig = plt.figure(figsize=(4.1,4.1))
	ax = fig.add_subplot(111,projection='3d')

	if bounds is not None:
		if type(bounds[0])==str:
			bounds[0]=np.datetime64(bounds[0]); bounds[1]=np.datetime64(bounds[1])
	#print(bounds)

	# Compute formation center G
	G = np.zeros(3)
	for m in self.SC_list:
		sat_pos = m.rawD['sat_pos']
		mask = np.ones(sat_pos.shape[1], dtype=bool) if bounds is None else (m.rawD['tsat_pos'] > bounds[0]) & (m.rawD['tsat_pos'] < bounds[1])
		G += np.mean(sat_pos[:, mask], axis=1) / self.NSat if mean else sat_pos[:, mask][:, 0] / self.NSat

	# Compute positions relative to G
	P = np.zeros((self.NSat, 3))
	for i, m in enumerate(self.SC_list):
		print("i",np.mean(sat_pos[:, mask], axis=1))
		
		sat_pos = m.rawD['sat_pos']
		mask = (m.rawD['tsat_pos'] > bounds[0]) & (m.rawD['tsat_pos'] < bounds[1]) if bounds else np.ones(sat_pos.shape[1], dtype=bool)
		P[i] = np.mean(sat_pos[:, mask], axis=1) - G if mean else sat_pos[:, mask][:, 0] - G

	# Plot edges connecting satellites
	for s1 in P:
		for s2 in P:
			ax.plot([s1[0], s2[0]], [s1[1], s2[1]], [s1[2], s2[2]], color='k', alpha=0.6)

	# Define plot boundaries
	size = 1.2 * (np.amax(P) - np.amin(P))
	lims=[1.2*np.amin(P),1.2*np.amax(P)]
	R = size * 6 / 150

	# Plot satellite spheres
	u, v = np.linspace(0, 2 * np.pi, 100), np.linspace(0, np.pi, 100)
	for i, p in enumerate(P):
		x = p[0] + R * np.outer(np.cos(u), np.sin(v))
		y = p[1] + R * np.outer(np.sin(u), np.sin(v))
		z = p[2] + R * np.outer(np.ones_like(u), np.cos(v))
		ax.plot_surface(x, y, z, rstride=4, cstride=4, color=cols[i], linewidth=0, alpha=1)

	for i,p in enumerate(P):
		## First do the projection on z=low
		p = Circle((P[i,0], P[i,1]), R/2,color=cols[i],alpha=0.2,lw=0)
		ax.add_patch(p)
		art3d.pathpatch_2d_to_3d(p, z=lims[1], zdir="z")
		
		## Now do the projection on y=low
		p = Circle((P[i,0], P[i,2]), R/2,color=cols[i],alpha=0.2,lw=0)
		ax.add_patch(p)
		art3d.pathpatch_2d_to_3d(p, z=lims[1], zdir="y")
		
		## Now do the projection on x=high
		p = Circle((P[i,1], P[i,2]), R/2,color=cols[i],alpha=0.2,lw=0)
		ax.add_patch(p)
		art3d.pathpatch_2d_to_3d(p, z=lims[0], zdir="x")

	ax.set(xlabel=" X [km]",ylabel=" y [km]",zlabel=" Z [km]",xlim=lims,ylim=lims,zlim=lims)

	print(P)
	# Reference lines
	ax.plot([R, -R], [0, 0], lims[1], color='k', alpha=0.6)
	ax.plot([0, 0], [R, -R], lims[1], color='k', alpha=0.6)

	# Axis formatting & view angle
	ax.xaxis.set_major_locator(plt.MaxNLocator(5))
	ax.yaxis.set_major_locator(plt.MaxNLocator(5))
	ax.zaxis.set_major_locator(plt.MaxNLocator(5))
	ax.view_init(elev=-150, azim=110)

	if params and self.NSat==4:
		 ## Compute Matrix of the pseudo-ellipsoid
		R=np.zeros((3,3))
		for i in range(3):
			for j in range(3):
				for s in range(4):
					R[i,j]+=(P[s][i]+G[i])*(P[s][j]+G[j])/4.-G[j]*G[i]/4.
					
		## Compute eigs 
		w,v=np.linalg.eig(R)
		v=v.T
		order=np.argsort(abs(w))
		a=np.sqrt(w[order[2]]); b=np.sqrt(w[order[1]]); c=np.sqrt(w[order[0]])

		L=2*a   ## Typical scale
		E=1-b/a ## Elongation
		P=1-c/b ## Planarity
		ax.set(title='L=%d km, E=%.1f, P=%.1f' % (int(L),E,P) )
		plt.tight_layout()


	return fig,ax,L,E,P

#################################################################

def mp_shue1998(theta, phi, **kwargs):
    '''
    Shue 1998 Magnetopause model.

     Returns the MP distance for given theta,
     dynamic pressure (in nPa) and Bz (in nT).

    - theta : Angle from the x axis (model is cylindrical symmetry)
         example : theta = np.arange( -np.pi+0.01, np.pi-0.01, 0.001)
    - phi   : unused, azimuthal angle, to get the same interface as all models

    kwargs:
    - "pdyn": Dynamic Pressure in nPa
    - "Bz"  : z component of IMF in nT

    '''

    Pd = kwargs.get("pdyn", 2.056)
    Bz = kwargs.get("Bz", -0.001)

    r0 = (10.22 + 1.29 * np.tanh(0.184 * (Bz + 8.14))) * Pd ** (-1. / 6.6)
    a = (0.58 - 0.007 * Bz) * (1 + 0.024 * np.log(Pd))
    r = r0 * (2. / (1 + np.cos(theta))) ** a
    
    x = r * np.cos(theta)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.sin(theta) * np.cos(phi)
    return x,y,z


def bs_jelinek2012(theta, phi, **kwargs):
    lamb = 1.17
    R = 15.02
    epsilon = 6.55
    Pd = kwargs.get('pdyn', 2.056)

    R0 = 2 * R * Pd ** (-1 / epsilon)
    r = R0 / (np.cos(theta) + np.sqrt(np.cos(theta) ** 2 + np.sin(theta) * np.sin(theta) * lamb ** 2))
    x = r * np.cos(theta)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.sin(theta) * np.cos(phi)
    return x,y,z


def plot_MSmodels(ax,Bz=-0.03,Pd=2.0,plane='xy'):
    if plane=='xy':
        phi=np.pi/2; theta=np.linspace(-np.pi/2-np.pi/4,np.pi/2+np.pi/4,100)
        mp=mp_shue1998(theta,phi,Bz=Bz, pdyn=Pd)
        bs=bs_jelinek2012(theta, phi, pdyn=Pd)
        ax.plot(mp[0],mp[1],color='k')
        ax.plot(bs[0],bs[1],color='k')
        wedge=mpatches.Wedge((0, 0), 1, -90, 90, ec="k",fc='white',lw=0.4)
        ax.add_patch(wedge)
        wedge=mpatches.Wedge((0, 0), 1, 90, -90, ec="k",fc='k',lw=0.4)
        ax.add_patch(wedge)
        return mp,bs

    if plane=='yz':
        phi=np.linspace(-np.pi,np.pi,100); theta=np.pi/2
        mp=mp_shue1998(theta,phi,Bz=Bz, pdyn=Pd)
        bs=bs_jelinek2012(theta, phi, pdyn=Pd)
        ax.plot(mp[1],mp[2],color='k')
        ax.plot(bs[1],bs[2],color='k')
        wedge=mpatches.Wedge((0, 0), 1, -90, 90, ec="k",fc='white',lw=0.4)
        ax.add_patch(wedge)
        wedge=mpatches.Wedge((0, 0), 1, 90, -90, ec="k",fc='k',lw=0.4)
        ax.add_patch(wedge)
        return mp,bs
        
    print("you should implement this")
    return






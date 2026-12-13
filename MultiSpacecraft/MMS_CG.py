from _math import *
import numpy as np
from multiprocessing import Process,Manager
import time
from scipy import constants

from scipy.signal import fftconvolve 

###############################################
#              FILTERING SECTION              #
###############################################


def sp_convolve(x,y):
	x=x.flatten()
	N=len(x)
	x_extended = np.pad(x, N, mode='linear_ramp')
	return fftconvolve(x_extended,y , 'same')[N:-N]

def GSS_1D(l,N):
	sigma=l#/(2)#*np.pi)
	s=N//2
	x = np.arange(-s,s+1,1)[:-1]   # coordinate arrays -- make sure they contain 0!
	return (12/(2*np.pi*sigma**2))**(1/2)*np.exp(-6*(x**2)/(sigma**2))
	
def filterCG(D,w,l,keys):
	O={}
	for k in keys:
		Nt=np.shape(D[k])[-1]
		Ncmp=int(np.prod(np.shape(D[k]))/Nt)
		#print("components:",k,Ncmp)
		if Ncmp==1:
			O[k]=sp_convolve(D[k],w(l,Nt))
		if Ncmp==3:
			O[k]=np.zeros(np.shape(D[k]))
			for c in range(Ncmp):
				O[k][c]=sp_convolve(D[k][c],w(l,Nt))
		if Ncmp==9:
			O[k]=np.zeros(np.shape(D[k]))
			for cx in range(3):
				for cy in range(3):
					O[k][cx,cy]=sp_convolve(D[k][cx,cy],w(l,Nt))
	return O

###############################################
#              PARALLELISM SECTION            #
###############################################


def Multiprocess_CG_SAT(sats,MainSat,CG_FUNC,ls,CPU_COUNT,w,species=None,verbose=False):
	IDs=np.arange(0,len(ls),1)
	if verbose:
		print("Starting computation of %d scales on %d parallel processes" % (len(ls),CPU_COUNT))

	q=Manager().Queue() # manager to deal with data retrieval 
		  
	ws=[] # list of workers
	for i in range(0,CPU_COUNT):
		p=Process(target=executeCG,args=(sats,MainSat,CG_FUNC,ls[i::CPU_COUNT],IDs[i::CPU_COUNT],w,q,species,verbose))
		ws.append(p)
		ws[-1].start()
		
	for i in range(0,CPU_COUNT):
		ws[i].join()
		
	## Retreive all data and sort results
	R={}
	R['ls']=[]; R['IDs']=[];
	
	for p in ws:
		O=q.get()
		for k in O.keys():
			if k not in R.keys():
				R[k]=[]
			R[k].extend(O[k])
			
	for k in R.keys():
		R[k]=np.array(R[k])
	
	#print(R['IDs'])
	p=np.argsort(R['IDs']) ## Use the IDs array to get the permutation of indices needed for sorting
	
	for k in R.keys():
		R[k]=R[k][p] ## Sort everything
	return R


def executeCG(sats,MainSat,CG_FUNC,ls,IDs,w,q,species=None,verbose=False):
	R={}
	R['ls']=[]; R['IDs']=[]
	for i,l in enumerate(ls):
		start_time=time.time()
		if species is not None:
			O=CG_FUNC(sats,MainSat,species,w,l)
		else:
			O=CG_FUNC(sats,MainSat,w,l)
		for k in O.keys():
			if k not in R.keys():
				R[k]=[]
			R[k].append(O[k])
		R['ls'].append(l)
		R['IDs'].append(IDs[i])
		if verbose: print("%d, exec time:--- %s seconds ---" % (l,time.time() - start_time))
	if q!=None:
		q.put(R)
		if verbose: print("Finished process")
		return
	if verbose: print("Finished process")
	return R


###############################################
#            Heating Rates Only               #
###############################################

def fill_forheating(sats,sp):
	
	S=np.zeros((3,3,len(sats.time)))
	S[2,:,...]=sats.grad('V'+sp,2)
	S[0,:,...]=sats.grad('V'+sp,0)
	S[1,:,...]=sats.grad('V'+sp,1)

	P_avg=0.25 * np.sum([sc.D['P'+sp] for sc in sats.SC_list], axis=0)

	sign=1 if sp=='i' else -1

    
	for MySat in sats.SC_list:
		MySat.D['S'+sp]=S
		MySat.D['Pavg'+sp]= P_avg
		MySat.D['J'+sp] = sign*MySat.D['N'+sp]*MySat.D['V'+sp]*1e9*constants.elementary_charge


	return


def CG_heating(sats,MySat,species,w,l):
	
	O={}

	if 'E_para' in MySat.D.keys():
    
		fD=filterCG(MySat.D,w,l,['P'+species,'S'+species,'J'+species,'E','E_para'])
    
		O['PS'+species]=Tensor_contraction(fD['P'+species],fD['S'+species])
		O['JE'+species]=Dot(fD['J'+species],fD['E'])*1e6
        
		O['JE_para'+species]=Dot(fD['J'+species],fD['E_para'])*1e6
	else:
        
		fD=filterCG(MySat.D,w,l,['P'+species,'S'+species])
		O['PS'+species]=Tensor_contraction(fD['P'+species],fD['S'+species])


	return O
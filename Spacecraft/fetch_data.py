import json
from cdasws import CdasWs,TimeInterval
import numpy as np 
from difflib import SequenceMatcher
import re 

import cdflib
import os
import pickle

import logging
log = logging.getLogger(__name__)

## Package root (folder containing Missions/), resolved from this file instead of the Py4SC_PATH env variable
PY4SC_ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/'



############################################################################
#Low level functions: read datasets information, and fetch data from CDAWeb#
############################################################################
def pick_products(ID):
	"""
	This function reads the txt file in the Missions folder to determine the names of the 
	dataset and the varaibles.

	Args:
		ID: name of the space mission, should match the name of the txt file 

	Returns:
		datasets:  List of strings, each is the name of the dataset on CDAWEB
		variables: List of list of strings, each is the name of one of the variables
		labels:    List of list of strings, each corresponding to one of the variables denoting the alias.

	"""

	read_variables=False
    
	folder=re.sub(r'\d+', '', ID)

	with open(PY4SC_ROOT+"Missions/"+folder+'/'+ID+".txt",'r') as file:
		lines=file.readlines()

	datasets=[]; variables=[]; labels=[]
	
	tmp_variables=[]; tmp_lables=[]
	
	for line in lines:
		#print(line)
		if '&' in line:
			read_variables=False
			variables.append(tmp_variables)
			labels.append(tmp_lables)
			tmp_variables=[]; tmp_lables=[]
			continue
		
		if not read_variables:
			datasets.append(line.strip())
			read_variables=True
			continue
		
		if read_variables:
			my_line=line.replace('\t','').strip() 
			#print("---",my_line,my_line.split(','))
			lbl,var=my_line.split(',')
			tmp_variables.append(var.strip())
			tmp_lables.append(lbl.strip())

	return datasets,variables,labels

############################################################################
#      cdasws routines, get_data, download and save original cdf file      #
############################################################################


def get_data(dataset,variables,StartTime,EndTime,force_download):
	"""
	This function retrieves data for one specific dataset. In order the steps followed are:
	
	- Download dataset and variables and return a dictionary 
	- Return the dictionary 

	Args:
		dataset: The name of the dataset on CDAWEB
		variables: The variables of such dataset
		StartTime:  string corresponding to the start of the requested interval
		EndTime:    string corresponding to the end of the requested interval.


	Kwargs:
		kwarg:  A keyword argument.

	Returns:
		A dictionary holding the time epochs, time-series, the physical units.

	"""

	cdas = CdasWs()
	cdas._session.headers.update({"Connection": "close"})

	## 'ALL-VARIABLES' can be used to download all products
	status,data= cdas.get_data(dataset, 'ALL-VARIABLES' if force_download else variables,StartTime,EndTime)
	#print(data)

	if data is not None:
		D={}
		for iv,this_var in enumerate(variables):
			D[this_var]={}
			D[this_var]['data']=data[this_var].to_numpy().T
			D[this_var]['depend']=[];
			try:
				D[this_var]['depend_units']=[]
				D[this_var]['data_units']=(data[this_var].UNITS)
				
			except:
				pass
			for att in data[this_var].attrs:
				#print(att)
				if att[:6]=='DEPEND':
					coordinate_name=data[this_var].attrs[att]
					
					#if 'units' in data[coordinate_name].attrs:
					## RISKY PASSAGE, only take interesting variables with units
					D[this_var]['depend'].append(data[coordinate_name].to_numpy().T)
					try:
						D[this_var]['depend_units'].append((data[coordinate_name].UNITS))
					except:
						pass
		
		### check for holes
		for var in variables:
			times=D[var]['depend'][0]
			dt=times[1:]-times[:-1]
			dt_res=np.median(dt)
			if (np.amax(dt)>2*dt_res):
				msg=(var+": Interval has holes %.2e %.2e at time:"  %(dt_res/np.timedelta64(1,'s'), np.amax(dt)/np.timedelta64(1,'s')))+np.datetime_as_string(times[np.argmax(dt)],unit='s')
				log.error(msg)
		return D

	return None


def help_dataproducts(obs_group=None,dataset=None):
	
	cdas = CdasWs()

	obs_groups = cdas.get_observatory_groups()
	obs_group_list=[q['Name'] for q in obs_groups]

	if obs_group is None:
		print("choose space mission")
		for index, obs_group in enumerate(obs_group_list):
			print(obs_group)
			if index == 10:
				print('...')
				break
		return 
	else:
		if obs_group not in obs_group_list:
			print("choose space mission")
			a=np.array([1-SequenceMatcher(None, obs_group,t).ratio() for t in obs_group_list])
			ind=np.argsort(a)
			for index,obs_group in enumerate(np.array(obs_group_list)[ind]):
				print(obs_group)
				if index == 10:
					print('...')
					break
			return


	dataset_list = cdas.get_datasets(observatoryGroup=obs_group)
	dataset_Ids=[d['Id'] for d in dataset_list]

	if dataset is None:
		print("choose dataset")
		for index, dataset in enumerate(dataset_list):
			print(dataset['Id'], dataset['Label'])
			if index == 10:
				print('...')
				break
		return
	else:
		if dataset not in dataset_Ids:
			print("choose dataset")
			a=np.array([1-SequenceMatcher(None, dataset,t['Id']).ratio() for t in dataset_list])
			ind=np.argsort(a)
			for index,dataset in enumerate(np.array(dataset_list)[ind]):
				print(dataset['Id'],dataset['Label'])
				if index == 10:
					print('...')
					break
			return

	variables = cdas.get_variables(dataset)
	for variable in variables:
		print(variable['Name'], variable['LongDescription'])

	return

############################################################################
#      					 Routines to load local data  	 			       #
############################################################################

def save_data(D,dataset,StartTime,EndTime,MissionFolder):
	
	out_folder=MissionFolder+"/Data/"+ dataset
	filename=MissionFolder+"/Data/"+ dataset+'/'+StartTime[:19]+'.pkl'

	##If it doesn't exist creates the Data directory
	os.makedirs(out_folder, exist_ok=True)

	line=StartTime[:19]+' '+ EndTime[:19]+'\n'
	lines=[]
	if os.path.isfile(MissionFolder+'/Catalogues/'+dataset+'.txt'):
		with open(MissionFolder+'/Catalogues/'+dataset+'.txt','r+') as cat:
			lines=cat.readlines()
	if line not in lines:
		with open(MissionFolder+'/Catalogues/'+dataset+'.txt','w+') as cat:
			lines.append(line)
			lines.sort()
			cat.writelines(lines)
	else:
		log.warning("You already had this file in your catalogues")

	## Dump pickle object
	with open(filename,"wb") as outfile:
		pickle.dump(D,outfile)
	return



def check_local_data_available(dataset,StartTime,EndTime,MissionFolder):
	if not os.path.isfile(MissionFolder+'/Catalogues/'+dataset+'.txt'):
		return None
	with open(MissionFolder+'/Catalogues/'+dataset+'.txt','r') as cat:    
		lines=cat.readlines()
	
	s_dates=np.array([np.datetime64(x.split()[0]) for x in lines])
	e_dates=np.array([np.datetime64(x.split()[1]) for x in lines])


	##test 1: get start date previous to my start date 
	try:
		diff=(s_dates-np.datetime64(StartTime))/np.timedelta64(1,'s') 
		this_diff=diff[diff<=0][-1]
		i_start=np.where(diff==this_diff)[0][0] 
		assert(e_dates[i_start]>np.datetime64(StartTime))
		assert(e_dates[i_start]>=np.datetime64(EndTime))
		return np.datetime_as_string(s_dates[i_start],unit='s')+'.pkl'

	except:
		#msg="I do not have "+dataset+" for this interval, my best guess is "+ lines[i_start]
		#log.warning(msg)
		pass
	return None


def read_data(dataset,filename):
	try:
		with open(filename,"rb") as infile:
			D=pickle.load(infile)
		return D
	except:
		return None

def get_full_burst(dataset,StartTime,EndTime):

	cdas=CdasWs()
	eS=np.datetime64(StartTime)-np.timedelta64(1800,'s') ## Half hour before 
	eE=np.datetime64(EndTime)  +np.timedelta64(1800,'s') ## Half hour after
	time_interval=TimeInterval(np.datetime_as_string(eS,unit='s'),np.datetime_as_string(eE,unit='s'))

	itvs=cdas.get_inventory(dataset,timeInterval=time_interval)
	itvs=stitch_intervals(itvs,np.timedelta64(1,'s'))
	for it in itvs:
		print(it[0],it[1])
	
	s_dates=np.array([i[0] for i in itvs])
	e_dates=np.array([i[1] for i in itvs])

	try:
		diff=(s_dates-np.datetime64(StartTime))/np.timedelta64(1,'s') 
		
		this_diff=np.amax(diff[diff<=0])
		i_start=np.where(diff==this_diff)[0][0] 
		
		assert( np.datetime64(EndTime,'s')<= e_dates[i_start]) 
		return np.datetime_as_string(s_dates[i_start],unit='s'),np.datetime_as_string(e_dates[i_start],unit='s')

	except:
		diff_s=abs((s_dates-np.datetime64(StartTime))/np.timedelta64(1,'s'))
		diff_e=(np.datetime64(EndTime,'s')-e_dates)/np.timedelta64(1,'s')

		i_start=np.argmin(diff_s)
		print(i_start,diff_s[i_start])
		## I apologize for the nested ifs, but it is easier to understand 
		if diff_s[i_start]<10: ## if start_time is a good guess (within 10 s)
			 if (diff_e[i_start]<0 or abs(diff_e[i_start])<10):
			 	## AND the end_burst_date is either larger or close to what I had in mind
			 	return np.datetime_as_string(s_dates[i_start],unit='s'),np.datetime_as_string(e_dates[i_start],unit='s')

		log.error("No burst data is available in this interval, or manual selection needed")
	return None
	


def stitch_intervals(itvs,dt):
	new_itvs=[[np.datetime64(itvs[0].start),np.datetime64(itvs[0].end)]]
	
	for it in itvs:
		if np.datetime64(it.start)-new_itvs[-1][1]<=dt:
			new_itvs[-1]=[new_itvs[-1][0],np.datetime64(it.end)]
		else:
			new_itvs.append([np.datetime64(it.start),np.datetime64(it.end)])
	return new_itvs

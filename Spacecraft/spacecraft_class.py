import json
import numpy as np

from Spacecraft.fetch_data import get_data,pick_products,get_full_burst, check_local_data_available,save_data,read_data,PY4SC_ROOT

from _math import *
import logging
log = logging.getLogger(__name__)

import re,os

class spacecraft():
	def __init__(self,StartTime,EndTime,SC_name,full_burst=False,download=False):
		"""
		At initialization do:...
		"""

        
		self.datasets,self.variables,self.labels=pick_products(SC_name)
		self.mission_folder=PY4SC_ROOT+'Missions/'+re.sub(r'\d+', '', SC_name)

		
		if full_burst:
			new_bounds=get_full_burst(self.datasets[0],StartTime,EndTime)
			if new_bounds is None:
				print("You might have an error.")
			else:
				print("Changing start and end time: ", new_bounds)
				StartTime=new_bounds[0]
				EndTime=new_bounds[1]
		

		
		self.full_burst=full_burst
		self.StartTime=StartTime
		self.EndTime=EndTime
		self.SC_ID=SC_name
		self.download=download

		self.rawD={}
		self.units={}

		self.plot_metadata=None

		## MMS specific
		self.spintones={}; self.spintones['i']=False; self.spintones['e']=False
		

	

			

	from Spacecraft.plotting_routines import plot,read_plotting_data 
	from Spacecraft.interpolation import interpolate_all, interpolate_some

	def get_info(self):
		"""
		Here print available datasets and data variables
		"""
		print("Available datasets are:")
		for idat,dataset in enumerate(self.datasets):
			print(dataset)
			for variable in self.variables[idat]:
				print("   -"+variable)
		print("To discover more data product run help_dataproducts() from the cdaweb module")
		return

	def load_data(self,products=None,append=False,force_download=False):
		"""
		Uses the routines in the __fetch_data file to download the required data products.
		At the end some spacecraft specific fixes are implemented via the clean_data function.
		The data is stored in the rawD dictionary.
		
		Args:
		products: required quantities, if None the function uses the default specified 
		in the default_products in the corresponding mission folder. 

		"""	

		
		
		with open(self.mission_folder+'/default_products.txt') as file:
			def_products=(file.readline()).split()

		
		
		if products is None: ## get all data as specified in the json file
			products=def_products
		if append==True:
			products=np.append(def_products,products) 

		products=self.pre_clean(products)

		new_datasets=[]; new_variables=[]; new_labels=[]
			
		for i,dset in enumerate(self.datasets):
			tmp_variables=[]; tmp_labels=[]
			for ivar in range(len(self.variables[i])):
				if self.labels[i][ivar] in products:
					tmp_variables.append(self.variables[i][ivar])
					tmp_labels.append(self.labels[i][ivar])
			if len(tmp_labels)!=0:
				new_datasets.append(dset)
				new_variables.append(tmp_variables)
				new_labels.append(tmp_labels)

		self.datasets=new_datasets
		self.variables=new_variables
		self.labels=new_labels


		for i,dset in enumerate(new_datasets):
			msg="Fetch dataset " +dset
			log.info(msg)

			## Check if I have the data
			available=check_local_data_available(dset,self.StartTime,self.EndTime,self.mission_folder)



			## If I have it, load it
			if available:
				D=read_data(dset,self.mission_folder+'/Data/'+dset+'/'+available)

				if D is None:
					available=None; 
					print("It's a trap", dset)

				else:
					## Check that all requested variables are present in the datatset, if not re-download everything
					check=np.prod([var in D.keys() for var in new_variables[i]]) 
					if not check:
						available=None 

			## otherwise download
			if available is None:
				
				## force_download is an horrible fix necessary for some specific products which are not on cdaweb indexing system
				## but are available in the file.
				D=get_data(dset,new_variables[i],self.StartTime,self.EndTime,force_download) 

				if self.download and D is not None:
					save_data(D,dset,self.StartTime,self.EndTime,self.mission_folder)

			for i_var,var in enumerate(new_variables[i]):

				if D is None:
					break


				self.rawD[ new_labels[i][i_var]] = D[var]['data']
				try:
					self.units[new_labels[i][i_var]] = D[var]['data_units']
				except:
					pass

				self.rawD[ 't'+new_labels[i][i_var]] = D[var]['depend'][0]
				try:
					self.units['t'+new_labels[i][i_var]] = D[var]['depend_units'][0]
				except:
					pass
				for dd in range(1,len(D[var]['depend'])):
					self.rawD['d'+str(dd)+new_labels[i][i_var]]=D[var]['depend'][dd]
					try:
						self.units['d'+str(dd)+new_labels[i][i_var]]=D[var]['depend_units'][dd]
					except:
						pass

		self.clean_data()
		return


	def trim_to_bounds(self,sd,ed):
		all_labels=[x for xs in self.labels for x in xs] ## oneliner to flatten out the labels list of lists
		for lbl in all_labels:
			mask=(self.rawD['t'+lbl]>np.datetime64(sd)) & (self.rawD['t'+lbl]<np.datetime64(ed))
			self.rawD[lbl] = self.rawD[lbl][...,mask]
			self.rawD['t'+lbl] = self.rawD['t'+lbl][mask]
			try:
				self.rawD['d1'+lbl] = self.rawD['d1'+lbl][...,mask]
			except:
				pass

		return



	def pre_clean(self,products):
		"""
		Do mission specific adjustments to get everything to a consistent format

		"""
		
		if self.SC_ID =='MMS4' and np.datetime64(self.StartTime)>np.datetime64('2018-07-07T12:43:00'):
			new_products=[]
			for p in products:
				if p not in ['Ne','Ne_err','Ve','Ve_err','Ve_spintone','Pe','Pe_err','he','he_err','Te_para','Te_perp','Te_tensor','e_omni']:
					new_products.append(p)
			return new_products

		return products


	def clean_data(self):
		"""
		Do mission specific adjustments to get everything to a consistent format

		"""

		##################################################
		#		Magnetospheric MultiScale Mission        #
		##################################################
		if self.SC_ID in [('MMS%d' % i) for i in range(1,5)]:

			if 'B' in self.rawD.keys(): #split B product in components and magnitude
				self.rawD['magB']=self.rawD['B'][3]
				self.rawD['B']=self.rawD['B'][:3]
				self.rawD['tmagB']=self.rawD['tB']
			if 'B_S' in self.rawD.keys(): #split B product in components and magnitude
				self.rawD['magB_S']=self.rawD['B_S'][3]
				self.rawD['B_S']=self.rawD['B_S'][:3]
				self.rawD['tmagB_S']=self.rawD['tB_S']
			if 'sat_pos' in self.rawD.keys(): #split SC position product in components and magnitude
				self.rawD['R']=self.rawD['sat_pos'][3]
				self.rawD['sat_pos']=self.rawD['sat_pos'][:3]
				self.rawD['tR']=self.rawD['tsat_pos']

			for sp in ['i','e']: # Create scalar temperature either from tensor T or from para/perp
				if 'T'+sp+'_tensor' in self.rawD.keys():
					self.rawD['T'+sp]=np.einsum('ii',self.rawD['T'+sp+'_tensor'])/3.
					self.rawD['tT'+sp]=self.rawD['tT'+sp+'_tensor']
					self.units['T'+sp]=self.units['T'+sp+'_tensor']
					for dset in self.labels:
						if 'T'+sp+'_tensor' in dset:
							dset.append('T'+sp)
				if ('T'+sp+'_para' in self.rawD.keys()) and ('T'+sp+'_perp' in self.rawD.keys()) and ('T'+sp not in self.rawD.keys()):
					self.rawD['T'+sp]=(2*self.rawD['T'+sp+'_perp']+self.rawD['T'+sp+'_para'])/3.
					self.rawD['tT'+sp]=self.rawD['tT'+sp+'_perp']
					self.units['T'+sp]=self.units['T'+sp+'_perp']
					for dset in self.labels:
						if 'T'+sp+'_para' in dset:
							dset.append('T'+sp)

		##################################################
		#					OMNI DATA  				     #
		##################################################
		if self.SC_ID=='OMNI':
			if ('Bx'in self.rawD.keys()) & ('By'in self.rawD.keys()) & ('Bz'in self.rawD.keys()):
				self.rawD['B']=np.array([self.rawD['Bx'],self.rawD['By'],self.rawD['Bz']])
				self.rawD['tB']=self.rawD['tBx']
				self.units['B']='nT'
				for dset in self.labels:
					if 'Bx' in dset:
						dset.append('B')
						dset.remove('Bx'); dset.remove('By');dset.remove('Bz')

			if ('Vx'in self.rawD.keys()) & ('Vy'in self.rawD.keys()) & ('Vz'in self.rawD.keys()):
				self.rawD['V']=np.array([self.rawD['Vx'],self.rawD['Vy'],self.rawD['Vz']])
				self.rawD['tV']=self.rawD['tVx']
				self.units['V']='km/s'
				for dset in self.labels:
					if 'Vx' in dset:
						dset.append('V')
						dset.remove('Vx'); dset.remove('Vy');dset.remove('Vz')
		##################################################
		#					Wind DATA  				     #
		##################################################
		if self.SC_ID =='Wind':
			if 'B' in self.rawD.keys():
				self.rawD['magB']=Norm(self.rawD['B'])
				self.rawD['tmagB']=self.rawD['tB']

			if 'B_LR' in self.rawD.keys():
				self.rawD['magB_HR']=Norm(self.rawD['B_LR'])
				self.rawD['tmagB_LR']=self.rawD['tB_LR']

			if ('Vx_G'in self.rawD.keys()) & ('Vy_G'in self.rawD.keys()) & ('Vz_G'in self.rawD.keys()):
				self.rawD['Vi_G']=np.array([self.rawD['Vx_G'],self.rawD['Vy_G'],self.rawD['Vz_G']])
				self.rawD['tVi_G']=self.rawD['tVx_G']
				self.units['Vi_G']='km/s'
				for dset in self.labels:
					if 'Vx_G' in dset:
						dset.append('Vi_G')
						dset.remove('Vx_G'); dset.remove('Vy_G');dset.remove('Vz_G')

		##################################################
		#					Helios DATA  				     #
		##################################################
		if self.SC_ID in ['Helios1','Helios2']:

			if ('Bx'in self.rawD.keys()) & ('By'in self.rawD.keys()) & ('Bz'in self.rawD.keys()):
				self.rawD['B']=np.array([self.rawD['Bx'],self.rawD['By'],self.rawD['Bz']])
				self.rawD['tB']=self.rawD['tBx']
				self.units['B']='nT'
				self.rawD['magB']=Norm(self.rawD['B'])
				self.rawD['tmagB']=self.rawD['tB']
				for dset in self.labels:
					if 'Bx' in dset:
						dset.append('B')
						dset.remove('Bx'); dset.remove('By');dset.remove('Bz')
			if ('Vp'in self.rawD.keys()) & ('Vaz'in self.rawD.keys()) & ('Vel'in self.rawD.keys()):
				self.rawD['Vi']=np.zeros((3,len(self.rawD['Vp'])))

				azim=self.rawD['Vaz']/180*np.pi; elev=self.rawD['Vel']/180*np.pi
				self.rawD['Vi'][0]=self.rawD['Vp']*np.cos(elev)*np.cos(azim)
				self.rawD['Vi'][1]=self.rawD['Vp']*np.cos(elev)*np.sin(azim)
				self.rawD['Vi'][2]=self.rawD['Vp']*np.sin(elev)
				self.rawD['tVi']=self.rawD['tVp']
				self.units['Vi']='km/s'
		##################################################
		#					Ulysses DATA  			     #
		##################################################
		if self.SC_ID=='Ulysses':
			if ('VR'in self.rawD.keys()) & ('VT'in self.rawD.keys()) & ('VN'in self.rawD.keys()):
				self.rawD['Vi']=np.array([self.rawD['VR'],self.rawD['VT'],self.rawD['VN']])
				self.rawD['tVi']=self.rawD['tVR']
				self.units['Vi']='km/s'
		##################################################
		#					SolO DATA  				     #
		##################################################
		if self.SC_ID=='SolO':
			if 'B' in self.rawD.keys():
				self.rawD['magB']=Norm(self.rawD['B'])
				self.rawD['tmagB']=self.rawD['tB']

		##################################################
		#					Maven DATA  				 #
		##################################################
		if self.SC_ID=='Maven':

			if 'B' in self.rawD.keys():
				self.rawD['magB']=Norm(self.rawD['B'])
				self.rawD['tmagB']=self.rawD['tB']

		return

	def remove_spintones(self,species=['e']):

		for sp in species:
			if not self.spintones[sp]:
				self.rawD['V'+sp]-=self.rawD['V'+sp+'_spintone']
				self.spintones[sp]=True

		return
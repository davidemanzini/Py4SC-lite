from Spacecraft.spacecraft_class import spacecraft




import logging
log = logging.getLogger(__name__)

class multiSC():

	def __init__(self,StartTime,EndTime,ID,NSat=4,full_burst=False,download=False):
		self.SC_list=[]
		for i in range(NSat):
			self.SC_list.append(spacecraft(StartTime,EndTime,ID+str(i+1),full_burst,download))
			if full_burst and i==0:
				full_burst=False
				StartTime=self.SC_list[0].StartTime
				EndTime=self.SC_list[0].EndTime

		self.StartTime = self.SC_list[0].StartTime
		self.EndTime   = self.SC_list[0].EndTime
		self.NSat=4
		self.ID=ID

	from MultiSpacecraft.multisc_derivs import curl,div,grad,tens_div


	def interpolate_all(self,t_target):
		for i in range(self.NSat):
			self.SC_list[i].interpolate_all(t_target)
		self.time=t_target
		return

	def interpolate_some(self,t_target,fields_to_interpolate):
		for i in range(self.NSat):
			self.SC_list[i].interpolate_some(t_target,fields_to_interpolate)
		self.time=t_target
		return

	def load_data(self,products=None,append=False,force_download=False):
		for i in range(self.NSat):
			self.SC_list[i].load_data(products,append=append,force_download=force_download)

		return

	def remove_spintones(self,species=['e']):
		for i in range(self.NSat):
			self.SC_list[i].remove_spintones(species)
		return


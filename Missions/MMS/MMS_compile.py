
file=open("MMS_edit.txt",'r')
lines=file.readlines()
file.close()

for i in range(1,5):
	file=open("MMS%d.txt" % i,'w')
	for line in lines:
		file.write( line.replace('*',str(i)))
	file.close()
import numpy as np

## Computes the vectorial volume of a tetrahedron given the positions of 3 edges relative to the 4th one, e.g. (xi-x1,yi-y1,zi-z1) with edge 1 as reference.
## The sign depends on the order in which the edges are given in input
def tetra_vol(dxi,dyi,dzi,dxj,dyj,dzj,dxk,dyk,dzk):
    volume = dxi*(dyj*dzk - dyk*dzj) + dyi*(dzj*dxk - dzk*dxj) + dzi*(dxj*dyk - dxk*dyj)
    return volume*(1./6.)

## Computes the divergence using the "curlometer" technique, given the positions and vector field values of 3 edges relative to the 4th one, e.g. (xi-x1,yi-y1,zi-z1) with edge 1 as reference.
def curlometer_div(dxi,dyi,dzi,dxj,dyj,dzj,dxk,dyk,dzk,duxi,duyi,duzi,duxj,duyj,duzj,duxk,duyk,duzk):
    volume    = tetra_vol(dxi,dyi,dzi,dxj,dyj,dzj,dxk,dyk,dzk)
    cycle_sum = duxi*(dyj*dzk - dyk*dzj) + duyi*(dzj*dxk - dzk*dxj) + duzi*(dxj*dyk - dxk*dyj) \
                + duxj*(dyk*dzi - dyi*dzk) + duyj*(dzk*dxi - dzi*dxk) + duzj*(dxk*dyi - dxi*dyk) \
                + duxk*(dyi*dzj - dyj*dzi) + duyk*(dzi*dxj - dzj*dxi) + duzk*(dxi*dyj - dxj*dyi)
    return cycle_sum*(1./6.)/volume

def curlometer_curl(dxi,dyi,dzi,dxj,dyj,dzj,dxk,dyk,dzk,duxi,duyi,duzi,duxj,duyj,duzj,duxk,duyk,duzk):

    M = np.matrix(([dyi*dzj-dyj*dzi,dyi*dzk-dyk*dzi,dyj*dzk-dyk*dzj],
                   [dzi*dxj-dzj*dxi,dzi*dxk-dzk*dxi,dzj*dxk-dzk*dxj],
                   [dxi*dyj-dxj*dyi,dxi*dyk-dxk*dyi,dxj*dyk-dxk*dyj]))

    rhs = np.matrix([duxi*dxj+duyi*dyj+duzi*dzj-(duxj*dxi+duyj*dyi+duzj*dzi)
                     ,duxi*dxk+duyi*dyk+duzi*dzk-(duxk*dxi+duyk*dyi+duzk*dzi)
                     ,duxj*dxk+duyj*dyk+duzj*dzk-(duxk*dxj+duyk*dyj+duzk*dzj)])

    curl = np.asarray(rhs*M.I)[0]
    return curl[0], curl[1], curl[2]

## Computes the gradient using the "curlometer" technique, given the positions and scalar field values of 3 edges relative to the 4th one, e.g. (xi-x1,yi-y1,zi-z1) with edge 1 as reference.
def curlometer_grad(dxi,dyi,dzi,dxj,dyj,dzj,dxk,dyk,dzk,dei,dej,dek):
    volume    = tetra_vol(dxi,dyi,dzi,dxj,dyj,dzj,dxk,dyk,dzk)

    cycle_sum_x = dei*(dyj*dzk - dyk*dzj) + dej*(dyk*dzi - dyi*dzk) + dek*(dyi*dzj - dyj*dzi)
    cycle_sum_y = dei*(dzj*dxk - dzk*dxj) + dej*(dzk*dxi - dzi*dxk) + dek*(dzi*dxj - dzj*dxi)
    cycle_sum_z = dei*(dxj*dyk - dxk*dyj) + dej*(dxk*dyi - dxi*dyk) + dek*(dxi*dyj - dxj*dyi)

    return cycle_sum_x*(1./6.)/volume, cycle_sum_y*(1./6.)/volume,cycle_sum_z*(1./6.)/volume



def grad(self,field,index=None):
    MMS1=self.SC_list[0];MMS2=self.SC_list[1];MMS3=self.SC_list[2];MMS4=self.SC_list[3]
    grad=np.zeros((3,len(self.time)))
        
        
    for t in range (len(self.time)):
        ## find closest time
        time=self.time[t]; #diff=MMS1.rawD['tsat_pos']-time; ind=np.where(abs(diff)==np.amin(abs(diff)))[0][0]; 
        S2=MMS2.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        S3=MMS3.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        S4=MMS4.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        #print("sats spacing",S2,D.Norm(S2))
            
        if index==None:
            B2=MMS2.D[field][t]-MMS1.D[field][t]
            B3=MMS3.D[field][t]-MMS1.D[field][t]
            B4=MMS4.D[field][t]-MMS1.D[field][t]
        else:
            B2=MMS2.D[field][index,t]-MMS1.D[field][index,t]
            B3=MMS3.D[field][index,t]-MMS1.D[field][index,t]
            B4=MMS4.D[field][index,t]-MMS1.D[field][index,t]

        grad[:,t]=curlometer_grad(S2[0],S2[1],S2[2],S3[0],S3[1],S3[2],S4[0],S4[1],S4[2],B2,B3,B4)
    return grad

def div(self,field):
    MMS1=self.SC_list[0];MMS2=self.SC_list[1];MMS3=self.SC_list[2];MMS4=self.SC_list[3]
    div=np.zeros((len(self.time)))
    for t in range (len(self.time)):
         ## find closest time
        time=self.time[t]; #diff=MMS1.rawD['tsat_pos']-time; ind=np.where(abs(diff)==np.amin(abs(diff)))[0][0]; 
        S2=MMS2.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        S3=MMS3.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        S4=MMS4.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
            
        B2=MMS2.D[field][:,t]-MMS1.D[field][:,t]
        B3=MMS3.D[field][:,t]-MMS1.D[field][:,t]
        B4=MMS4.D[field][:,t]-MMS1.D[field][:,t]
        div[t]=curlometer_div(S2[0],S2[1],S2[2],S3[0],S3[1],S3[2],S4[0],S4[1],S4[2],B2[0],B2[1],B2[2],B3[0],B3[1],B3[2],B4[0],B4[1],B4[2])
    return div

### d_j T_[ij]
def tens_div(self,field):
    MMS1=self.SC_list[0];MMS2=self.SC_list[1];MMS3=self.SC_list[2];MMS4=self.SC_list[3]
    div=np.zeros((3,len(self.time)))
    for t in range (len(self.time)):
        ## find closest time
        time=self.time[t]; #diff=MMS1.rawD['tsat_pos']-time; ind=np.where(abs(diff)==np.amin(abs(diff)))[0][0]; 
        S2=MMS2.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        S3=MMS3.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        S4=MMS4.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        for i in range(0,3):
            B2=MMS2.D[field][i,:,t]-MMS1.D[field][i,:,t]
            B3=MMS3.D[field][i,:,t]-MMS1.D[field][i,:,t]
            B4=MMS4.D[field][i,:,t]-MMS1.D[field][i,:,t]
            div[i,t]=curlometer_div(S2[0],S2[1],S2[2],S3[0],S3[1],S3[2],S4[0],S4[1],S4[2],B2[0],B2[1],B2[2],B3[0],B3[1],B3[2],B4[0],B4[1],B4[2])
    return div

def curl(self,field):
    MMS1=self.SC_list[0];MMS2=self.SC_list[1];MMS3=self.SC_list[2];MMS4=self.SC_list[3]
    Curl=np.zeros((3,len(self.time)))
    for t in range (len(self.time)):
        ## find closest time
        time=self.time[t]; #diff=MMS1.rawD['tsat_pos']-time; ind=np.where(abs(diff)==np.amin(abs(diff)))[0][0]; 
        S2=MMS2.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        S3=MMS3.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
        S4=MMS4.D['sat_pos'][:,t]-MMS1.D['sat_pos'][:,t]
            
        B2=MMS2.D[field][:,t]-MMS1.D[field][:,t]
        B3=MMS3.D[field][:,t]-MMS1.D[field][:,t]
        B4=MMS4.D[field][:,t]-MMS1.D[field][:,t]
        Curl[:,t]=curlometer_curl(S2[0],S2[1],S2[2],S3[0],S3[1],S3[2],S4[0],S4[1],S4[2],B2[0],B2[1],B2[2],B3[0],B3[1],B3[2],B4[0],B4[1],B4[2])
    return Curl
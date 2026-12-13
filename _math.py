import numpy as np
"""
General Purpose Math operations
"""

"""
=================================================
|                                               |
|               Product functions               |
|                                               |
=================================================
"""

## The dot product
# @param a,b vector quantity
# @return the dot product \f$ \mathbf{a}\cdot \mathbf{b}\f$
# 
def Dot(a,b):
    c=np.zeros(np.shape(b[0]))
    c=a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
    return c

## The L2 Norm of a vector 
# @param a vector quantity
# @return the L2 Norm \f$ \sqrt{\mathbf{a}\cdot \mathbf{a}}\f$
# 
def Norm(a):
    return np.sqrt(Dot(a,a))

## Tensor double Contraction
# @param T1,T2 Tensor quantities
# @return the Tensor contraction \f$ A_{ij}B_{ji}\f$
# 
def Tensor_contraction(T1,T2):
    C=np.zeros(np.shape(T1[0,0]))
    for i in range(0,3):
        for j in range(0,3):
            C+=T1[i,j]*T2[j,i]
    return C


## cross product
# @param a,b Vector quantities
# @return the product \f$ \mathbf{a}\times\mathbf{b}\f$
# 
def Cross(a,b,dtype=None):
    c=np.zeros(np.shape(a),dtype=dtype)
    c[0]=a[1]*b[2]-a[2]*b[1]
    c[1]=a[2]*b[0]-a[0]*b[2]
    c[2]=a[0]*b[1]-a[1]*b[0]
    return c


"""
=================================================
|                                               |
|            Matrix operation fun               |
|                                               |
=================================================
"""



def Trace (A):
    C=np.zeros(np.shape(A[0,0]))
    C=A[0,0]+A[1,1]+A[2,2]
    return C

def Detrace(A):
    C=np.zeros(np.shape(A))
    Tr=Trace(A)
    for i in range(0,3):
        for j in range(0,3):
            C[i,j]=A[i,j]
            if i==j:
                C[i,j]+=-Tr/3. 
    return C

    

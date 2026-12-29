from .core import Job
from stage_vine.core import Job as Old
import numpy as np
for i in [0,4,8,13]:
    j=Job(i,11000);o=Old(i,11000)
    for share,d,s in [(.04,0,0),(.02,1,1),(.02,-1,3)]:
        a,_=o.run('DA',0,share=share*(1+abs(d)),schedule=s)
        b,_=j.run('DA',0,share=share,schedule=4 if d else 0,tilt=d)
        assert np.array_equal(np.delete(a,5,1),np.delete(b,5,1))
    print(i,'ok')

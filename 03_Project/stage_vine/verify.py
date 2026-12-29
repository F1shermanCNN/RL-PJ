from .compare import experiment
from .run import *
from decision_aware.core import Job as Old
for i in [0,3,4,8,13]:
    j=Job(i,10001);old=Old(i,10001)
    for m in ['GAE','Disagree','DA']:
        a,_=old.run(m,0);r,_=j.run(m,0)
        cols=[0,1,2,3,4,6]
        assert np.array_equal(a[:,cols],r[:,cols])
    for label,(m,opt) in methods.items():
        t,_=j.run(m,0,**opt)
        u,_=j.run(m,0,**opt,audit=False)
        assert np.array_equal(t[:,cols+[7,11,12]],u[:,cols+[7,11,12]])
        assert np.all(t[:,9]+t[:,10]<=t[:,8]) and np.all(t[:,8]<=t[:,7])
        p=(t[:-1,0]-j.hist)/(120000-j.hist)
        inactive=(p>=opt.get('end',1))|(p<opt.get('begin',0))|(t[:-1,11]>0)
        assert not np.any(np.diff(t[:,2])[inactive])
        if label=='E20':
            k=np.count_nonzero(p<.2)+1
            assert np.array_equal(t[:k,cols],r[:k,cols])
    print(j.name,'ok')


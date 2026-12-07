import numpy as np
from slice_new import point
import importlib.util,sys
spec=importlib.util.spec_from_file_location('m','map_new.py'); m=importlib.util.module_from_spec(spec); sys.argv=['x','0']; 
src=open('map_new.py').read().split("if __name__=='__main__':")[0]; exec(src)
o=point(0.0,-0.002)
for P in (0.0,):
    w,F=F_bands(o,P,4,'Dmov'); print('ds=-0.002 Lambda bands at q=P=0:',1+F[:2])

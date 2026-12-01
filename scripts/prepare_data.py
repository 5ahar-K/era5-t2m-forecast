import os, sys, yaml
from src.data import load_subset

cfg = yaml.safe_load(open(sys.argv[1]))   
ds = load_subset(cfg)                    
os.makedirs("data", exist_ok=True)        
ds.to_netcdf(cfg["data"]["cache"])            
print(ds)
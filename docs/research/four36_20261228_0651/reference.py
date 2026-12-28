from run36 import *
if __name__=='__main__':
 out=[]
 for a,r in refs.items():
  out+=record(a,Path(r['source']),True)
 write(home/'references.csv',out)

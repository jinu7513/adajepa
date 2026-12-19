from env5 import *
check()
sys.path.insert(0,str(F))
for model in ['S7','D7']:
 src=(F/'five4.py').read_text().replace("m=sys.argv[1]","m='"+model+"'").replace("range(int(sys.argv[2]),15,2)","range(15)").replace("p=K/f'H5_","p=out5/f'H5_")
 exec(compile(src,str(X/'five.py'),'exec'),dict(__file__=str(X/'five.py'),out5=H))

import ctypes as c,uuid,sys,os
lib=c.CDLL('libcuda.so.1')
dev=c.c_int();n=c.c_int();buf=c.create_string_buffer(16)
assert lib.cuInit(0)==0 and lib.cuDeviceGetCount(c.byref(n))==0 and n.value==1
assert lib.cuDeviceGet(c.byref(dev),0)==0 and lib.cuDeviceGetUuid(buf,dev)==0
assert 'GPU-'+str(uuid.UUID(bytes=buf.raw))==sys.argv[1]==os.environ['CUDA_VISIBLE_DEVICES']
print('logical cuda:0',sys.argv[1])

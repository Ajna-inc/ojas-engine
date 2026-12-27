import os,sys
for p in sys.argv[1:]:
    if os.path.isdir(p):
        fs=[os.path.join(r,f) for r,_,fl in os.walk(p) for f in fl]
    else: fs=[p]
    for f in fs:
        try:
            fd=os.open(f,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
        except Exception as e: pass

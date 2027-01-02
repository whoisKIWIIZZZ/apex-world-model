"""统计每个客户端向 NVIDIA 驱动发的控制请求种类（strace 原始参数 + 读内存）"""
import collections,os,re,struct,subprocess,sys,time
ps=[p for p in subprocess.run(["pgrep","-u",str(os.getuid()),"-f","r5apex.exe"],capture_output=True,text=True).stdout.split() if len(os.listdir(f"/proc/{p}/task"))>20]
for i,p in enumerate(ps):
    if len(sys.argv)>1 and str(i+1) not in sys.argv[1:]: continue
    out=subprocess.run(["timeout","-s","INT","1.5","strace","-f","-T","-e","trace=ioctl","-p",p],capture_output=True,text=True).stderr
    c=collections.Counter(); t=collections.Counter()
    for m in re.finditer(r"ioctl\((\d+), _IOC\([^)]*?, (0x\w+), (0x\w+), (0x\w+)\), (0x\w+)\).*?<([\d.]+)>",out): c[m[2]+":"+m[3]]+=1; t[m[2]+":"+m[3]]+=float(m[6])
    print(f"{i+1}号 {p}",[(k,n,f"{t[k]:.2f}s") for k,n in c.most_common(5)])
    # 抽样读参数：NVOS54 = hClient,hObject,cmd,flags,params*,size,status
    cmds=collections.Counter(); mem=os.open(f"/proc/{p}/mem",os.O_RDONLY); end=time.time()+1.5
    while time.time()<end:
        for th in os.listdir(f"/proc/{p}/task"):
            try: s=open(f"/proc/{p}/task/{th}/syscall").read().split()
            except OSError: continue
            if s[0]=="16" and s[2]=="0xc020462a":
                try: cmds[hex(struct.unpack("<8I",os.pread(mem,32,int(s[3],16)))[2])]+=1
                except OSError: pass
    print("   抽样 cmd",cmds.most_common(6))

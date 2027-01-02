"""R5Reloaded 专服的 RCON（2.6.52 的格式，帧不加密，只在本机用）。

沙箱内常驻中继：rcon.py serve <socket> <端口> <密码文件>。它只保持一条到专服的连接、从不断开——
RCON 客户端断开时专服会整个退出。本地脚本都连中继，可以随时断开，也可以同时连多个。
使用：r = connect(); r.command("status"); r.script("printt(1)"); for line in r.lines(1): …

专服的帧：b"noCR" + 大端长度 + 信封{1: 头{1: 序号}, 4: 请求}；请求{3: 类型 0 执行 / 1 认证 / 2 要日志, 4: 命令, 5: 参数}。
中继的协议：发 "命令\\t参数\\n"，收到的是专服输出的每一行（发给所有使用者）。"""
import asyncio,os,socket,struct,sys,time
def varint(n):
    n&=(1<<64)-1; o=bytearray()
    while n>127: o.append(n&127|128); n>>=7
    o.append(n); return bytes(o)
def blob(f,b): return varint(f<<3|2)+varint(len(b))+b
def num(f,n): return varint(f<<3)+varint(n)
def parse(b):
    o={}; k=0
    def read():
        nonlocal k; r=s=0
        while True:
            c=b[k]; k+=1; r|=(c&127)<<s; s+=7
            if c<128: return r
    while k<len(b):
        t=read(); kind=t&7
        if kind==0: o[t>>3]=read()
        elif kind==2: n=read(); o[t>>3]=b[k:k+n]; k+=n
        else: n=8 if kind==1 else 4; o[t>>3]=b[k:k+n]; k+=n
    return o
def frame(seq,kind,msg,val=""):
    env=blob(1,num(1,seq))+blob(4,num(1,-1)+num(3,kind)+blob(4,msg.encode())+blob(5,val.encode()))
    return b"noCR"+struct.pack(">I",len(env))+env
async def serve(path,port,key):
    users=set(); ready=asyncio.Event(); server=None; seq=0
    def send(kind,msg,val=""):
        nonlocal seq; seq+=1; server.write(frame(seq,kind,msg,val))
    async def user(r,w):
        await ready.wait(); users.add(w)
        try:
            while line:=await r.readline():
                name,_,args=line.decode().rstrip("\n").partition("\t"); send(0,name,args); await server.drain()
        except (OSError,ValueError): pass
        finally: users.discard(w); w.close()
    if os.path.exists(path): os.unlink(path)
    await asyncio.start_unix_server(user,path,limit=1<<20)
    while True:
        try: r,server=await asyncio.open_connection("::1",int(port)); break
        except OSError: await asyncio.sleep(.5)
    send(1,open(key).read().strip())
    while True:
        n=struct.unpack(">4xI",await r.readexactly(8))[0]; m=parse(parse(await r.readexactly(n)).get(4,b"")); text=m.get(4,b"")
        if not ready.is_set():
            if b"successful" in text: send(2,"","1"); send(0,"script_show_output","2"); ready.set(); print("RCON 已认证",flush=True)  # 不设 2，printt 只进日志文件
            continue
        for w in list(users):
            if w.transport.get_write_buffer_size()>4<<20: users.discard(w); w.close()  # 不收数据的使用者
            else: w.write(text.rstrip(b"\n\0")+b"\n")
class Rcon:
    def __init__(self,path): self.s=socket.socket(socket.AF_UNIX); self.s.settimeout(5); self.s.connect(path); self.buf=b""
    def command(self,name,args=""): self.s.settimeout(5); self.s.sendall(f"{name}\t{args}\n".encode())
    def script(self,code): self.command("script",f"script {code}")
    def lines(self,seconds=1.0):
        end=time.monotonic()+seconds
        while True:
            while b"\n" in self.buf: line,self.buf=self.buf.split(b"\n",1); yield line.decode("utf-8","replace")
            left=end-time.monotonic()
            if left<=0: return
            self.s.settimeout(left)
            try: d=self.s.recv(1<<16)
            except TimeoutError: return
            if not d: raise ConnectionError("RCON 中继断开了")
            self.buf+=d
def connect(folder="/dev/shm/r5r-g1"): return Rcon(folder+"/rcon.sock")
if __name__=="__main__":
    if sys.argv[1]=="serve": asyncio.run(serve(*sys.argv[2:5])); raise SystemExit
    r=connect()
    for c in sys.argv[1:]:
        r.command(c.partition(" ")[0],c); print(">",c[:100]); [print("  ",l[:300]) for l in r.lines(1.2)]

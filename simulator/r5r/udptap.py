"""沙箱内：本机 UDP 转发并记录每个包的方向、长度和开头，用来排查连接。udptap.py <监听端口> <专服端口>"""
import select,socket,sys,time
a,b=map(int,sys.argv[1:3]); front=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); front.bind(("127.0.0.2",a)); peers={}; n=0; t0=time.time()
while True:
    for s in select.select([front,*peers.values()],[],[])[0]:
        try: d,who=s.recvfrom(65535)
        except OSError as e: print(f"{time.time()-t0:.2f} 接收出错 {e}",flush=True); continue
        if s is front:
            if who not in peers: u=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); u.bind((f"127.0.1.{len(peers)+1}",0)); u.setblocking(True); peers[who]=u
            peers[who].sendto(d,("127.0.0.2",b)); way=f"客户端{who[1]}→专服"
        else: front.sendto(d,next(k for k,v in peers.items() if v is s)); way="专服→客户端"
        n+=1
        if n<60: print(f"{time.time()-t0:.2f} {way} {len(d)}B {d[:24].hex()}",flush=True)

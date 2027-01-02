"""沙箱内：按消息里的 slot 把键鼠转给对应客户端的代理（端口 37200+slot）。router.py <socket>"""
import json,os,socket,socketserver,sys
class H(socketserver.StreamRequestHandler):
    def handle(self):
        links={}
        for line in self.rfile:
            n=None
            try:
                n=int(json.loads(line)["slot"])
                if n not in links: links[n]=socket.create_connection(("127.0.0.1",37200+n),timeout=6).makefile("rwb")
                links[n].write(line); links[n].flush(); answer=links[n].readline()
                if not answer: raise OSError("代理已断开")
            except (OSError,ValueError,KeyError) as e:
                links.pop(n,None); answer=json.dumps({"ok":False,"error":repr(e)}).encode()+b"\n"
            self.wfile.write(answer)
class S(socketserver.ThreadingUnixStreamServer): daemon_threads=True
if os.path.exists(sys.argv[1]): os.unlink(sys.argv[1])
S(sys.argv[1],H).serve_forever()

#!/usr/bin/env python3
"""Upload images and run the known-intrinsics Python SfM pipeline."""
import argparse
from email.parser import BytesParser
from email.policy import default
import json, os, subprocess, tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT=Path(__file__).resolve().parents[1]
PAGE='''<!doctype html><meta charset="utf-8"><title>多视图三维重建</title><style>body{font:16px system-ui;background:#10151c;color:#eee;margin:0;display:flex;height:100vh}aside{width:300px;padding:24px;background:#18212c}label,input,button{display:block;margin:12px 0;width:100%;box-sizing:border-box}input,button{padding:10px}canvas{flex:1}#s{white-space:pre-wrap}</style><aside><h2>多视图三维重建</h2><p>上传同一场景照片，输入已知焦距 fx=fy（像素）。</p><label>图像（至少两张）</label><input id="f" type="file" accept="image/*" multiple><label>焦距（像素）</label><input id="k" type="number" min="1"><label>主点 cx（可留空，默认图像中心）</label><input id="x" type="number"><label>主点 cy（可留空，默认图像中心）</label><input id="y" type="number"><button id="b">开始重建</button><div id="s">结果将在此显示。拖动旋转，滚轮缩放。</div></aside><canvas id="c"></canvas><script>let p=[],a=0,z=1,d=null,c=document.querySelector('#c'),g=c.getContext('2d');function draw(){c.width=c.clientWidth;c.height=c.clientHeight;g.fillStyle='#10151c';g.fillRect(0,0,c.width,c.height);if(!p.length)return;let m=Math.max(...p.flat().map(Math.abs),1e-6),s=Math.min(c.width,c.height)*.42/m*z;for(let q of p){let x=q[0]*Math.cos(a)-q[2]*Math.sin(a),y=q[1];g.fillStyle='#89c5ff';g.fillRect(c.width/2+x*s,c.height/2-y*s,2,2)}}new ResizeObserver(draw).observe(c);c.onpointerdown=e=>d=[e.clientX,a];c.onpointermove=e=>{if(d){a=d[1]+(e.clientX-d[0])*.01;draw()}};c.onpointerup=()=>d=null;c.onwheel=e=>{z*=e.deltaY<0?1.1:.9;draw()};document.querySelector('#b').onclick=async()=>{let fs=document.querySelector('#f').files,k=Number(document.querySelector('#k').value),s=document.querySelector('#s');if(fs.length<2||!(k>0)){s.textContent='请选择至少两张图片并输入焦距。';return}let f=new FormData();for(let x of fs)f.append('images',x);f.append('focal',k);if(x.value&&y.value){f.append('cx',x.value);f.append('cy',y.value)}s.textContent='正在重建…';try{let r=await fetch('/reconstruct',{method:'POST',body:f}),v=await r.json();if(!r.ok)throw Error(v.error);p=v.points;draw();s.textContent='完成：注册 '+v.registered_cameras+'/'+v.image_count+' 张图像；'+v.point_count+' 个稀疏三维点。'}catch(e){s.textContent='重建失败：'+e.message}}</script>'''
class H(BaseHTTPRequestHandler):
 output=None
 def do_GET(self):
  b=PAGE.encode();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def log_message(self,*args):pass
 def reply(self,n,obj):
  b=json.dumps(obj).encode();self.send_response(n);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
 def do_POST(self):
  try:
   raw=self.rfile.read(int(self.headers.get('Content-Length',0))); hdr=('Content-Type: '+self.headers['Content-Type']+'\r\nMIME-Version: 1.0\r\n\r\n').encode();msg=BytesParser(policy=default).parsebytes(hdr+raw);fields={};files=[]
   for part in msg.iter_parts():
    name=part.get_param('name',header='content-disposition');fn=part.get_filename()
    if fn and Path(fn).suffix.lower() in ('.jpg','.jpeg','.png','.tif','.tiff'):files.append((fn,part.get_payload(decode=True)))
    elif name:fields[name]=part.get_content()
   if len(files)<2:raise ValueError('请上传至少两张 JPG/PNG/TIFF 图片')
   with tempfile.TemporaryDirectory() as td:
    im=Path(td)/'images';im.mkdir()
    for i,(fn,data) in enumerate(files):(im/(str(i).zfill(5)+Path(fn).suffix.lower())).write_bytes(data)
    cmd=['python3',str(ROOT/'scripts/python_ac_sfm.py'),str(im),str(self.output),'--focal',fields['focal'],'--fixed-focal']
    if fields.get('cx') and fields.get('cy'):cmd+=['--principal-point',fields['cx'],fields['cy']]
    run=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True,timeout=3600)
    if run.returncode:raise RuntimeError((run.stderr or run.stdout)[-2500:])
   pts=[];f=open(self.output/'cloud.ply')
   for line in f:
    if line.strip()=='end_header':break
   for line in f:
    v=line.split()
    if len(v)>=3:pts.append([float(v[0]),float(v[1]),float(v[2])])
   state=json.loads((self.output/'status.json').read_text());self.reply(200,{'points':pts,'point_count':len(pts),'registered_cameras':state['registered_cameras'],'image_count':len(files)})
  except Exception as e:self.reply(400,{'error':str(e)})
def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=int(os.environ.get('PORT',8000)));p.add_argument('--bind',default='0.0.0.0');p.add_argument('--output',type=Path,default=ROOT/'results/python_sfm_upload');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);H.output=a.output;print('Open http://%s:%d'%(a.bind,a.port),flush=True);ThreadingHTTPServer((a.bind,a.port),H).serve_forever()
if __name__=='__main__':main()

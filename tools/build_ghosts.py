"""유령·모차르트 모델 제작 (Blender 파이썬 모듈 bpy 사용)
  준비: pip install bpy numpy scipy scikit-image pillow
  실행: python tools/build_ghosts.py ghost|doll 작업폴더 부위   (부위: head arm body leg, leg 는 doll 만. 여러 개를 동시에 돌려도 된다)
        python tools/build_ghosts.py inject 작업폴더   (index.html 의 GHOST_ASSETS 줄을 바꾼다)
  정밀 모델(거리함수 조각 + 천 시뮬레이션) → 가벼운 모델에 노멀·음영·색을 굽는다. 좌표는 게임과 같다(y 위, +z 앞)."""
import sys,os,json,base64,re
import numpy as np
KIND,OUT=sys.argv[1],os.path.abspath(sys.argv[2]); os.makedirs(OUT,exist_ok=True)
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def inject():
    from PIL import Image
    A={}
    for k in('ghost','doll'):
        col=np.zeros((1024,1024,4),'f4'); nrm=np.zeros((1024,1024,3),'f4'); nrm[:]=(.5,.5,1); A[k]=dict(mesh={})
        for part in('head','arm','body','leg')[:3 if k=='ghost' else 4]:
            z=np.load(f'{OUT}/{k}_{part}.npz'); m=z['mask']; col[m]=z['col'][m]; nrm[m]=z['nrm'][m]; A[k]['mesh'].update(json.loads(str(z['mesh'])))
        col[...,:3]=np.clip(col[...,:3],0,1)**.72   # 게임은 감마 보정 없이 곱하므로 미리 밝혀 둔다
        Image.fromarray((col[::-1]*255).round().astype('u1'),'RGBA').save(f'{OUT}/{k}_col.png'); Image.fromarray((np.clip(nrm[::-1],0,1)*255).round().astype('u1')).save(f'{OUT}/{k}_nrm.png')
        for t,q in(('col',84),('nrm',88)):
            im=Image.open(f'{OUT}/{k}_{t}.png'); f=f'{OUT}/{k}_{t}.webp'; im.save(f,quality=q,method=6,exact=True)
            A[k][t]='data:image/webp;base64,'+base64.b64encode(open(f,'rb').read()).decode()
    p=f'{ROOT}/index.html'; s=open(p,encoding='utf8').read()
    s,n=re.subn(r'const GHOST_ASSETS=.*',lambda m:'const GHOST_ASSETS='+json.dumps(A,separators=(',',':'))+';',s); assert n==1
    open(p,'w',encoding='utf8').write(s); print('index.html',len(s)//1024,'KB')
if KIND=='inject': inject(); sys.exit()

import bpy
from scipy.ndimage import map_coordinates,gaussian_filter
from skimage.measure import marching_cubes
rng=np.random.default_rng(7)
DOLL=KIND=='doll'
sst=lambda a,b,v:(lambda t:t*t*(3-2*t))(np.clip((v-a)/(b-a),0,1))
mix=lambda a,b,t:a+(b-a)*t
_lat=rng.random((32,32,32)).astype(np.float32)
def noise(p,f,o=4,seed=0):
    """3차원 프랙탈 노이즈, 대략 -1~1"""
    r=0;a=1;tot=0
    for i in range(o):
        q=(p*f*2**i+seed*7.31+i*3.7).T%32; r=r+a*(map_coordinates(_lat,q,order=1 if o>5 else 3,mode='grid-wrap')*2-1); tot+=a; a*=.5
    return r/tot*1.6
ridge=lambda p,f,o=3,seed=0:1-np.abs(noise(p,f,o,seed))

# ---------- 거리함수 ----------
class Field:
    def __init__(s,lo,hi,h):
        s.lo=np.array(lo,np.float32);s.h=h
        s.X,s.Y,s.Z=np.meshgrid(*[np.arange(a,b,h,dtype=np.float32) for a,b in zip(lo,hi)],indexing='ij'); s.d=np.full(s.X.shape,9,np.float32)
    def ell(s,c,r):
        k=np.sqrt(((s.X-c[0])/r[0])**2+((s.Y-c[1])/r[1])**2+((s.Z-c[2])/r[2])**2); return (k-1)*min(r)
    def cap(s,a,b,r,r2=None):
        a=np.array(a,np.float32);b=np.array(b,np.float32);v=b-a;t=np.clip(((s.X-a[0])*v[0]+(s.Y-a[1])*v[1]+(s.Z-a[2])*v[2])/max(1e-9,v@v),0,1)
        return np.sqrt((s.X-a[0]-t*v[0])**2+(s.Y-a[1]-t*v[1])**2+(s.Z-a[2]-t*v[2])**2)-(r if r2 is None else r+(r2-r)*t)
    def add(s,e,k=.01): h=np.maximum(k-np.abs(s.d-e),0)/k; s.d=np.minimum(s.d,e)-h*h*k*.25
    def sub(s,e,k=.006): e=-e;h=np.maximum(k-np.abs(s.d-e),0)/k; s.d=np.maximum(s.d,e)+h*h*k*.25
    def mesh(s):
        v,f,n,_=marching_cubes(np.pad(s.d,1,constant_values=.05),0); return (v-1)*s.h+s.lo,f.copy()

def new_obj(name,v,f,col=None,uv=None):
    m=bpy.data.meshes.new(name); m.vertices.add(len(v)); m.vertices.foreach_set('co',np.asarray(v,np.float32).ravel())
    f=np.asarray(f,np.int32);k=f.shape[1]; m.loops.add(f.size); m.loops.foreach_set('vertex_index',f.ravel()); m.polygons.add(len(f)); m.polygons.foreach_set('loop_start',np.arange(0,f.size,k,dtype=np.int32))
    m.update(calc_edges=True); m.validate()
    if uv is not None: m.uv_layers.new(name='UVMap').data.foreach_set('uv',np.asarray(uv,np.float32)[f.ravel()].ravel())
    if col is not None:
        c=m.color_attributes.new('Col','FLOAT_COLOR','POINT'); c.data.foreach_set('color',np.c_[np.clip(col,0,1),np.ones(len(col))].astype(np.float32).ravel())
    m.shade_smooth(); o=bpy.data.objects.new(name,m); bpy.context.collection.objects.link(o); return o
def vnormals(o): n=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('normal',n) if hasattr(o.data.vertices[0],'normal') else o.data.vertex_normals.foreach_get('vector',n); return n.reshape(-1,3)
def coords(o): v=np.empty(len(o.data.vertices)*3,np.float32); o.data.vertices.foreach_get('co',v); return v.reshape(-1,3)
def setco(o,v): o.data.vertices.foreach_set('co',np.asarray(v,np.float32).ravel()); o.data.update()
def active(o,*sel):
    bpy.ops.object.select_all(action='DESELECT')
    for s in sel:s.select_set(True)
    o.select_set(True); bpy.context.view_layer.objects.active=o
def lowpoly(o,tris,proj):
    l=o.copy(); l.data=o.data.copy(); bpy.context.collection.objects.link(l); active(l)
    m=l.modifiers.new('d','DECIMATE'); m.ratio=min(1,tris/len(l.data.polygons)); bpy.ops.object.modifier_apply(modifier='d')
    me=l.data; F=np.empty(len(me.polygons)*3,np.int32); me.loops.foreach_get('vertex_index',F); F=F.reshape(-1,3); v=coords(l); fn=np.cross(v[F[:,1]]-v[F[:,0]],v[F[:,2]]-v[F[:,0]])
    if proj=='sphere':   # 얼굴 쪽을 넓게 쓰는 구면 펼침. 겉에서 안 보이는 안쪽 면은 검은 점 하나로 모은다
        q=v/[.11,.2,.13]; th=np.arctan2(q[:,0],q[:,2])/np.pi; la=np.arcsin(np.clip(q[:,1]/np.linalg.norm(q,axis=1),-1,1))/np.pi+.5; T=th[F]; T=np.where((T.max(1)-T.min(1)>1)[:,None]&(T<0),T+2,T)
        uv=np.stack([.5+.45*np.sign(T)*np.abs(T)**.72,.06+.92*la[F]],-1)
        from mathutils.bvhtree import BVHTree
        bv=BVHTree.FromPolygons(v.tolist(),F.tolist()); ce=v[F].mean(1); d=ce/[.11,.2,.13]; d/=np.linalg.norm(d,axis=1,keepdims=True); d=d*[.11,.2,.13]; d/=np.linalg.norm(d,axis=1,keepdims=True)
        hid=np.array([bv.ray_cast((c+k*.0015).tolist(),k.tolist(),.4)[0] is not None for c,k in zip(ce,d)])|((fn*d).sum(1)<0); uv[hid]=.01
    else:                # 앞·뒤(다리는 좌·우) 두 장으로 펼침
        ax,ho=(2,0) if proj!='x' else (0,2); lo,hi=v.min(0),v.max(0); q=(v-lo)/(hi-lo); U=q[F][...,ho]*.94+.03; V=q[F][...,1]*.96+.02; bk=(fn[:,ax]<0)[:,None]
        uv=np.stack([U,np.where(bk,V*.5,V*.5+.5)],-1) if proj=='stack' else np.stack([np.where(bk,U*.5+.5,U*.5),V],-1)
    me.uv_layers.new(name='UVMap').data.foreach_set('uv',uv.astype(np.float32).ravel())
    return l

# ---------- 굽기 ----------
S=bpy.context.scene; bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
S.render.engine='CYCLES'; S.cycles.device='CPU'; S.gravity=(0,-9.8,0)
AT=1024; ATLAS=np.zeros((AT,AT,4),np.float32); NRM=np.zeros((AT,AT,3),np.float32); NRM[...]=(.5,.5,1); PACK={}; MASK=np.zeros((AT,AT),bool)
def bake(low,high,w,h,kind,ext=.012,samples=1):
    img=bpy.data.images.new('b',w,h,float_buffer=True,is_data=True); mt=bpy.data.materials.new('low'); mt.use_nodes=True; nt=mt.node_tree; n=nt.nodes.new('ShaderNodeTexImage'); n.image=img; nt.nodes.active=n
    low.data.materials.clear(); low.data.materials.append(mt)
    if high is not None:
        mh=bpy.data.materials.new('high'); mh.use_nodes=True; t=mh.node_tree; t.nodes.clear(); a=t.nodes.new('ShaderNodeVertexColor'); a.layer_name='Col'; e=t.nodes.new('ShaderNodeEmission'); u=t.nodes.new('ShaderNodeOutputMaterial'); t.links.new(a.outputs[0],e.inputs[0]); t.links.new(e.outputs[0],u.inputs[0])
        high.data.materials.clear(); high.data.materials.append(mh)
    S.cycles.samples=samples; active(low,*([high] if high is not None else []))
    bpy.ops.object.bake(type=kind,use_selected_to_active=high is not None,cage_extrusion=ext,max_ray_distance=ext*2.5,margin=6)
    a=np.empty(w*h*4,np.float32); img.pixels.foreach_get(a); return a.reshape(h,w,4)[...,:3]
def place(rect,col,nrm,alpha=None):
    x,y,w,h=rect; MASK[y:y+h,x:x+w]=True; ATLAS[y:y+h,x:x+w,:3]=col; ATLAS[y:y+h,x:x+w,3]=1 if alpha is None else alpha; NRM[y:y+h,x:x+w]=nrm   # y 는 아래에서부터
def b64(a): return base64.b64encode(a.tobytes()).decode()
def export(name,o,rect,aw):
    m=o.data; m.calc_loop_triangles(); L=np.empty(len(m.loop_triangles)*3,np.int32); m.loop_triangles.foreach_get('loops',L); vi=np.empty(len(m.loops),np.int32); m.loops.foreach_get('vertex_index',vi)
    uv=np.empty(len(m.loops)*2,np.float32); m.uv_layers[0].data.foreach_get('uv',uv); uv=uv.reshape(-1,2); v,n=coords(o),vnormals(o)
    x,y,w,h=rect; U=np.round((np.clip(uv,0,1)*[w,h]+[x,y])/AT*65535).astype(np.int64); key=np.c_[vi,U][L]; uq,inv=np.unique(key,axis=0,return_inverse=True); q=uq[:,0]
    p=v[q]; lo,hi=p.min(0),p.max(0); W=aw(p,uq[:,1:]/65535*AT); assert len(uq)<65536
    PACK[name]=dict(n=len(uq),lo=lo.round(5).tolist(),sz=(hi-lo).round(5).tolist(),p=b64(np.round((p-lo)/(hi-lo)*65535).astype('<u2')),u=b64(uq[:,1:].astype('<u2')),
      r=b64(np.round(n[q]*127).astype('i1')),w=b64(np.round(np.clip(W/1.5,0,1)*255).astype('u1')),i=b64(inv.ravel().astype('<u2'))); print(name,'verts',len(uq),'tris',len(L)//3,flush=True)
def bake_part(name,high,tris,rect,aw,ext=.012,aopow=1.3,proj='z'):
    low=lowpoly(high,tris,proj); w,h=rect[2:]
    n=bake(low,high,w,h,'NORMAL',ext); c=bake(low,high,w,h,'EMIT',ext); high.hide_render=True
    ao=bake_ao(low,high,w,h,ext); place(rect,c*(.12+.88*ao**aopow),n); export(name,low,rect,aw); high.hide_render=True; low.hide_render=True; return low
def bake_ao(low,high,w,h,ext):
    high.hide_render=False; low.visible_shadow=low.visible_diffuse=low.visible_glossy=False; S.world=S.world or bpy.data.worlds.new('w'); S.world.light_settings.distance=.12; return bake(low,high,w,h,'AO',ext,28)
# 틈새 어둡기: 노멀 방향으로 흐린 거리장과 비교
def cavity(F,v,s=4):
    g=gaussian_filter(F.d.clip(-.02,.02),s); return map_coordinates(g,((v-F.lo)/F.h).T,order=1,mode='nearest')
RECT=dict(head=(0,512,512,512),arm=(512,512,256,512),torso=(768,512,256,512),cloth=(0,0,768,512),hair=(768,0,256,512))
if DOLL: RECT.update(torso=(768,768,256,256),leg=(768,512,256,256))

# ========== 머리 ==========
def head():
    F=Field((-.15,-.23,-.18),(.15,.2,.19),.0016); E,C=F.ell,F.cap
    if not DOLL:
        F.add(E((0,.05,-.02),(.103,.12,.13)));F.add(E((0,-.045,.02),(.076,.115,.1)),.05)
        for e in(-1,1):
            F.add(C((e*.046,-.022,.1),(e*.088,-.008,.02),.013,.011),.022); F.add(C((e*.016,.043,.118),(e*.072,.052,.088),.012,.009),.02)   # 광대·눈썹뼈
            F.add(C((e*.012,-.163,.082),(e*.066,-.098,.0),.016,.013),.03); F.add(C((e*.066,-.098,0),(e*.08,-.005,-.005),.013,.01),.02)     # 턱뼈
            F.sub(E((e*.07,-.075,.062),(.02,.042,.04)),.035); F.sub(E((e*.098,.03,.055),(.012,.035,.035)),.03)                             # 꺼진 볼·관자놀이
            F.sub(E((e*.04,.013,.115),(.0275,.0235,.05)),.012)                                                                          # 눈구멍
            F.sub(E((e*.0095,-.043,.125),(.0068,.017,.03)),.006); F.add(E((e*.108,-.01,-.02),(.007,.026,.015)),.012)
        F.add(C((0,.035,.114),(0,-.012,.128),.0085,.0075),.016); F.add(E((0,-.17,.082),(.024,.016,.017)),.02)
        F.sub(E((0,-.103,.1),(.036,.034,.075)),.009)
    else:
        F.add(E((0,.045,-.02),(.112,.125,.135)));F.add(E((0,-.05,.022),(.091,.125,.105)),.06); F.add(E((0,-.158,.08),(.026,.02,.022)),.035)
        for e in(-1,1):
            F.add(E((e*.055,-.045,.085),(.03,.028,.03)),.03); F.add(C((e*.018,.05,.119),(e*.068,.058,.092),.007,.005),.025)
            F.sub(E((e*.041,.012,.12),(.027,.0195,.045)),.008); F.add(E((e*.112,-.01,-.02),(.008,.026,.016)),.012)
        F.add(C((0,.03,.118),(0,-.022,.14),.007,.009),.014); F.add(E((0,-.027,.142),(.011,.008,.009)),.008)
        # 귀까지 찢어진 웃음: 초승달 모양으로 도려낸다
        up=-.098+4.6*F.X**2; lo=-.142+9.2*F.X**2; F.sub(np.maximum(np.maximum(F.Y-up,lo-F.Y),np.maximum(.02-F.Z,np.abs(F.X)-.082))*.75,.004)
        F.sub(E((.052,.128,.075),(.03,.024,.05))+.004*np.sin(F.X*190)*np.sin(F.Y*230),.003)                                              # 깨져 나간 이마
    tid=[]
    N=15 if DOLL else 9
    for row in(0,1):
        for i in range(N):
            u=(i-(N-1)/2)/((N-1)/2); J=rng.random(4)
            if not DOLL and J[0]<.14: continue
            if DOLL: x=u*.066; top=-.094+4.6*x*x if row==0 else -.146+9.2*x*x; z=.112-6.8*x*x; l=(.021 if row==0 else .017)*(1-abs(u)*.6); r=.0043
            else: x=u*.029; top=-.07-.006*u*u if row==0 else -.136+.006*u*u; z=.112-14*x*x; l=.015+.012*J[1]; r=.0036
            s=-1 if row==0 else 1; b=(x+(J[2]-.5)*.004*(not DOLL),top+s*l,z+.002)
            e=C((x,top,z-.003),b,r,r*(.8 if DOLL else .35)); F.add(e,.0015); tid.append((x,(top+b[1])/2,z,l,r))
    if not DOLL:
        for i in range(7): x=(rng.random()-.5)*.06; F.add(C((x,-.068,.107-9*x*x),(x+(rng.random()-.5)*.02,-.14,.1-9*x*x),.0013,.0009),.004)   # 입을 가로지르는 힘줄
    v,f=F.mesh(); o=new_obj('head',v,f); n=vnormals(o); x,y,z=v.T; cav=cavity(F,v)
    teeth=np.zeros(len(v))
    for t in tid: teeth=np.maximum(teeth,(np.abs(x-t[0])<t[4]*1.35)&(np.abs(y-t[1])<t[3]*.62)&(np.abs(z-t[2])<.011))
    ex=np.abs(x)-.04; eye=np.hypot(ex/.03,(y-.013)/.026); front=sst(.0,.06,z); socket=(eye<1.25)&(z<.112)&(z>.03)
    if not DOLL:
        a1=np.arctan2(y-.013,ex); w1=np.sin(eye*17+3*noise(v,22))*np.exp(-((eye-1.7)/.7)**2)*front                                       # 눈가 잔주름
        a2=np.arctan2(x,-(y+.1)); rm=np.hypot(x/.036,(y+.103)/.036); w2=np.sin(a2*26+4*noise(v,18,3,2))*np.exp(-((rm-1.45)/.5)**2)*front      # 입가로 당겨진 주름
        w3=np.sin(y*330+5*noise(v,14,3,5))*sst(.06,.085,y)*front; vein=np.clip(ridge(v,17,3,3)-.9,0,.1)*10
        disp=.0011*w1+.0016*w2+.0007*w3+.0032*noise(v,26,4)+.0011*noise(v,110,3,1)+.0016*vein-.0022*np.clip(noise(v,48,3,8)-.5,0,1)
        setco(o,v+n*(disp*(1-.8*teeth))[:,None])
        m=noise(v,20,4,4)[:,None]; c=mix(np.array([.60,.585,.54]),np.array([.36,.35,.36]),sst(-.5,.9,m)); c=mix(c,np.array([.42,.30,.30]),.5*sst(.2,.9,noise(v,34,3,6))[:,None])
        c*=(1+.22*np.clip(disp/.003,-1.6,1))[:,None]; c=mix(c,np.array([.17,.12,.17]),(.55*vein*front)[:,None]); c*=(1-.55*sst(.0,.012,cav))[:,None] if False else 1
        c*=(1-.62*np.exp(-((eye-1)/.55)**2)*front)[:,None]; tear=0
        for i in range(9): e=rng.choice([-1,1]);tx=e*(.026+.03*rng.random());L=.05+.12*rng.random();wd=.0016+.0022*rng.random(); tear=np.maximum(tear,np.exp(-((x-tx-.004*np.sin(y*60+i))/wd)**2)*(y<.005)*sst(-L-.02,-L+.02,y)*front)
        c=mix(c,np.array([.018,.012,.016]),(.93*tear)[:,None]); c*=(1-.75*np.exp(-((rm-.9)/.28)**2)*front)[:,None]
        c=np.where((teeth>0)[:,None],np.array([.52,.45,.30])*(1-.75*np.clip((np.abs(y+.103)-.012)/.022,0,1))[:,None]*(1+.3*noise(v,150,2))[:,None],c)
        c=np.where((socket|((rm<1.02)&(z<.098)&(z>-.0)&(teeth==0)))[:,None],np.array([.012,.008,.01]),c)
    else:
        q=v*1.; q=q+.01*np.stack([noise(v,30,3,i) for i in range(3)],1); pts=np.array([[.05,.12,.09],[.02,.09,.12],[.075,.08,.09],[.03,.14,.06],[.09,.12,.03],[.0,.12,.1],[.06,.05,.11],[.1,.05,.04],[-.06,.09,.09],[-.03,.13,.07],[-.09,.03,.05],[-.05,-.05,.1],[-.09,-.06,.04],[.08,-.02,.08],[.02,.0,.14],[.06,-.08,.08],[-.02,.05,.12],[-.1,.1,0],[0,-.16,.08]])
        D=np.sort(np.linalg.norm(q[:,None]-pts[None],axis=2),axis=1); edge=D[:,1]-D[:,0]; amt=np.clip(1.25-np.linalg.norm(v-[.05,.1,.09],axis=1)/.17,0,1)+.35*(noise(v,14,2,9)>.35); crack=np.exp(-(edge/.0013)**2)*np.clip(amt*1.6,0,1)
        disp=-.0035*crack+.00035*noise(v,60,3); setco(o,v+n*(disp*(1-teeth))[:,None])
        c=np.ones((len(v),3))*[.66,.63,.57]; c*=(1+.05*noise(v,30,4))[:,None]; craz=np.exp(-((ridge(v,55,2,5)-1)/.012)**2); c*=(1-.22*craz)[:,None]
        ch=np.exp(-((np.abs(x)-.058)/.021)**2-((y+.042)/.019)**2)*front; c=mix(c,np.array([.55,.13,.14]),(.6*ch)[:,None])
        br=np.exp(-((y-(.066+.016*np.sin(np.clip((np.abs(x)-.012)/.07,0,1)*np.pi*.8)))/.0032)**2)*(np.abs(x)>.014)*(np.abs(x)<.078)*front; c=mix(c,np.array([.05,.03,.03]),(.92*br)[:,None])
        c=mix(c,np.array([.05,.02,.025]),(.85*np.exp(-((eye-1.02)/.2)**2)*front)[:,None]); tear=0
        for e,dx,L,wd in((1,0,.15,.0035),(1,.012,.07,.002),(-1,0,.17,.0032),(-1,-.012,.1,.0022),(1,-.013,.045,.0015)): tear=np.maximum(tear,np.exp(-((x-e*.041-dx-.0025*np.sin(y*70+dx*90))/wd)**2)*(y<.005)*sst(-L-.02,-L+.01,y)*front)
        c=mix(c,np.array([.085,.008,.012]),(.95*tear)[:,None]); c=mix(c,np.array([.04,.02,.02]),(crack*.95)[:,None])
        c=np.where((teeth>0)[:,None],np.array([.60,.53,.36])*(1+.2*noise(v,120,2))[:,None],c); inm=(y<-.09+4.6*x*x)&(y>-.147+9.2*x*x)&(np.abs(x)<.086)&(teeth==0)&(z<.108-5.5*x*x)&(z>0)
        hole=(np.linalg.norm((v-[.052,.128,.075])/[.032,.026,.052],axis=1)<1.02)
        c=np.where((socket|inm|hole)[:,None],np.array([.012,.006,.007]),c)
        lip=np.minimum(np.abs(y-(-.098+4.6*x*x)),np.abs(y-(-.142+9.2*x*x))); c=np.where(((teeth==0)&~inm)[:,None],mix(c,np.array([.30,.02,.03]),(.85*np.exp(-(lip/.0035)**2)*(np.abs(x)<.082)*front)[:,None]),c)
    new_c=o.data.color_attributes.new('Col','FLOAT_COLOR','POINT'); new_c.data.foreach_set('color',np.c_[np.clip(c,0,1),np.ones(len(c))].astype(np.float32).ravel())
    def aw(p,uv):
        X,Y,Z=p.T; mid=-.12+7*X*X if DOLL else -.103+0*X; return np.c_[sst(.006,-.012,Y-mid)*sst(-.06,.02,Z),0*X,np.full(len(p),1.5)]
    bake_part('head',o,4600,RECT['head'],aw,.008,proj='sphere'); ATLAS[512:523,0:12,:3]=.004; NRM[512:523,0:12]=(.5,.5,1)

# ========== 팔 (오른팔 기준, 어깨가 원점) ==========
def arm():
    L,FI=(.74,.34) if DOLL else (.66,.24); F=Field((-.09,-L-.12-FI,-.07),(.12,.05,.13),.0019 if not DOLL else .0021); C,E=F.cap,F.ell; el=(.03,-L*.48,-.02); w=(.02,-L,.05)
    if DOLL:
        F.add(C((0,0,0),(.028,-L*.45,-.018),.03,.022),.004);F.add(E(el,(.026,)*3),.0015);F.add(C((.03,-L*.52,-.014),(.021,-L+.022,.047),.024,.015),.0015);F.add(E(w,(.0165,)*3),.0015)
    else:
        F.add(C((0,0,0),el,.021,.0125));F.add(C((.008,-.05,.008),(.026,-L*.36,-.002),.013,.007),.015);F.add(E(el,(.019,.024,.019)),.015)
        F.add(C(el,w,.0105,.008),.01);F.add(C((.042,-L*.5,-.012),(.031,-L+.01,.048),.0085,.0075),.012);F.add(C((.022,-L*.5,-.005),(.012,-L+.02,.056),.006,.0035),.006);F.add(E((.02,-L+.005,.048),(.018,.013,.013)),.012)
    wx,wy,wz=w; nails=[]
    if DOLL:F.add(E((wx,wy-.05,wz+.008),(.029,.042,.014)),.003)
    for i in range(5):
        th=i==4; l=FI*(.62 if th else [.86,1,.96,.78][i]); u=-.026 if th else (i-1.5)*.0175; y0=wy-(.04 if th else .085); sp=-.05 if th else (i-1.5)*.022
        P=[(wx+u,y0,wz+.012),(wx+u+sp*.5,y0-l*.38,wz+.036),(wx+u+sp,y0-l*.72,wz+.03),(wx+u+sp,y0-l,wz-.016)]
        if DOLL:
            for a,b,r1,r2 in((0,1,.0088,.0072),(1,2,.0072,.006),(2,3,.006,.0016)):F.add(C(P[a],P[b],r1,r2),.001)
            for a,r in((0,.0108),(1,.0095),(2,.008)):F.add(E(P[a],(r,)*3),.0008)
        else:
            F.add(C((wx+u*.35,wy-.008,wz),P[0],.0052,.0058),.008);F.add(C(P[0],P[1],.0052,.0048),.006);F.add(C(P[1],P[2],.0048,.004),.005);F.add(C(P[2],P[3],.0042,.0011),.003)
            for a,r in((0,.0092),(1,.0082),(2,.0066)):F.add(E(P[a],(r,r*1.15,r)),.006)
        nails.append((P[2],P[3]))
    v,f=F.mesh(); o=new_obj('arm',v,f); n=vnormals(o); x,y,z=v.T; tip=np.zeros(len(v))
    for a,b in nails:
        a,b=np.array(a),np.array(b); t=((v-a)@(b-a))/((b-a)@(b-a)); d=np.linalg.norm(v-a-t[:,None]*(b-a),axis=1); tip=np.maximum(tip,(d<.012)*sst(.15,.7,t))
    if DOLL: disp=-.002*np.exp(-((ridge(v,9,2,2)-1)/.016)**2); c=np.ones((len(v),3))*[.62,.59,.53]*(1+.05*noise(v,30,3))[:,None]; c=mix(c,np.array([.04,.025,.025]),(np.clip(-disp/.002,0,1)*.9)[:,None])
    else:
        ten=np.sin(np.arctan2(x-.02,z-.03)*7+3*noise(v*[1,.2,1],20,3)); disp=.0009*ten+.0016*noise(v*[1,.45,1],45,4)+.0007*noise(v,150,2,1); m=noise(v,18,4,4)[:,None]
        c=mix(np.array([.55,.53,.48]),np.array([.30,.28,.30]),sst(-.4,.9,m))*(1+.35*np.clip(disp/.002,-1.5,1))[:,None]; c*=(1-.55*sst(-L+.03,-L-.12,y))[:,None]
    c=mix(c,np.array([.035,.025,.028]),(tip*.93)[:,None]); setco(o,v+n*disp[:,None]); a=o.data.color_attributes.new('Col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',np.c_[np.clip(c,0,1),np.ones(len(c))].astype(np.float32).ravel())
    bake_part('arm',o,2000,RECT['arm'],lambda p,u:np.c_[0*p[:,0],0*p[:,0],np.full(len(p),1.5)],.006)

# ========== 몸통 ==========
def torso():
    F=Field((-.24,.8 if DOLL else .85,-.14),(.24,1.7,.17),.0024); C,E=F.cap,F.ell
    if DOLL:
        F.add(E((0,1.2,0),(.135,.26,.092)));F.add(E((0,.92,0),(.115,.13,.09)),.05);F.add(C((-.13,1.37,0),(.13,1.37,0),.045),.05);F.add(C((0,1.4,-.01),(0,1.66,.02),.034),.02)
        for j in range(5):   # 레이스 크라바트
            y0=1.5-j*.052; w=.04+.011*j; F.add(np.maximum(np.maximum(np.abs(F.X)-w,np.abs(F.Y-y0+.03+.008*np.sin(F.X*170+j*2))-.034),np.abs(F.Z-(.082+.009*j+.16*(y0-F.Y)+.008*np.sin(F.X*150+j*1.7)))-.0028),.002)
        for i in range(5): F.add(E((0,1.2-i*.062,.1-i*.002),(.0115,.0115,.008)),.002)
    else:
        F.add(E((0,1.24,-.005),(.128,.22,.082)));F.add(E((0,.95,-.01),(.085,.14,.055)),.05);F.sub(E((0,1.02,.095),(.09,.09,.05)),.06)
        for e in(-1,1):
            F.add(C((e*.012,1.425,.062),(e*.17,1.44,.0),.0115,.013),.018);F.add(E((e*.185,1.405,0),(.034,.04,.034)),.03);F.sub(E((e*.05,1.468,.045),(.036,.026,.03)),.025)
            F.add(C((e*.05,1.64,.0),(e*.016,1.43,.066),.0085,.007),.01);F.add(C((e*.04,1.62,-.03),(e*.12,1.44,-.02),.013,.012),.02)
        F.add(C((0,1.4,-.03),(0,1.68,.0),.026,.028),.02);F.add(C((0,1.44,.03),(0,1.62,.045),.012,.013),.012)
        for i in range(7):   # 가죽만 남은 갈비뼈
            y0=1.395-i*.045; w=.118-.0045*abs(i-3)
            for e in(-1,1):
                P=[(e*w*np.sin(t),y0+.036*np.sin(t*1.25)-.055*max(0,t-1.3),.079*np.cos(t)+.004) for t in np.linspace(.12,2.6,9)]
                for a,b in zip(P,P[1:]):F.add(C(a,b,.0068),.008)
        F.add(C((0,1.41,.075),(0,1.17,.083),.011,.008),.012)
    v,f=F.mesh(); o=new_obj('torso',v,f); n=vnormals(o); x,y,z=v.T
    if DOLL:
        th=np.arctan2(x,z); disp=.0005*np.sin(th*150)*np.sin(y*900); cr=(z>.084+.0*y)&(y>1.22)&(np.abs(x)<.1); neck=y>1.52
        dam=np.sin(th*22+np.sin(y*40)*1.4)*np.sin(y*62); c=mix(np.array([.36,.29,.17]),np.array([.50,.38,.16]),(sst(.35,.6,dam))[:,None]); c=np.where((cr)[:,None],np.array([.60,.56,.48])*(1+.2*noise(v,60,3))[:,None],c); c=np.where(neck[:,None]&~cr[:,None],np.array([.6,.57,.51]),c)
        st=sst(.15,.55,noise(v,9,4,3))*sst(1.55,1.2,y); c=mix(c,np.array([.10,.015,.018]),(st*.85)[:,None])
    else:
        disp=.0014*noise(v,40,4)+.0008*np.sin(y*260+6*noise(v,12,3))*np.exp(-((y-1.0)/.09)**2)+.0006*noise(v,140,2,3); m=noise(v,14,4,4)[:,None]; c=mix(np.array([.50,.48,.43]),np.array([.25,.23,.25]),sst(-.4,.9,m))*(1+.3*np.clip(disp/.002,-1.5,1))[:,None]; c*=(.35+.65*sst(.9,1.25,y))[:,None]
    setco(o,v+n*disp[:,None]); a=o.data.color_attributes.new('Col','FLOAT_COLOR','POINT'); a.data.foreach_set('color',np.c_[np.clip(c,0,1),np.ones(len(c))].astype(np.float32).ravel())
    return bake_part('torso',o,1900,RECT['torso'],lambda p,u:np.c_[0*p[:,0],0*p[:,0],np.full(len(p),1.5)],.01,proj='z' if DOLL else 'stack')

def leg():
    F=Field((-.075,-.72,-.08),(.075,.06,.2),.0022);C,E=F.cap,F.ell
    F.add(C((0,.02,0),(.008,-.28,.02),.054,.04),.01);F.add(E((.01,-.315,.024),(.036,)*3),.002);F.add(C((.012,-.34,.02),(.004,-.45,-.004),.031,.036),.01);F.add(C((.004,-.45,-.004),(0,-.64,0),.034,.02),.01);F.add(C((0,-.672,-.035),(0,-.685,.1),.026,.022),.012);F.add(C((0,-.682,.1),(0,-.688,.17),.02,.006),.01);F.add(C((0,-.7,-.04),(0,-.66,-.036),.02),.004);F.add(E((0,-.652,.05),(.02,.014,.006)),.002)
    v,f=F.mesh();o=new_obj('leg',v,f);n=vnormals(o);x,y,z=v.T; br=y>-.33;sh=y<-.635; disp=np.where(br,.003*np.sin(y*70+4*noise(v,14,3))*noise(v,20,2,3)+.0012*noise(v,60,3),np.where(sh,.0006*noise(v,40,3),.0018*np.sin(y*130+3*noise(v,20,3))*sst(-.6,-.5,y)))
    c=np.where(br[:,None],np.array([.075,.06,.07]),np.where(sh[:,None],np.array([.05,.04,.04]),np.array([.52,.48,.41])))*(1+.35*noise(v,24,4))[:,None]; c=np.where((sh&(z>.028)&(z<.075)&(y>-.668))[:,None],np.array([.5,.38,.15]),c)
    setco(o,v+n*disp[:,None]);a=o.data.color_attributes.new('Col','FLOAT_COLOR','POINT');a.data.foreach_set('color',np.c_[np.clip(c,0,1),np.ones(len(c))].astype(np.float32).ravel());bake_part('leg',o,900,RECT['leg'],lambda p,u:np.c_[0*p[:,0],0*p[:,0],np.full(len(p),1.5)],.008,proj='x')

# ========== 천: 블렌더 천 시뮬레이션 ==========
def cloth(body):
    NU,NV=192,128; s,t=np.meshgrid(np.linspace(0,1,NU+1),np.linspace(0,1,NV+1)); s,t=s.ravel(),t.ravel(); g=.16 if DOLL else .0
    a=np.pi*2*(g*.5/np.pi+s*(1-g/np.pi))+np.pi*0; ga=1+(.09 if DOLL else .13)*(np.sin(a*8+2*np.sin(a*2))+.5*np.sin(a*15+3*np.sin(a)))*sst(.1,.75,t)
    if DOLL: r=np.interp(t,[0,.05,.13,.2,.42,.55,1],[.055,.085,.19,.205,.168,.165,.36]); y=np.interp(t,[0,.05,.13,1],[1.5,1.47,1.42,.42]); v=np.c_[np.sin(a)*r*ga*1.08,y,np.cos(a)*r*ga*.74]
    else: r=np.interp(t,[0,.05,.13,.2,1],[.07,.1,.215,.215,.33]); y=np.interp(t,[0,.05,.13,1],[1.52,1.485,1.445,.12]); v=np.c_[np.sin(a)*r*ga*1.12,y,np.cos(a)*r*ga*.78]
    v+=.004*np.stack([noise(np.c_[s*6,t*6,s*0+i],1,3) for i in range(3)],1); I=np.arange(len(v)).reshape(NV+1,NU+1); f=np.stack([I[:-1,:-1],I[1:,:-1],I[1:,1:],I[:-1,1:]],-1).reshape(-1,4)
    if not DOLL:   # 이음매 없이 도는 천: 마지막 열을 첫 열에 붙인다
        f=np.where(f%(NU+1)==NU,f-NU,f)
    uv=np.c_[s,1-t]
    keep=np.ones(len(v),bool)
    if not DOLL: keep=np.arange(len(v))%(NU+1)!=NU
    idx=np.cumsum(keep)-1; o=new_obj('cloth',v[keep],idx[f]); vg=o.vertex_groups.new(name='pin'); T=t[keep]
    for lv,w in((.05,1.),(.13,.75),(.17,.25)): vg.add(np.where((T<=lv)&(T>(lv-.09 if lv>.06 else -1)))[0].tolist(),w,'REPLACE')
    body.hide_render=False; active(body); cm=body.modifiers.new('c','COLLISION'); body.collision.thickness_outer=.012; body.collision.cloth_friction=8
    active(o); m=o.modifiers.new('cl','CLOTH'); q=m.settings; q.quality=7; q.mass=.28; q.tension_stiffness=30; q.compression_stiffness=30; q.shear_stiffness=12; q.bending_stiffness=.35; q.vertex_group_mass='pin'; q.pin_stiffness=1; q.air_damping=2
    m.collision_settings.distance_min=.006; m.point_cache.frame_start=1; m.point_cache.frame_end=60
    bpy.ops.object.effector_add(type='TURBULENCE',location=(0,.8,0)); tb=bpy.context.object; tb.field.strength=.5 if DOLL else 1.2; tb.field.size=.5; tb.field.flow=1
    S.frame_end=60
    for fr in range(1,46): S.frame_set(fr)
    ev=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); w=np.empty(len(ev.data.vertices)*3,np.float32); ev.data.vertices.foreach_get('co',w); w=w.reshape(-1,3); print('cloth sim y',w[:,1].min(),w[:,1].max(),'move',np.abs(w-v[keep]).max(),flush=True)
    bpy.data.objects.remove(tb); full=np.empty_like(v); full[keep]=w
    if not DOLL: full.reshape(NV+1,NU+1,3)[:,-1]=full.reshape(NV+1,NU+1,3)[:,0]
    bpy.data.objects.remove(o); body.modifiers.clear() if False else None
    # 정밀판: 3배 보간 + 잔주름 / 가벼운판: 6칸마다
    from scipy.ndimage import zoom
    G=full.reshape(NV+1,NU+1,3); k=3; hv=np.stack([zoom(G[...,i],((NV*k+1)/(NV+1),(NU*k+1)/(NU+1)),order=3,mode='nearest',grid_mode=False) for i in range(3)],-1); HV,HU=hv.shape[:2]
    if not DOLL: hv[:,-1]=hv[:,0]
    I=np.arange(HV*HU).reshape(HV,HU); hf=np.stack([I[:-1,:-1],I[1:,:-1],I[1:,1:],I[:-1,1:]],-1).reshape(-1,4); S2,T2=np.meshgrid(np.linspace(0,1,HU),np.linspace(0,1,HV)); per=np.stack([np.cos(S2*2*np.pi),np.sin(S2*2*np.pi),T2*2.2],-1).reshape(-1,3)
    H=new_obj('clothH',hv.reshape(-1,3),hf,np.ones((HV*HU,3))); n=vnormals(H); cr=.0045*(ridge(per*[1,1,.5],3.5,4,2)-.6)+.0015*noise(per,16,3,4); setco(H,hv.reshape(-1,3)+n*cr[:,None])
    sv,su=(6,4); lo=G[::sv,::su]; LV,LU=lo.shape[:2]; I=np.arange(LV*LU).reshape(LV,LU); lf=np.stack([I[:-1,:-1],I[1:,:-1],I[1:,1:],I[:-1,1:]],-1).reshape(-1,4); a2,b2=np.meshgrid(np.linspace(0,1,LU),np.linspace(1,0,LV)); lv=lo.reshape(-1,3)
    x,y0,W,Hh=RECT['cloth']; LO=new_obj('clothL',lv,lf,uv=np.c_[a2.ravel(),b2.ravel()])
    N=bake(LO,H,W,Hh,'NORMAL',.03); body.hide_render=True; ao=bake_ao(LO,H,W,Hh,.03)[...,0]
    U,V=np.meshgrid((np.arange(W)+.5)/W,(np.arange(Hh)+.5)/Hh); T3=1-V; p=np.stack([np.cos(U*2*np.pi),np.sin(U*2*np.pi),T3*2.2],-1).reshape(-1,3); nz=lambda f,o=4,sd=0:noise(p,f,o,sd).reshape(Hh,W)
    weave=.5+.5*np.sin(np.arange(W)*np.pi*.97)[None]*np.sin(np.arange(Hh)*np.pi*.93)[:,None]+(rng.random((Hh,W))-.5)*.7; front=np.minimum(U,1-U)   # 0 = 앞섶
    thr=gaussian_filter(rng.random((Hh,W)),(9,.5)); thr=(thr-thr.mean())/thr.std()   # 세로로 풀린 실밥
    hem=.86+.12*nz(1.3,3,1)+.05*nz(5,3,2)+.028*thr; al=1-sst(-.004,.012,T3-hem)
    hl=nz(3.2,4,7)+.12*thr*.6; al*=1-sst(.0,.05,hl-mix(1.35,.52,sst(.25,.95,T3)))
    if DOLL:
        hem=.93+.06*nz(1.6,3,1)+.012*thr; al=1-sst(-.004,.01,T3-hem); al*=1-sst(0,.04,nz(3.2,4,7)+.05*thr-mix(1.7,.8,sst(.4,1,T3)))
        bro=np.sin(U*120+2.2*np.sin(T3*46))*np.sin(T3*74+2*np.sin(U*60)); c=np.ones((Hh,W,3))*[.30,.028,.036]; c=mix(c,np.array([.17,.012,.02]),sst(.15,.4,bro)[...,None]); tr=np.maximum(sst(.052,.046,front),0)*(front>.004); hb=sst(.05,.04,np.abs(T3-hem+.075)); g2=np.maximum(tr,hb*.9)
        gp=.55+.45*np.sin(T3*230+np.sin(U*400))*np.sign(np.sin((front if 0 else front)*330)); gp=np.where(hb>tr,.55+.45*np.sin(U*330+np.sin(T3*300)),gp); c=mix(c,np.array([.52,.36,.12])*(.35+.8*gp)[...,None],(g2*sst(.25,.5,gp+.25*nz(8)))[...,None])
        for i in range(8):
            for u0 in(.075,.925): d=np.hypot((U-u0)*W,(T3-.2-i*.062)*Hh); c=np.where((d<7)[...,None],np.array([.62,.45,.17])*np.clip(1.25-d/9,0,1.3)[...,None],c)
        c*=(.72+.4*weave)[...,None]; st=sst(.1,.6,nz(1.8,4,11)+.5*sst(.5,1,T3)); c=mix(c,np.array([.035,.008,.01]),(st*.75)[...,None]); c=mix(c,np.array([.2,.17,.15]),(.35*sst(.3,.9,nz(6,4,13)))[...,None])
    else:
        op=.058*sst(.055,.13,T3)*sst(.50,.28,T3)*(1+.45*nz(6,3,5))+.004*thr*sst(.5,.3,T3); al*=1-sst(-.004,.003,op-front)*(T3>.05)*(T3<.5)     # 갈비뼈가 보이게 찢긴 앞섶
        c=mix(np.array([.30,.295,.29]),np.array([.16,.15,.15]),sst(-.6,.7,nz(2,4,3))[...,None]); c*=(.6+.55*weave+.09*thr)[...,None]; st=np.clip(sst(.0,.7,nz(1.5,4,9)+.8*sst(.35,1,T3)),0,1); c=mix(c,np.array([.045,.035,.034]),(.8*st)[...,None])
    ed=gaussian_filter(al,5); c*=(.35+.65*sst(.55,.98,ed))[...,None]; al=np.where(T3<.045,1,al); c*=(.15+.85*ao**1.4)[...,None]
    gy,gx=np.gradient(weave*.55+.25*thr); N=N*2-1; N[...,0]-=gx*.5;N[...,1]-=gy*.5;N/=np.linalg.norm(N,axis=2,keepdims=True); place(RECT['cloth'],np.clip(c,0,1),N*.5+.5,al)
    export('cloth',LO,RECT['cloth'],lambda q,uv:(lambda tt:np.c_[0*tt,(.45 if DOLL else 1.05)*sst(.3,1,tt),(1.5-.0*tt if DOLL else 1.5-.75*sst(.55,1,tt))])(1-(uv[:,1]-y0)/Hh))

def hair():   # 머리카락 결: 위(뿌리)는 촘촘하고 아래(끝)로 갈수록 가닥이 갈라진다
    x,y,W,H=RECT['hair']; h=np.zeros((H,W)); al=np.zeros((H,W)); T=1-(np.arange(H)+.5)/H; U=np.arange(W)
    for i in range(520):
        x0=rng.random()*W; ph=rng.random(3)*6.3; am=1+5*rng.random(); L=.45+.6*rng.random()**.7; wd=.7+1.1*rng.random(); br=.35+.65*rng.random(); cx=x0+am*T*np.sin(T*5+ph[0])+1.2*np.sin(T*23+ph[1])
        d=np.abs((U[None]-cx[:,None]+W/2)%W-W/2)/(wd*(1-.6*np.clip(T/L,0,1)))[:,None]; g=np.clip(1-d,0,1)*(T<L)[:,None]; h=np.maximum(h,g*br); al=np.maximum(al,g)
    al=np.clip(al*2.2,0,1); al=np.maximum(al,sst(.55,.35,T)[:,None]*.999); c=(.10+.9*h)[...,None]*np.ones(3); gy,gx=np.gradient(gaussian_filter(h,.6)); N=np.dstack([-gx*2.2,-gy*.4,np.ones_like(h)]); N/=np.linalg.norm(N,axis=2,keepdims=True); place(RECT['hair'],c,N*.5+.5,al)

PART=sys.argv[3]
if PART=='body': cloth(torso()); hair()
else: dict(head=head,arm=arm,leg=leg)[PART]()
np.savez_compressed(f'{OUT}/{KIND}_{PART}.npz',col=ATLAS,nrm=NRM,mask=MASK,mesh=json.dumps(PACK)); print('done',KIND,PART)

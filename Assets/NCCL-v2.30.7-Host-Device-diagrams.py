"""Original engineering diagrams for the fixed NCCL 2.30.7 report.

Run with Python 3 (standard library only). Writes SVG and the constructed Ring
trace next to this file. PNG previews are browser-rendered copies of these SVGs.
All timings/layouts are explanatory, not profiler measurements.
"""
from pathlib import Path
from html import escape
import json

OUT = Path(__file__).resolve().parent
PREFIX = 'NCCL-v2.30.7-Host-Device-'
INK, MUTED, LINE = '#172b45', '#526780', '#cbd6e3'
COLORS = {'host': ('#eaf1ff', '#3265c6'), 'dev': ('#e3f6f1', '#087f78'),
          'obj': ('#f1edff', '#7656b3'), 'sync': ('#fff1df', '#ba6919'),
          'gray': ('#f1f4f8', '#6b7d93')}

class Canvas:
    def __init__(self, name, title, subtitle, h=800):
        self.name, self.h = name, h
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{h}" viewBox="0 0 1200 {h}" role="img" aria-label="{escape(title)}">',
          '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#6b7d93"/></marker></defs>',
          '<rect width="1200" height="100%" fill="#f8fafc"/>',
          '<rect x="38" y="36" width="6" height="55" rx="3" fill="#087f78"/>']
        self.text(60, 61, title, 29, weight=700)
        self.text(60, 93, subtitle, 17, MUTED)
        self.text(45, h-25, 'NCCL 2.30.7-1 · 73cf1122  /  本库原创源码示意 · 非实测', 14, MUTED)
    def text(self,x,y,t,size=20,color=INK,weight=400,anchor='start'):
        self.parts.append(f'<text x="{x}" y="{y}" font-family="Segoe UI, Microsoft YaHei, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(t))}</text>')
    def rect(self,x,y,w,h,fill,stroke='none',rx=14):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}"/>')
    def box(self,x,y,w,h,title,lines=(),kind='host',fs=18):
        bg,fg=COLORS[kind]
        self.rect(x,y,w,h,bg,LINE)
        self.rect(x,y,5,h,fg,rx=2)
        self.text(x+19,y+31,title,21,fg,650)
        for i,t in enumerate(lines): self.text(x+19,y+61+i*26,t,fs)
    def arrow(self,x1,y1,x2,y2,dashed=False):
        dash='stroke-dasharray="6 5"' if dashed else ''
        self.parts.append(f'<path d="M {x1} {y1} L {x2} {y2}" fill="none" stroke="#6b7d93" stroke-width="2" {dash} marker-end="url(#arr)"/>')
    def path(self,d,dashed=False):
        dash='stroke-dasharray="6 5"' if dashed else ''
        self.parts.append(f'<path d="{d}" fill="none" stroke="#6b7d93" stroke-width="2" {dash} marker-end="url(#arr)"/>')
    def label(self,x,y,t): self.text(x,y,t,16,MUTED)
    def save(self):
        (OUT/(PREFIX+self.name+'-original.svg')).write_text('\n'.join(self.parts+['</svg>']),encoding='utf-8')

def overview():
    c=Canvas('01-overview','01  从用户请求到跨 GPU 数据流','纵向看执行链；横向分清控制描述与用户数据',800)
    c.box(45,135,340,115,'用户层', ['ncclAllReduce / ncclSend / ncclRecv','每个 rank 有自己的 comm 与 stream'],'gray')
    c.box(45,295,340,145,'Host：组织与提交',['Group → Task → 选型 / 连接','Planner → Work / Batch / Plan','enqueue.cc · group.cc'],'host')
    c.arrow(215,250,215,295)
    c.box(45,485,340,135,'Device：执行与同步',['kernel → Batch → 算法 / sendrecv','Primitives → 协议 → 访存 / 归约','common.h · all_reduce.h · sendrecv.h'],'dev')
    c.arrow(215,440,215,485)
    c.box(445,295,300,145,'控制描述',['Work：地址、大小、分片、参数','Batch：函数与 Work 索引','不是用户 payload 的副本'],'obj')
    c.arrow(385,365,445,365)
    c.arrow(595,440,595,485)
    c.box(445,485,300,135,'设备可读状态',['Args / FIFO / Persistent','comm / channel / peer connection','head / tail / step'],'obj')
    c.arrow(445,550,385,550)
    c.box(805,295,350,145,'按需参与的 CPU Proxy',['连接与注册服务','需要 progress 的 transport 操作','不在 CPU 上执行 GPU reduction'],'host')
    c.arrow(745,365,805,365,True)
    c.box(805,485,350,135,'真实数据路径',['GPU 用户 buffer ↔ 对端 GPU','直连 P2P / SHM / NET 等承载','SM / CE / NIC 的职责按分支确认'],'dev')
    c.arrow(745,550,805,550)
    c.arrow(980,440,980,485,True)
    c.box(45,665,1110,72,'完成边界：API 返回 ≠ GPU 完成；后续消费依赖 stream 顺序或显式同步',kind='sync')
    c.save()

def host():
    c=Canvas('02-host','02  Host 六层阅读地图','先建立长期通信能力，再为每一轮请求构造可执行计划',850)
    rows=[('① 公共接口 / 参数','collectives.cc · nccl.h.in','用户操作 → ncclInfo'),
      ('② 初始化 / 拓扑 / 连接','init.cc · bootstrap.cc · graph/ · transport/','rank / channel / peer 能力与连接'),
      ('③ 请求收集 / Group','group.cc · group.h · taskAppend','ncclTaskColl / ncclTaskP2p'),
      ('④ 选型 / 注册 / 规划','enqueue.cc · scheduler/ · register/','算法 / 协议 / Work / Batch / Plan'),
      ('⑤ 提交 / 后台推进','doLaunches · ncclLaunchKernel · proxy.cc','CUDA launch + 可选 Proxy ops'),
      ('⑥ 完成 / 资源回收','ncclLaunchFinish · reclaimPlan · init.cc','stream 依赖 / FIFO 复用 / comm 释放')]
    for i,(a,b,d) in enumerate(rows):
        y=140+102*i
        c.rect(45,y,1110,84,'white',LINE)
        c.text(65,y+31,a,21,COLORS['host'][1],650)
        c.text(65,y+61,b,17,MUTED)
        c.text(710,y+49,d,19)
        if i<5:c.arrow(600,y+84,600,y+102)
    c.label(55,785,'初始化不是每个 API 都重做；runtimeConn / 首次 peer 使用可能把连接延后至本轮准备阶段。')
    c.save()

def device():
    c=Canvas('03-device','03  Device 分层：普通执行链与相邻家族','左侧展开普通 SM kernel；右侧给出不同入口的边界',940)
    rows=[('构建时生成与特化','generate.py → kernel / func / 映射表'),
      ('kernel 外壳与设备分派','ncclKernelMain → 加载 comm / channel / Batch'),
      ('Work 执行器','RunWorkBatch → RunWorkColl 或 SendRecv 特化'),
      ('算法与线程组织','all_reduce.h 的 Ring / Tree / NVLS；sendrecv.h'),
      ('协议原语','Primitives<...> → Simple / LL / LL128'),
      ('数据运算与机器指令','reduceCopy / FuncSum / BytePack / PTX / barrier')]
    for i,(a,b) in enumerate(rows):
        y=140+110*i;c.box(45,y,690,90,a,[b],'dev',18)
        if i<5:c.arrow(390,y+90,390,y+110)
    c.box(790,140,365,180,'Symmetric kernels',['scheduler/symmetric_sched.cc','device/symmetric/*.cuh','独立参数与调度','复用部分 Device API 构件'],'obj',18)
    c.box(790,355,365,180,'公开 Device API',['include/nccl_device/*.h','用户自己的 CUDA kernel 调用','Host 先建 devComm / window','LSA / multimem / GIN 构件'],'obj',18)
    c.box(790,570,365,180,'线程层次的边界',['普通 kernel：一个活跃 channel','对应一个 CTA；不是一根链路','CTA 内可分多个 work / 方向','CTA 数也不等于固定 SM 数'],'sync',18)
    c.label(55,845,'Host 在运行时选 funcId；模板与候选设备函数在构建时已经生成。')
    c.label(55,875,'CE collective 走另一提交分支，不套用左侧普通 kernel 的全部层次。')
    c.save()

def init():
    c=Canvas('04-init','04  初始化：把物理能力编译成逻辑通信结构','箭头表示准备关系；省略内部并发 job 和非主线算法的完整握手',800)
    xs=[170,460,750,1040]
    for x,t in zip(xs,['API / init','Bootstrap / peers','Topology / transport','GPU 状态']):
        c.box(x-115,135,230,65,t,kind='host' if x<1000 else 'dev')
        c.parts.append(f'<path d="M {x} 210 V 690" stroke="{LINE}" stroke-width="2" stroke-dasharray="5 6"/>')
    events=[(250,0,1,'交换 rank / host / device 信息'),(325,1,2,'全局信息 → 拓扑与路径计算'),
      (400,2,2,'Ring / Tree 图 → channel / peer'),(475,2,3,'setup / connect → 设备连接信息'),
      (550,0,3,'devCommSetup：comm + channels'),(625,0,2,'runtimeConn：需要时延后补连接')]
    for y,a,b,t in events:
        if a==b:c.path(f'M {xs[a]} {y-15} H {xs[a]+100} V {y+15} H {xs[a]}')
        else:c.arrow(xs[a],y,xs[b],y,a==0 and y==625)
        c.text(65,y-16,t,18)
    c.rect(55,710,1090,39,'#fff1df')
    c.text(75,737,'逻辑 Ring 顺序由拓扑决定；示例中的 0 → 1 → 2 → 3 是显式设定。',18,COLORS['sync'][1])
    c.save()

def routes():
    c=Canvas('05-routes','05  同一个 API 层，可能通向不同执行家族','集合语义与实现路径分开判断；方框不是每项操作必经的阶段',850)
    c.box(380,135,440,75,'ncclEnqueueCheck → taskAppend',kind='host')
    c.box(45,280,330,140,'Send / Recv',['p2pTaskAppend','按 peer 的 send / recv Queue','随后 scheduleP2pTasksToPlan'],'host')
    c.box(435,280,330,140,'普通集合通信入口',['检查空输入 / 单 rank','检查 CE 能力与请求策略','否则进入 kernel-based 路径'],'host')
    c.box(825,280,330,140,'RMA / CE 等分支',['PutSignal / Signal / WaitSignal','CE collective 有专用计划与发射','本篇仅标出入口边界'],'gray')
    c.path('M 600 210 V 245 H 210 V 280');c.arrow(600,210,600,280);c.path('M 600 210 V 245 H 990 V 280')
    c.box(45,480,330,140,'SendRecv 执行',['字节化 WorkP2p','按 channel 分段、按 warp 分工','每方向选择 LL 或 Simple'],'dev')
    c.arrow(210,420,210,480)
    c.box(435,480,330,140,'Legacy collective',['collTaskAppend → 准备与选型','WorkColl → Batch → RunWorkColl','Ring / Tree / NVLS 等'],'dev')
    c.arrow(600,420,600,480)
    c.box(825,480,330,140,'Symmetric collective',['ncclMakeSymmetricTaskList','专用 scheduler / 参数 / kernel','不满足条件时回退 legacy'],'obj')
    c.path('M 765 350 H 795 V 460 H 990 V 480')
    c.path('M 825 585 H 765',True)
    c.box(45,680,1110,95,'AllToAll / Gather / Scatter：kernel-based 分支可展开成 p2pTaskAppend',[
      '所以“集合通信 API”并不保证进入 WorkColl；实际入口与能力分支必须从源码逐项核对。'],'sync')
    c.save()

def objects():
    c=Canvas('06-objects','06  描述结构不等于 payload：一份 Work 可供多个 channel 使用','上半部是控制描述；下半部才是用户数组与通信缓冲',850)
    c.box(45,140,325,135,'Host Task',['ncclTaskColl / ncclTaskP2p','保存操作、地址、count、peer','comm 内的请求队列'],'host')
    c.box(430,140,325,135,'KernelPlan',['kernelFn / channelMask','Batch + Work + 可选 Proxy ops','普通分支对应一次 launch'],'host')
    c.arrow(370,205,430,205)
    c.box(815,140,340,135,'Kernel args',['comm 指针 / channelMask','batches[] 紧随固定头','Work 可内联或放外部缓冲'],'obj')
    c.arrow(755,205,815,205)
    c.box(45,345,325,135,'channel 0 的 Batch',['funcId / workType / nextJump','offsetBase / offsetBitset','引用 Work W'],'obj')
    c.box(45,515,325,135,'channel 1 的 Batch',['属于 channel 1 的索引链','可引用同一份 Work W','按本 channel 计算自己的分片'],'obj')
    c.box(430,395,325,175,'设备 Work W',['Coll：buffer、countLo/Mid/Hi','channelLo/Hi、chunkGrains','P2p：两方向地址 / 字节 / peer','没有整块用户数据'],'obj')
    c.path('M 370 410 H 400 V 440 H 430');c.path('M 370 580 H 400 V 520 H 430')
    c.box(815,345,340,135,'用户 send / recv buffer',['算法中的 offset 以元素计','P2P Work 按字节计','用户负责满足 stream 生命周期'],'dev')
    c.box(815,515,340,135,'连接 / 协议 buffer',['buffs[protocol] / head / tail','step % NCCL_STEPS 选择 slot','与 Work FIFO 是不同缓冲'],'dev')
    c.path('M 755 450 H 785 V 410 H 815');c.path('M 755 515 H 785 V 580 H 815')
    c.box(45,710,1110,72,'三类生命周期：Host Plan 回收、Work 描述复用、用户数据消费完成，分别证明。',kind='sync')
    c.save()

def protocol():
    c=Canvas('07-protocol','07  Simple：等待、搬运、发布与返还 credit','普通 FIFO 模式的机制图；direct / 注册 / 网络分支会改变数据地址',880)
    c.box(45,140,330,120,'发送方 GPU',['WaitSend：检查 head credit','workers：写入对端可见数据','PostSend：发布 tail'],'dev')
    c.box(435,140,330,120,'连接 FIFO 的一个 slot',['slot = step % 8','数据 buffer 与进度计数分离','head / tail 为单调 step'],'obj')
    c.box(825,140,330,120,'接收方 GPU',['WaitRecv：轮询 tail','workers：读取 / 归约 / 写输出','PostRecv：返还 head credit'],'dev')
    c.arrow(375,205,435,205);c.arrow(765,205,825,205)
    stages=[('① 等待可覆盖 slot','head + 8 ≥ step + StepPerSlice'),
      ('② 写数据与协作同步','waitPeer → subBarrier → reduceCopy → barrier'),
      ('③ 发布数据就绪','发送 postPeer：按条件 fence_acq_rel_sys，再写 tail'),
      ('④ 消费并返还空间','接收完成本 slice 后更新 head；下一轮才可覆盖')]
    for i,(a,b) in enumerate(stages):
        y=310+i*105;c.box(145,y,910,85,a,[b],'sync',19)
        if i<3:c.arrow(600,y+85,600,y+105)
    c.label(55,775,'这是当前代码的具体协议：普通 loadStepValue 使用 volatile load；不能改写为通用 acquire-load 证明。')
    c.label(55,808,'LL / LL128 使用数据内 flag 与各自流水，不直接套用这张 Simple 图。')
    c.save()

def ring():
    c=Canvas('08-ring','08  4 rank Ring：C0 的数值旅程与融合边界','构造示例：Xr[i] = 100r + i + 1；C0 = 元素 [0,4)；只画 C0',850)
    xs=[180,460,740,1020]
    for x,r in zip(xs,[1,2,3,0]):
        c.box(x-115,145,230,92,f'rank {r}',[f'本地 C0 首元素 = {100*r+1}'],'dev')
    c.text(55,288,'归约链：rank 1 → 2 → 3 → 0',23,COLORS['dev'][1],650)
    vals=[101,302,603,604]
    for i,(x,v) in enumerate(zip(xs,vals)):
        c.box(x-115,320,230,110,f'C0[0] = {v}',[['初始发送'],['101 + 201'],['302 + 301'],['603 + 1，写输出']][i],'obj')
        if i<3:c.arrow(x+115,375,xs[i+1]-115,375)
    c.label(55,465,'前三次跨边传递完成 ReduceScatter；rank 0 的最终归约还会直接发送结果，启动 AllGather。')
    c.text(55,520,'分发链：rank 0 → 1 → 2 → 3',23,COLORS['dev'][1],650)
    for i,r in enumerate([0,1,2,3]):
        x=xs[i];c.box(x-115,550,230,100,f'rank {r} 的 C0',[ '[604, 608, 612, 616]'],'dev',17)
        if i<3:c.arrow(x+115,600,xs[i+1]-115,600)
    c.box(55,705,1090,80,'同一原语可融合“最后一次归约 + 本地写出 + 首次结果发送”',[
      'directRecvReduceCopyDirectSend；没有两个独立的 ReduceScatter / AllGather kernel。'],'sync',18)
    c.save()

def p2p():
    c=Canvas('09-p2p','09  Send / Recv：两端各自规划，设备协议相遇','示例：rank 0 → rank 1，16 个 FP32 = 64 字节；非 self、非注册 Simple 分支',930)
    for x,t in [(55,'rank 0 / 发送侧'),(655,'rank 1 / 接收侧')]:
        c.box(x,140,490,72,t,kind='gray')
    pairs=[('ncclSend → p2pTaskAppend','ncclRecv → p2pTaskAppend'),
      ('peers[1].sendQueue：64 B','peers[0].recvQueue：64 B'),
      ('scheduleP2pTasksToPlan','scheduleP2pTasksToPlan'),
      ('WorkP2p：nSendChannels = 1','WorkP2p：nRecvChannels = 1'),
      ('Batch / launch / channel 分段','Batch / launch / channel 分段'),
      ('runSend → directSend','runRecv → directRecv')]
    for i,(l,r) in enumerate(pairs):
        y=250+i*83
        c.box(55,y,490,65,l,kind='host' if i<3 else 'dev')
        c.box(655,y,490,65,r,kind='host' if i<3 else 'dev')
        if i<5:
            c.arrow(300,y+65,300,y+83);c.arrow(900,y+65,900,y+83)
    c.arrow(545,700,655,700)
    c.label(558,674,'数据 / tail')
    c.arrow(655,745,545,745,True);c.label(558,774,'head credit')
    c.box(55,815,1090,70,'Work 内可同时有 send 与 recv，且 peer 可不同；一个 Batch 的多个 Work 可分 warp 并发。',kind='sync')
    c.save()

def completion():
    c=Canvas('10-completion','10  四种“完成”：谁可以在什么时候复用什么','横轴仅为依赖示意，不代表延迟比例；分支间没有强行画成统一回收时刻',820)
    rows=[('Host 调用','API / GroupEnd 返回','blocking 指 Host 提交流程，不是等待 GPU 完成','host'),
      ('Host Plan','提交 Proxy ops / enqueue reclaimer','非 persistent Plan 可较早回收 Host 描述','host'),
      ('Work 描述','kernel 使用 Args 或读取外部 Work','FIFO 复用受完成事件与 consumed 水位控制','obj'),
      ('用户数据','kernel 运行 → stream 上记录完成','同 stream 后续操作 / event / 显式同步后消费','dev')]
    for i,(a,b,d,k) in enumerate(rows):
        y=150+i*133
        c.box(45,y,235,95,a,kind=k)
        c.box(330,y,825,95,b,[d],k,19)
        c.arrow(280,y+48,330,y+48)
    c.box(45,710,1110,65,'comm 级 finalize / destroy / abort 是更长生命周期；不等同于每轮 Plan 回收。',kind='sync')
    c.save()

def ring_trace():
    # This models runRing's logical primitive schedule, not CUDA execution time.
    n,chunk=4,4
    inputs=[[100*r+i+1 for i in range(16)] for r in range(n)]
    expected=[sum(inputs[r][i] for r in range(n)) for i in range(16)]
    messages={}
    rows=[]
    outputs=[[None]*16 for _ in range(n)]
    for phase in range(7):
        sends={}; row=[]
        for rank in range(n):
            if phase==0:
                k=(rank-1)%n; data=inputs[rank][k*chunk:(k+1)*chunk];op='directSend'
            elif phase in (1,2):
                j=phase+1;k=(rank-j)%n
                incoming=messages[(rank-1)%n]
                assert incoming['chunk']==k
                data=[a+b for a,b in zip(incoming['data'],inputs[rank][k*chunk:(k+1)*chunk])]
                op='directRecvReduceDirectSend'
            elif phase==3:
                k=rank;incoming=messages[(rank-1)%n];assert incoming['chunk']==k
                data=[a+b for a,b in zip(incoming['data'],inputs[rank][k*chunk:(k+1)*chunk])]
                outputs[rank][k*chunk:(k+1)*chunk]=data
                op='directRecvReduceCopyDirectSend'
            elif phase in (4,5):
                k=(rank-(phase-3))%n;incoming=messages[(rank-1)%n];assert incoming['chunk']==k
                data=incoming['data'];outputs[rank][k*chunk:(k+1)*chunk]=data
                op='directRecvCopyDirectSend'
            else:
                k=(rank+1)%n;incoming=messages[(rank-1)%n];assert incoming['chunk']==k
                data=incoming['data'];outputs[rank][k*chunk:(k+1)*chunk]=data;op='directRecv'
            row.append({'rank':rank,'chunk':k,'first_value':data[0],'op':op})
            sends[rank]={'chunk':k,'data':data}
        messages=sends;rows.append(row)
    assert all(x==expected for x in outputs)
    d={'evidence':'Constructed CPU model of the logical runRing schedule; not NCCL execution',
       'source':'src/device/all_reduce.h:14-92 @ 73cf112295c33aee2b895f329f592f2a9b4b0f97',
       'input_formula':'X_r[i] = 100*r + i + 1','count':16,'nRanks':4,'chunkCount_after_tail_adjustment':4,
       'inputs':inputs,'primitive_schedule':rows,'expected':expected,'outputs':outputs,
       'primitive_calls_per_rank':7,'cross_edge_payloads_per_rank':6}
    (OUT/(PREFIX+'ring-trace.json')).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':
    for fn in [overview,host,device,init,routes,objects,protocol,ring,p2p,completion]: fn()
    ring_trace()
    print('Created 10 SVG diagrams and checked the constructed 4-rank Ring trace.')

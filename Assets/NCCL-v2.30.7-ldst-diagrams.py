"""Original semantic diagrams; standard-library SVG source, no measured timings.
Run with Python 3. PNGs and the derived reader are rendered separately in a browser.
"""
from pathlib import Path
from html import escape

OUT=Path(__file__).resolve().parent
P='NCCL-v2.30.7-ldst-'
INK='#18324b'; MUTED='#516b82'; LINE='#cad7e2'
BLUE='#2466b0'; GREEN='#087c70'; ORANGE='#b76518'; PURPLE='#7751a7'

class SVG:
    def __init__(self,name,title,subtitle,h=760):
        self.name=name;self.h=h
        self.s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{h}" viewBox="0 0 1280 {h}" role="img" aria-label="{escape(title)}">',
        '<defs><marker id="a" markerWidth="9" markerHeight="9" refX="8" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8" fill="none" stroke="#526e83" stroke-width="1.5"/></marker></defs>',
        f'<rect width="1280" height="{h}" fill="#f7fafc"/>']
        self.t(45,55,title,29,INK,700);self.t(45,91,subtitle,18,MUTED)
        self.t(45,h-24,'本库原创语义示意 · NCCL 2.30.7-1 / 73cf1122 · 非硬件时序或实测',15,MUTED)
    def t(self,x,y,s,z=20,c=INK,w=400):
        self.s.append(f'<text x="{x}" y="{y}" font-family="Microsoft YaHei,Segoe UI,sans-serif" font-size="{z}" font-weight="{w}" fill="{c}">{escape(s)}</text>')
    def box(self,x,y,w,h,title,lines=(),c=BLUE):
        self.s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="white" stroke="{LINE}"/>')
        self.s.append(f'<rect x="{x}" y="{y}" width="6" height="{h}" rx="3" fill="{c}"/>')
        self.t(x+19,y+31,title,21,c,650)
        for i,s in enumerate(lines):self.t(x+19,y+61+28*i,s,18)
    def arrow(self,x,y,xx,yy,dashed=False):
        dash=' stroke-dasharray="6 5"' if dashed else ''
        self.s.append(f'<path d="M{x},{y} L{xx},{yy}" stroke="#526e83" stroke-width="2" fill="none" marker-end="url(#a)"{dash}/>')
    def save(self):(OUT/(P+self.name+'-original.svg')).write_text('\n'.join(self.s+['</svg>']),encoding='utf-8')

def axes():
    s=SVG('01-axes','01  一次访存，要分别回答六个问题','后缀描述不同维度；物理归属需要结合指针映射判断')
    s.box(45,125,1190,92,'ld.acquire.sys.global.u64  value, [flag]',['读标志值 → acquire 接收发布关系 → sys 覆盖参与者 → global 地址空间 → 64 bit'],BLUE)
    data=[('① 地址与归属','[flag] 映射到哪里？','本 GPU / peer GPU / host',BLUE),('② 空间与宽度','.global + .u64','不是“访问所有 GPU”',PURPLE),('③ 内存序','acquire / release / relaxed','哪些操作能建立因果关系？',GREEN),('④ scope','cta / cluster / gpu / sys','哪些线程被相应保证覆盖？',BLUE),('⑤ 缓存与 proxy','cache hint / generic / async','缓存提示不替代同步',ORANGE),('⑥ 生命周期','ready / done / epoch','可读、已消费、可覆盖分开',GREEN)]
    for i,(t,a,b,c) in enumerate(data):
        x=45+(i%3)*405;y=255+(i//3)*174;s.box(x,y,380,145,t,[a,b],c)
    s.box(45,628,1190,70,'读懂指令以后，还要检查：谁写 payload、谁通知、谁等待、谁归还槽位',(),ORANGE);s.save()

def scopes():
    s=SVG('02-scopes','02  scope 覆盖线程；地址决定访问位置','cluster = thread-block cluster；不是 NVSwitch 域，也不是多机集群',820)
    s.box(45,128,1190,560,'sys：当前程序中的 GPU 与 CPU 线程；仍须满足平台原子性条件',(),BLUE)
    s.box(75,195,825,443,'GPU0：gpu（CUDA C++ device scope 还受同步域约束）',(),GREEN)
    s.box(100,260,500,320,'cluster A：同一 thread-block cluster',(),PURPLE)
    s.box(125,330,215,165,'CTA 0',['thread 0 / 1 / …','cta 覆盖本 block'],BLUE)
    s.box(360,330,215,165,'CTA 1',['thread 0 / 1 / …','cta 不能覆盖 CTA 0'],BLUE)
    s.box(625,330,245,165,'其他 cluster / CTA',['同 GPU ≠ 同 cluster','跨 CTA 需匹配协议'],GREEN)
    s.box(930,225,275,155,'GPU1',['peer global allocation','跨 GPU 需 sys 前提'],ORANGE)
    s.box(930,440,275,155,'CPU 线程',['host/managed 等内存','分配类型与能力须核对'],ORANGE)
    s.arrow(575,530,1020,395,True);s.t(630,562,'指针映射可指向 peer',17,ORANGE)
    s.t(75,735,'反例：两侧都用了 acquire/release，但一侧仅 cta scope，不能据此同步另一个 CTA。',20,INK)
    s.save()

def peer():
    s=SVG('03-peer','03  同一条 global load/store，目标可以在本卡或对端','这是地址与协议图；不声称某次访问命中 L2 或已写回 HBM')
    s.box(45,135,540,480,'GPU0：生产者 / 发起者',(),BLUE)
    s.box(695,135,540,480,'GPU1：消费者 / 分配拥有者',(),GREEN)
    s.box(80,220,470,130,'① 本地 input',['GPU0 SM → 自己的 global 地址','数据来源与 peer 指针无关'],BLUE)
    s.box(730,220,470,130,'② 接收 payload',['peerPayload 在 GPU0 的 VA 中可访问','物理 allocation 属 GPU1'],GREEN)
    s.arrow(550,284,730,284);s.t(560,252,'P2P store',18,BLUE)
    s.box(80,410,470,135,'③ ready 发布',['GPU0 先完成所需 payload 写入','再对正确 flag 做 release'],ORANGE)
    s.box(730,410,470,135,'④ 本地轮询并消费',['GPU1 acquire 观察本代 ready','然后读自己的接收 payload'],GREEN)
    s.arrow(550,470,730,470);s.t(564,441,'sys 配对',18,ORANGE)
    s.box(45,645,1190,65,'拉取变体：GPU1 也可以远程读 GPU0 的 input；轮询位置与 payload 归属要重新标注。',(),PURPLE);s.save()

def lifecycle():
    s=SVG('04-lifecycle','04  正向发布 + 反向归还，才能重复使用同一块缓冲','构造 SPSC 例子：初始 ready = 0，done = 0；flag 为合法的 system-scope 原子对象',900)
    s.t(100,145,'GPU0 / producer',23,BLUE,700);s.t(780,145,'GPU1 / consumer',23,GREEN,700)
    s.arrow(310,170,310,790,True);s.arrow(970,170,970,790,True)
    steps=[(195,'1. acquire 等待 done = e−1','本轮获得覆盖权限',None,None),(310,'2. 写 payload[e]','所有 worker 结果先汇聚',None,None),(425,'3. ready.store(e, release)','发布本代数据','4. ready.load(acquire) == e','观察对应发布值'),(550,None,None,'5. 读取并保存 payload[e]','本代结果不再依赖旧槽位'),(665,'7. done.load(acquire) == e','下一轮才能覆盖','6. done.store(e, release)','归还槽位')]
    for y,a,b,c,d in steps:
        if a:s.box(70,y,490,85,a,[b],BLUE)
        if c:s.box(720,y,490,85,c,[d],GREEN)
    s.arrow(560,462,720,462);s.t(575,447,'发布链',17,BLUE)
    s.arrow(720,705,560,705);s.t(575,690,'回收链',17,GREEN)
    s.t(70,831,'仅有 ready：能证明本代可读；不能证明旧消费者已读完。无 ACK/credit 时下一代可能覆盖。',20,ORANGE)
    s.save()

def protocols():
    s=SVG('05-protocols','05  NCCL 多类协议，不能只用一种 flag 模型解释','左到右读结构、操作、验证边界；所有布局均为源码导出的简化示意',850)
    rows=[('Simple',['独立 payload','head / tail / step'],'workers copy/reduce → barrier','按条件 fence.sys → relaxed.sys 通知','普通 polling 使用 volatile；需连同数据读法分析',BLUE),('传统 LL',['16 B line：','D0 | F0 | D1 | F1'],'storeLL / readLL 使用 v4.u32','两个 flag 都匹配本代后消费寄存器数据','8 B 有效数据；不能推导整个 16 B 原子',GREEN),('传统 LL128',['128 B line：','120 B data + 8 B flag'],'load128 / store128；flagThread 检查','warp any 继续轮询；退出后重读','平台/拓扑选择受限；128 B 不是原子事务承诺',PURPLE),('Device API / LSA',['LLA2A：data + epoch','LSA：inbox'],'LLA2A 用 relaxed.sys 向量访存','LSA 用 release fence + relaxed 通知，acquire 等待','内嵌标志协议与独立 payload 发布协议分开证明',ORANGE)]
    for i,(t,layout,a,b,bound,c) in enumerate(rows):
        y=130+157*i;s.box(45,y,265,130,t,layout,c)
        s.box(335,y,895,130,a,[b,bound],c);s.arrow(310,y+65,335,y+65)
    s.save()

if __name__=='__main__':
    for f in [axes,scopes,peer,lifecycle,protocols]:f()
    print('Wrote 5 original SVG diagrams.')

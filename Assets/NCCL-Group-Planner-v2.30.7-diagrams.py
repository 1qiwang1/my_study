"""Generate four source-based, non-measured NCCL Planner diagrams (SVG).
Run with Python 3 from any directory. All coordinates are presentation layout,
not time, bandwidth or byte-proportional scales. PNG previews use SVG rendering.
"""
from pathlib import Path
from html import escape

OUT = Path(__file__).resolve().parent
FONT = 'Microsoft YaHei,Segoe UI,Arial,sans-serif'
INK = '#162c44'
COLORS = {'blue': ('#eaf2ff', '#2563a7'), 'green': ('#e5f5ec', '#247b51'),
          'orange': ('#fff0dc', '#ad6419'), 'purple': ('#f1ebff', '#7655b6')}

class Canvas:
    def __init__(self, name, title, subtitle, height=650):
        self.name = name
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="{height}" viewBox="0 0 1440 {height}">',
          '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#576c84"/></marker></defs>',
          f'<rect width="1440" height="{height}" fill="#ffffff"/>']
        self.text(40, 51, title, 28, bold=True)
        self.text(40, 87, subtitle, 18, '#54677e')
        self.text(40, height-22, 'NCCL v2.30.7-1 / 73cf1122 · 本库原创示意 · 静态源码分析，无运行测量', 16, '#54677e')
    def text(self, x, y, content, size=21, color=INK, bold=False):
        self.items.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{escape(content)}</text>')
    def box(self, x,y,w,h,title,lines=(),color='blue',size=20):
        fill,stroke=COLORS[color]
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
        self.text(x+18,y+34,title,size,stroke,True)
        for i,line in enumerate(lines): self.text(x+18,y+68+i*29,line,18)
    def line(self, points, dashed=False):
        pts=' '.join(f'{x},{y}' for x,y in points)
        dash=' stroke-dasharray="8 6"' if dashed else ''
        self.items.append(f'<polyline points="{pts}" fill="none" stroke="#576c84" stroke-width="2.3"{dash} marker-end="url(#arrow)"/>')
    def save(self):
        self.items.append('</svg>')
        (OUT/f'NCCL-Group-Planner-v2.30.7-{self.name}-original.svg').write_text('\n'.join(self.items),encoding='utf-8')

c=Canvas('overview','请求如何成为一次或多次设备提交','普通 SM collective 主线；每个 comm 有自己的 Host Planner',720)
c.box(40,125,400,135,'① Group：收集边界',['API → Task / buffer / count','嵌套深度降到 0 才统一处理'])
c.box(520,125,400,135,'② Prepare：选择并回填',['相近任务临时聚合调优','注册/连接准备 → 设备 Work'])
c.box(1000,125,400,135,'③ Schedule：组织计划',['Work 分片 → Channel / Batch','预算切分 → Plan 队列'])
c.line([(440,192),(520,192)]);c.line([(920,192),(1000,192)])
c.text(40,302,'Host：请求语义、选型结果和执行描述',20,'#54677e')
c.line([(1200,260),(1200,354)])
c.box(1000,354,400,145,'④ Submit：逐个 Plan',['uploadWork / 参数与索引','一次普通 Plan → 一次 launch'],'green')
c.box(520,354,400,145,'⑤ Device：逐 Channel 执行',['一个活跃 Channel → 一个 block','Batch → Work → funcId 分派'],'purple')
c.box(40,354,400,145,'⑥ Completion：完成依赖',['stream / event 发布完成点','Host 返回与 GPU 完成分开'],'orange')
c.line([(1000,425),(920,425)]);c.line([(520,425),(440,425)])
c.text(40,556,'不要跨层混读：Task 是请求；Work 是元数据；Batch 是引用；Plan 是提交。',23,bold=True)
c.text(40,598,'多 rank 各自规划与匹配；图中没有中心调度器，也没有把用户 payload 放进参数包。',20)
c.save()

c=Canvas('streams','多用户 stream：前序汇合，本轮完成后再发散','A/B 在 s0，C 在 s1；新流头插得到 s1 → s0，因此选择 s1 启动',650)
c.text(40,150,'用户流 / 阶段',20,bold=True)
for x,t in [(270,'前序工作'),(690,'本轮 NCCL'),(1120,'后序工作')]:c.text(x,150,t,21,bold=True)
c.text(40,236,'s0',23,bold=True);c.text(40,396,'s1',23,bold=True)
c.box(220,180,265,100,'s0 前序',['scratchEvent 记录'],'blue')
c.box(220,340,265,100,'s1 前序',['同流顺序'],'blue')
c.box(650,340,310,100,'s1 = launchStream',['Plan 0：A / B / C'],'green')
c.box(1100,180,290,100,'s0 后续',['等待本轮完成事件'],'orange')
c.box(1100,340,290,100,'s1 后续',['同流接在 kernel 之后'],'orange')
c.line([(485,230),(550,230),(550,365),(650,365)],True)
c.line([(485,390),(650,390)])
c.line([(960,390),(1030,390),(1030,230),(1100,230)],True)
c.line([(960,412),(1100,412)])
c.text(580,310,'等待 s0 前序',17,'#54677e');c.text(974,310,'finishedEvent',17,'#54677e')
c.text(40,503,'虚线 = event 依赖；横向位置只区分阶段，不表示真实耗时。',20,bold=True)
c.text(40,541,'内部 deviceStream 也接入前后依赖；本图省略 Graph 与可选 implicit launch ordering 分支。',18)
c.text(40,579,'A/B/C 必须符合 Group 使用约束；本例 buffers 互不依赖，不能从 API 次序推断跨 Channel 串行完成。',18)
c.save()

c=Canvas('batches','同一份 Work 可被两个 Channel 引用','构造条件：普通 Ring + Simple、2 Channel、三份描述装入一个 Plan，无 extension Batch',760)
c.text(40,138,'Plan 0 的 Work 存储：只保存一次',21,bold=True)
c.box(40,160,410,100,'W0 = A / X',['输入 16 KiB；Channel 0'],'blue')
c.box(515,160,410,100,'W1 = B / X',['输入 32 KiB；Channel 0 / 1'],'green')
c.box(990,160,410,100,'W2 = C / Y',['输入 16 KiB；Channel 1'],'orange')
c.text(40,311,'Channel 执行序列：同色标签引用同一 Work；两行可独立推进',21,bold=True)
c.text(40,403,'Channel 0',22,bold=True)
c.box(245,335,610,125,'Batch 0 / X',[],'purple')
for x,w,label,color in [(265,255,'W0：A 全部','blue'),(550,280,'W1：B 前半','green')]:
    fill,stroke=COLORS[color]
    c.items.append(f'<rect x="{x}" y="392" width="{w}" height="47" rx="6" fill="{fill}" stroke="{stroke}"/>')
    c.text(x+16,422,label,20,stroke,True)
c.line([(520,415),(548,415)])
c.text(40,553,'Channel 1',22,bold=True)
c.box(245,495,610,105,'Batch 1 / X',['W1：B 后半'],'green')
c.box(1000,495,400,105,'Batch 2 / Y',['W2：C 全部'],'orange')
c.line([(855,550),(1000,550)]);c.text(865,525,'nextJump=1',17)
c.text(40,652,'finishPlan 扁平数组： [0] Channel 0 首批  |  [1] Channel 1 首批  |  [2] Channel 1 后继',21,bold=True)
c.text(40,694,'block 0 从 [0] 开始；block 1 从 [1] 开始，再沿 nextJump 跳到 [2]。',20)
c.save()

c=Canvas('args','Args 参数布局：有效长度与 4 KiB 形参容量分开','64 位常规 ABI 手算；Header=32 B，Batch=16 B，普通 Work=128 B；未执行 sizeof',690)
c.text(40,145,'参数包地址顺序（框宽不代表字节比例）',22,bold=True)
c.box(40,180,300,105,'Header / 32 B',['偏移 [0,32)'],'blue')
c.box(365,180,455,105,'Batch[0..2] / 48 B',['偏移 [32,80)'],'purple')
c.box(845,180,555,105,'W0 / W1 / W2 / 384 B',['偏移 [80,464)'],'green')
c.text(40,343,'Batch 0：offsetBase=80，offsetBitset=0b11',22,bold=True)
c.text(40,385,'bit 0 → 80 + 0×128 = 80 → W0；bit 1 → 80 + 1×128 = 208 → W1',21)
c.text(40,435,'Batch 1：base=208 / bits=1 → 同一份 W1；Batch 2：base=336 / bits=1 → W2',21)
c.text(40,493,'有效长度 = 32 + 3×16 + 3×128 = 464 B',25,'#2563a7',True)
c.text(40,538,'原生 Driver packed extra 使用有效长度；SDC200 Runtime 方案提出 Host 可读容量补足 4096 B。',19)
c.text(40,578,'这里存的是 buffer 地址等描述，用户通信 payload 仍在参数外；FIFO 模式使用另一套基址。',19)
c.save()

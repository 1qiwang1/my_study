// Rebuild the original Window diagram, static reader, and local render checks.
const fs = require('fs'), path = require('path');
const { pathToFileURL } = require('url');
const root = path.resolve(__dirname, '..');
const deps = path.join(process.env.USERPROFILE, '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules');
const load = name => { try { return require(name); } catch { return require(path.join(deps, name)); } };
const { marked } = load('marked');
const prefix = 'SDCSW-1198-2026-10-30-window-';
const pages = [
  'wiki/concepts/通信/NCCL Window 注册与生命周期.md',
  'wiki/summaries/摘要-SDCSW-1198-Window-Register方案.md'
];
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="900" viewBox="0 0 1280 900" role="img" aria-labelledby="title desc">
<title id="title">Window：寻址、发布与回收</title><desc id="desc">上部比较NCCL VMM规则布局与SCCL IPC peer表；中部展示Host准备元数据后Device使用；下部强调设备停止、映射引用和最终回收分别判断。</desc>
<defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0 0L10 4L0 8Z" fill="#52738f"/></marker></defs>
<style>text{font-family:'Microsoft YaHei','Segoe UI',sans-serif;fill:#193b53}.title{font-size:30px;font-weight:700}.head{font-size:24px;font-weight:650}.body{font-size:21px}.code{font-family:Consolas,'Microsoft YaHei',monospace;font-size:20px}.note{font-size:19px;fill:#506b7c}.box{fill:#edf5fc;stroke:#8daec8;stroke-width:2}.arrow{stroke:#52738f;stroke-width:3;fill:none;marker-end:url(#arrow)}</style>
<rect width="1280" height="900" fill="#fff"/>
<text class="title" x="32" y="46">Window：先建立访问关系，再按协议使用与回收</text>
<text class="note" x="32" y="80">本库原创示意 · 依据 SDCSW-1198 / 2026-10-30 剪藏 · 无实测布局或耗时含义</text>
<rect class="box" x="32" y="110" width="590" height="188" rx="12"/>
<text class="head" x="52" y="146">材料中的 NCCL 2.30.7 VMM 背景</text>
<text class="body" x="52" y="186">在本进程按固定 stride 安排 peer 映射</text>
<text class="code" x="52" y="226">windowFlatBase + p × strideBytes</text>
<text class="note" x="52" y="266">得到 peer 窗口起点；再加窗口内 byte offset</text>
<rect x="650" y="110" width="598" height="188" rx="12" fill="#edf8f1" stroke="#8bb49a" stroke-width="2"/>
<text class="head" x="670" y="146">SCCL 无 VMM：IPC_TABLE 方案</text>
<text class="body" x="670" y="186">导入 allocation，逐 peer 保存窗口起点</text>
<text class="code" x="670" y="226">peerUserBase[p] = importBase[p]</text>
<text class="code" x="670" y="266">                  + remoteUserOffset[p]</text>
<text class="head" x="32" y="343">SCCL 元数据：Host 准备 → 发布完成 → Device 使用</text>
<rect class="box" x="32" y="370" width="260" height="162" rx="12"/>
<text class="head" x="50" y="407">Host 注册 / 建表</text>
<text class="body" x="50" y="448">交换本次窗口区间</text>
<text class="body" x="50" y="487">取得 / 复用 import</text>
<path class="arrow" d="M292 450H340"/>
<rect class="box" x="350" y="370" width="260" height="162" rx="12"/>
<text class="head" x="368" y="407">H2D 与注册同步</text>
<text class="body" x="368" y="448">descriptor + peer 表</text>
<text class="body" x="368" y="487">及所属 group 完成</text>
<path class="arrow" d="M610 450H658"/>
<rect class="box" x="668" y="370" width="260" height="162" rx="12"/>
<text class="head" x="686" y="407">Kernel accessor</text>
<text class="body" x="686" y="448">传 win 的设备地址</text>
<text class="body" x="686" y="487">读 peer 表 + offset</text>
<path class="arrow" d="M928 450H976"/>
<rect class="box" x="986" y="370" width="262" height="162" rx="12"/>
<text class="head" x="1004" y="407">Payload / 协议</text>
<text class="body" x="1004" y="448">实际 load / store</text>
<text class="body" x="1004" y="487">barrier / LL 保证顺序</text>
<text class="note" x="32" y="573">win 非空仍须等注册成功完成；元数据 H2D 不复制应用 payload；取址不证明数据就绪。</text>
<text class="head" x="32" y="622">回收的三个条件：每类资源按对应条件释放</text>
<rect x="32" y="646" width="380" height="150" rx="12" fill="#fff6e8" stroke="#c8ad7c" stroke-width="2"/>
<text class="head" x="50" y="684">① 相关设备访问已结束</text>
<text class="body" x="50" y="725">才可撤销窗口入口与元数据</text>
<text class="note" x="50" y="766">timeout / abort 返回不足以证明</text>
<path class="arrow" d="M412 721H440"/>
<rect x="450" y="646" width="380" height="150" rx="12" fill="#fff6e8" stroke="#c8ad7c" stroke-width="2"/>
<text class="head" x="468" y="684">② 本地映射引用已解除</text>
<text class="body" x="468" y="725">共享 import 最后一个引用归零</text>
<text class="note" x="468" y="766">close 使用原始导入指针</text>
<path class="arrow" d="M830 721H858"/>
<rect x="868" y="646" width="380" height="150" rx="12" fill="#fff6e8" stroke="#c8ad7c" stroke-width="2"/>
<text class="head" x="886" y="684">③ 实际存储满足回收条件</text>
<text class="body" x="886" y="725">还须检查远端引用与驱动保护</text>
<text class="note" x="886" y="766">必要时由库持有并延迟释放</text>
<text class="note" x="32" y="842">USER 注销保留应用 buffer；RESOURCE 由库管理；正常延迟回收与异常隔离分别处理。</text>
<text class="note" x="32" y="879">范围：§3.2–3.3、§7.3–7.7、§10；省略完整控制交换和协议；不推定 Multimem / GIN / TMA 支持。</text>
</svg>`;
fs.writeFileSync(path.join(__dirname, prefix + 'address-original.svg'), svg);
function render(file) {
  let md = fs.readFileSync(path.join(root, file), 'utf8').replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, '');
  md = md.replace(/!\[\[Assets\/([^\]]+)\]\]/g, (_, name) => `<figure><img src="${encodeURI(name)}" alt="Window寻址与生命周期原创示意"></figure>`);
  md = md.replace(/\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g, (_, dest, label) => {
    const [target, anchor] = dest.split('#');
    const actual = fs.existsSync(path.join(root, target)) ? target : target + '.md';
    return `[${label || target.split('/').pop()}](../${encodeURI(actual)}${anchor ? '#' + encodeURIComponent(anchor) : ''})`;
  });
  return `<article><p class="source"><a href="../${encodeURI(file)}">Markdown 主文</a></p>${marked.parse(md, { gfm: true })}</article>`;
}
const css = `*{box-sizing:border-box}body{margin:0;background:#eef3f6;color:#203c50;font:17px/1.85 'Microsoft YaHei','Segoe UI',sans-serif}main{max-width:1130px;margin:auto;padding:26px 42px;background:white}article+article{margin-top:90px;padding-top:35px;border-top:5px solid #7a9bb0}h1{font-size:31px;line-height:1.5}h2{font-size:25px;margin-top:42px;border-bottom:2px solid #dce6ed}h3{font-size:21px;margin-top:30px}a{color:#165e90}p,li,td,th,a{overflow-wrap:anywhere}table{width:100%;border-collapse:collapse;table-layout:fixed;font-size:14px;line-height:1.75;margin:20px 0}th,td{padding:11px;border:1px solid #c6d7e3;text-align:left;vertical-align:top}th{background:#edf4fa}code{font:0.88em Consolas,monospace;background:#eef4f8;border-radius:3px;padding:1px 3px}pre{padding:18px;background:#19364d;color:#f1f7fa;white-space:pre-wrap}pre code{background:none}figure{margin:25px 0}figure img{width:100%;height:auto;display:block}.source{font-size:14px;color:#546e80}@media(max-width:800px){main{padding:18px}h1{font-size:26px}h2{font-size:22px}table{font-size:13px}td,th{padding:7px}figure{overflow-x:auto}figure img{width:1000px;max-width:none}}`;
fs.writeFileSync(path.join(__dirname, prefix + 'reader.html'), `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Window Register：主卡与摘要</title><style>${css}</style></head><body><main><p class="source">2026-10-30 · 本地资料整理 · 作者模拟器报告未经独立复现，硬件性能未测。窄屏图可横向滚动。</p>${pages.map(render).join('')}</main></body></html>`);
async function verify() {
  const { chromium } = load('playwright');
  const edge = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
  const browser = await chromium.launch({ headless: true, ...(fs.existsSync(edge) ? { executablePath: edge } : {}) });
  const tab = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
  const qaDir = process.argv[2];
  if (qaDir) fs.mkdirSync(qaDir, { recursive: true });
  await tab.goto(pathToFileURL(path.join(__dirname, prefix + 'address-original.svg')).href);
  await tab.evaluate(() => document.fonts.ready);
  const svgIssues = await tab.evaluate(() => [...document.querySelectorAll('text')].filter(t => { const b=t.getBBox();return b.x<0||b.y<0||b.x+b.width>1280||b.y+b.height>900; }).map(t => t.textContent));
  await tab.locator('svg').screenshot({ path: path.join(__dirname, prefix + 'address-preview.png') });
  await tab.goto(pathToFileURL(path.join(__dirname, prefix + 'reader.html')).href);
  await tab.evaluate(() => document.fonts.ready);
  const checks = [];
  for (const width of [1440, 760]) {
    await tab.setViewportSize({ width, height: 1000 });
    const state = await tab.evaluate(() => ({ width:innerWidth,documentWidth:document.documentElement.scrollWidth,height:document.documentElement.scrollHeight,images:[...document.images].map(i=>i.complete&&i.naturalWidth>0),wideCells:[...document.querySelectorAll('td,th')].filter(e=>e.scrollWidth>e.clientWidth+2).length,tables:document.querySelectorAll('table').length }));
    checks.push(state);
    if (qaDir) {
      for(let y=0,i=0;y<state.height;y+=900,i++) {
        await tab.evaluate(y=>scrollTo(0,y),y);
        await tab.screenshot({path:path.join(qaDir,`${width}-${String(i).padStart(2,'0')}.png`)});
      }
      if(width===760) {
        const figure=tab.locator('figure').first();
        await figure.evaluate(e=>e.scrollLeft=e.scrollWidth);
        await figure.screenshot({path:path.join(qaDir,'760-diagram-right.png')});
      }
    }
  }
  console.log(JSON.stringify({svgIssues,checks}));
  await browser.close();
  if(svgIssues.length||checks.some(s=>s.documentWidth>s.width||s.wideCells||s.images.some(v=>!v)))process.exitCode=1;
}
verify().catch(e=>{console.error(e);process.exitCode=1});

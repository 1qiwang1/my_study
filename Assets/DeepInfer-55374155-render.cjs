// Rebuild the original explanatory SVG and static reading copy; no inference is run.
// Use bundled Node dependencies, or set CODEX_NODE_MODULES to their directory.
const fs = require('fs'), path = require('path');
const root = path.resolve(__dirname, '..');
const deps = process.env.CODEX_NODE_MODULES || path.join(process.env.USERPROFILE, '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules');
const load = name => { try { return require(name); } catch { return require(path.join(deps, name)); } };
const { marked } = load('marked');
const prefix = 'DeepInfer-55374155-';
const report = 'output/技术报告/DeepInfer调研报告-架构机制与开源边界.md';
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720" role="img" aria-labelledby="title desc">
<title id="title">DeepInfer 离线引擎执行与状态边界</title><desc id="desc">请求通过 LLM、LLMEngine、C++ Scheduler 到 Worker，设备计算和结果处理协作；内部KV缓冲与外部缓存服务分开。</desc>
<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#42627b"/></marker></defs>
<style>text{font-family:'Microsoft YaHei','Segoe UI',sans-serif;fill:#19344c} .head{font-size:28px;font-weight:700}.name{font-size:21px;font-weight:650}.detail{font-size:18px}.note{font-size:17px;fill:#527087}.arrow{fill:none;stroke:#42627b;stroke-width:2.5;marker-end:url(#arrow)}.box{fill:#edf5ff;stroke:#76a5c9;stroke-width:2}</style>
<rect width="1280" height="720" fill="#fff"/>
<text class="head" x="42" y="52">DeepInfer：请求、调度、设备执行与返回</text>
<text class="note" x="42" y="85">本库原创示意 · 55374155 · 箭头表示组织与依赖关系，不代表实测耗时</text>
<rect class="box" x="40" y="125" width="245" height="130" rx="14"/>
<text class="name" x="60" y="161">LLM.generate()</text><text class="detail" x="60" y="197">token / 参数 → 请求</text><text class="detail" x="60" y="229">参数复制、ID、入队</text>
<rect class="box" x="355" y="125" width="245" height="130" rx="14"/>
<text class="name" x="375" y="161">LLMEngine.step()</text><text class="detail" x="375" y="197">调用 C++ Scheduler</text><text class="detail" x="375" y="229">组织 metadata / 状态</text>
<rect class="box" x="670" y="125" width="260" height="130" rx="14"/>
<text class="name" x="690" y="161">Worker</text><text class="detail" x="690" y="197">execute_model_step()</text><text class="detail" x="690" y="229">前向、后处理、采样</text>
<path class="arrow" d="M285 190 H350"/><path class="arrow" d="M600 190 H665"/>
<rect x="980" y="125" width="260" height="300" rx="14" fill="#f0f8f3" stroke="#78a58c" stroke-width="2"/>
<text class="name" x="1000" y="164">设备 KV / state</text><text class="detail" x="1000" y="203">CacheEngine 管缓冲</text><text class="detail" x="1000" y="241">block KV / SWA 状态</text><text class="detail" x="1000" y="279">clone / zero / 复用</text>
<text class="note" x="1000" y="330">外部完整缓存服务</text><text class="note" x="1000" y="362">另有跨请求命中与存储</text><text class="note" x="1000" y="394">本次发布未完整提供</text>
<path class="arrow" d="M930 190 H975"/>
<rect class="box" x="670" y="330" width="260" height="170" rx="14"/>
<text class="name" x="690" y="368">设备模型 / 算子</text><text class="detail" x="690" y="406">Attention DP + MoE EP</text><text class="detail" x="690" y="442">EPLB / bounded replay</text><text class="detail" x="690" y="478">草稿验证 + sample</text>
<path class="arrow" d="M800 255 V325"/>
<rect x="355" y="330" width="245" height="170" rx="14" fill="#fff7e8" stroke="#c5a16a" stroke-width="2"/>
<text class="name" x="375" y="368">结果 / 在途状态</text><text class="detail" x="375" y="406">当前设备工作与</text><text class="detail" x="375" y="442">上一轮 CPU 后处理重叠</text><text class="detail" x="375" y="478">结束时 flush 排空</text>
<path class="arrow" d="M670 415 H605"/>
<rect class="box" x="40" y="330" width="245" height="170" rx="14"/>
<text class="name" x="60" y="368">_run_engine()</text><text class="detail" x="60" y="406">clone 池化输出</text><text class="detail" x="60" y="442">按 request ID 收集</text><text class="detail" x="60" y="478">返回 token / 文本</text>
<path class="arrow" d="M355 415 H290"/>
<rect x="40" y="550" width="1200" height="115" rx="12" fill="#f5f7fa"/>
<text class="detail" x="62" y="585">关键边界：已提交设备工作 ≠ 已完成；已调度完请求 ≠ 在途结果已排空。</text>
<text class="detail" x="62" y="620">内部 KV 缓冲 ≠ 完整缓存服务；实现 CP 支持 ≠ 官方当前生产配置使用 CP。</text>
<text class="note" x="42" y="699">来源：entrypoints/llm.py · engine/llm_engine.py · csrc/engine/scheduler.hpp · worker/worker.py / cache_engine.py</text>
</svg>`;
fs.writeFileSync(path.join(__dirname, prefix + 'engine-flow-original.svg'), svg);
let md = fs.readFileSync(path.join(root, report), 'utf8').replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/, '');
md = md.replace(/!\[\[Assets\/([^\]]+)\]\]/g, (_, name) => `<figure><img src="${encodeURI(name)}" alt="${name}" loading="eager"></figure>`);
md = md.replace(/\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g, (_, target, label) => {
  const [file, anchor] = target.split('#');
  const actual = fs.existsSync(path.join(root, file)) ? file : file + '.md';
  return `[${label || file.split('/').pop()}](../${encodeURI(actual)}${anchor ? '#' + encodeURIComponent(anchor) : ''})`;
});
md = md.replace(/\.\.\/\.\.\/Assets\//g, '');
let html = marked.parse(md, { gfm: true }), toc = [], n = 0;
html = html.replace(/<h([23])>(.*?)<\/h\1>/g, (_, level, title) => { const id = 's' + (++n); toc.push(`<a class="d${level}" href="#${id}">${title.replace(/<[^>]+>/g, '')}</a>`); return `<h${level} id="${id}">${title}</h${level}>`; });
const page = `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>DeepInfer 调研报告</title><style>
*{box-sizing:border-box}body{margin:0;background:#eef3f8;color:#20364c;font:17px/1.85 'Microsoft YaHei','Segoe UI',sans-serif}aside{position:fixed;left:0;top:0;width:282px;height:100vh;overflow:auto;background:#f7fafc;padding:22px 18px;border-right:1px solid #d4dfeb}aside b{display:block;font-size:20px;margin-bottom:16px}aside a{display:block;font-size:13px;padding:3px 0;text-decoration:none;line-height:1.65}.d3{padding-left:12px}main{margin-left:282px;padding:35px 42px 70px;background:white;max-width:1510px}h1{font-size:31px;line-height:1.5}h2{font-size:25px;margin-top:50px;padding-bottom:8px;border-bottom:2px solid #dce7f0}h3{font-size:21px;margin-top:32px}a{color:#155f9d;overflow-wrap:anywhere}p,li,td{overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;table-layout:fixed;font-size:14px;line-height:1.8;margin:22px 0}td,th{border:1px solid #cddae7;padding:10px;vertical-align:top}th{text-align:left;background:#e9f1f8}tr:nth-child(even){background:#f8fafc}code{font:0.86em Consolas,monospace;background:#edf3f8;padding:2px 4px;border-radius:4px}pre{background:#173046;color:#e6f3ff;white-space:pre-wrap;padding:20px;border-radius:10px}pre code{background:none}figure{margin:24px 0}img{display:block;width:100%;height:auto;border:1px solid #dce6ef;border-radius:8px}blockquote{margin-left:0;padding:9px 20px;border-left:4px solid #4381ae;background:#f2f7fb;font-size:15px}h2,h3{scroll-margin-top:20px}@media(max-width:1000px){aside{position:static;width:auto;height:auto;max-height:230px}main{margin:0;padding:22px}table{font-size:13px}}
</style></head><body><aside><b>DeepInfer 调研报告</b>${toc.join('')}</aside><main><blockquote>静态阅读副本 · 2026-10-28 · commit 55374155<br>文档、源码与官方图表调研；未执行GPU/NPU实验。<br><a href="../${report}">打开 Markdown 主文</a></blockquote>${html}</main></body></html>`;
fs.writeFileSync(path.join(__dirname, prefix + 'reader.html'), page);
async function verify() {
  const { chromium } = load('playwright'), { pathToFileURL } = require('url');
  const edge = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
  const browser = await chromium.launch({ headless: true, ...(fs.existsSync(edge) ? { executablePath: edge } : {}) });
  const tab = await browser.newPage({ viewport: { width: 1600, height: 1100 }, deviceScaleFactor: 1 });
  await tab.goto(pathToFileURL(path.join(__dirname, prefix + 'engine-flow-original.svg')).href);
  await tab.evaluate(() => document.fonts.ready);
  const svgIssues = await tab.evaluate(() => [...document.querySelectorAll('text')].map(t => ({ text: t.textContent, box: (() => { const b = t.getBBox(); return { x: b.x, y: b.y, width: b.width, height: b.height }; })() })).filter(t => t.box.x < 0 || t.box.y < 0 || t.box.x + t.box.width > 1280 || t.box.y + t.box.height > 720));
  await tab.locator('svg').screenshot({ path: path.join(__dirname, prefix + 'engine-flow-preview.png') });
  await tab.goto(pathToFileURL(path.join(__dirname, prefix + 'reader.html')).href);
  await tab.evaluate(() => document.fonts.ready);
  const qa = await tab.evaluate(() => ({ width: innerWidth, documentWidth: document.documentElement.scrollWidth, height: document.documentElement.scrollHeight, images: [...document.images].map(i => ({ src: i.getAttribute('src'), loaded: i.complete && i.naturalWidth > 0 })), headings: document.querySelectorAll('h2,h3').length, tables: document.querySelectorAll('table').length, wideCells: [...document.querySelectorAll('td,th')].filter(e => e.scrollWidth > e.clientWidth + 2).length }));
  const qaDir = process.argv[2];
  if (qaDir) {
    fs.mkdirSync(qaDir, { recursive: true });
    for (let y = 0, i = 0; y < qa.height; y += 1000, i++) { await tab.evaluate(y => scrollTo(0, y), y); await tab.screenshot({ path: path.join(qaDir, `page-${String(i).padStart(2, '0')}.png`) }); }
    fs.writeFileSync(path.join(qaDir, 'qa.json'), JSON.stringify({ qa, svgIssues }, null, 2));
  }
  await tab.setViewportSize({ width: 800, height: 1100 });
  const narrow = await tab.evaluate(() => ({ width: innerWidth, documentWidth: document.documentElement.scrollWidth }));
  console.log(JSON.stringify({ qa, svgIssues, narrow }));
  await browser.close();
  if (svgIssues.length || qa.images.some(i => !i.loaded) || qa.documentWidth > qa.width || qa.wideCells || narrow.documentWidth > narrow.width) process.exitCode = 1;
}
verify().catch(e => { console.error(e); process.exitCode = 1; });

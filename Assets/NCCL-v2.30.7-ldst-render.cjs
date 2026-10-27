/* Derived static HTML and browser-rendered PNG previews. No GPU execution.
 * Requires marked and playwright. CODEX_NODE_MODULES may specify their parent.
 * node Assets/NCCL-v2.30.7-ldst-render.cjs [QA output directory]
 */
const fs=require('fs'),path=require('path');
const root=path.resolve(__dirname,'..');
const deps=process.env.CODEX_NODE_MODULES || path.join(process.env.USERPROFILE||'','\.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules');
function dep(name){try{return require(name)}catch{return require(path.join(deps,name))}}
const {marked}=dep('marked');
const P='NCCL-v2.30.7-ldst-';
const mdPath=path.join(root,'output/技术报告/NCCL访存与同步语义-从ld-st到跨GPU协议.md');
let md=fs.readFileSync(mdPath,'utf8').replace(/^---\r?\n[\s\S]*?\r?\n---\r?\n/,'');
md=md.replace(/!\[\[Assets\/([^\]]+)\]\]/g,(_,p)=>`<figure><img src="${encodeURI(p)}" alt="${p}" loading="eager"></figure>`);
md=md.replace(/\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g,(_,p,label)=>{
 const [file,fragment]=p.split('#');const target=fs.existsSync(path.join(root,file))?file:file+'.md';
 return `[${label||p.split('/').pop()}](../${encodeURI(target)}${fragment?'#'+encodeURIComponent(fragment):''})`;
});
let html=marked.parse(md,{gfm:true});
let toc=[],i=0;
html=html.replace(/<h([23])>(.*?)<\/h\1>/g,(_,n,t)=>{const id=`section-${++i}`;toc.push(`<a class="depth-${n}" href="#${id}">${t.replace(/<[^>]+>/g,'')}</a>`);return `<h${n} id="${id}">${t}</h${n}>`});
html=html.replace(/\.\.\/\.\.\/Assets\//g,'');
const page=`<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NCCL 访存与同步语义</title><style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;color:#20364b;background:#f2f5f9;font:17px/1.85 "Microsoft YaHei","Segoe UI",sans-serif}aside{position:fixed;left:0;top:0;width:270px;height:100vh;overflow:auto;padding:22px 18px;border-right:1px solid #d9e1eb;background:#f8fafc}aside strong{display:block;margin-bottom:14px}aside a{display:block;font-size:13px;line-height:1.7;color:#42617b;padding:4px 0;text-decoration:none}.depth-3{padding-left:14px}main{max-width:1220px;margin:0 30px 0 300px;padding:36px 44px 70px;background:white}h1{font-size:32px;line-height:1.5}h2{font-size:25px;margin-top:52px;padding-bottom:8px;border-bottom:2px solid #e1e9f1}h3{font-size:21px;margin-top:36px}h2,h3{scroll-margin-top:20px}a{color:#1a62a1;overflow-wrap:anywhere}p,li,td{overflow-wrap:anywhere}table{border-collapse:collapse;width:100%;table-layout:fixed;font-size:15px;line-height:1.75;margin:22px 0}th,td{border:1px solid #cfdae5;padding:10px 12px;vertical-align:top}th{background:#eaf1f8;text-align:left}tr:nth-child(even){background:#f8fafc}code{font-family:Consolas,monospace;background:#edf2f7;padding:1px 4px;border-radius:4px;font-size:.87em}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:20px;background:#142c40;color:#e5f2ff;border-radius:10px}pre code{background:none;padding:0}figure{margin:26px 0}figure img{width:100%;height:auto;display:block;border:1px solid #dce5ed;border-radius:8px}blockquote{border-left:4px solid #4788b4;margin-left:0;padding-left:20px}.notice{padding:14px 18px;background:#edf6f3;border-left:4px solid #16836f;font-size:14px}strong{font-weight:650}@media(max-width:1000px){aside{position:static;width:auto;height:auto;max-height:220px}main{margin:0;padding:22px;max-width:none}table{font-size:13px}th,td{padding:8px}}
</style></head><body><aside><strong>NCCL 访存与同步语义</strong>${toc.join('')}</aside><main><div class="notice">静态阅读副本 · NCCL v2.30.7-1 / 73cf1122 · 规范、源码核对与构造例子；无 GPU 实测。<br>主文：<a href="../output/技术报告/NCCL访存与同步语义-从ld-st到跨GPU协议.md">Markdown 报告</a></div>${html}</main></body></html>`;
fs.writeFileSync(path.join(__dirname,P+'reader.html'),page);
async function render(){
 const {chromium}=dep('playwright');
 const edge=path.join(process.env['PROGRAMFILES(X86)']||'C:/Program Files (x86)','Microsoft/Edge/Application/msedge.exe');
 const options={headless:true,args:['--disable-gpu']};
 if(fs.existsSync(edge))options.executablePath=edge;
 const browser=await chromium.launch(options);const page=await browser.newPage({viewport:{width:1500,height:1100},deviceScaleFactor:1});
 const {pathToFileURL}=require('url');
 const svgs=fs.readdirSync(__dirname).filter(x=>x.startsWith(P)&&x.endsWith('-original.svg'));
 let svgIssues=[];
 for(const f of svgs){
   await page.goto(pathToFileURL(path.join(__dirname,f)).href);await page.evaluate(()=>document.fonts.ready);
   const svg=page.locator('svg');await svg.screenshot({path:path.join(__dirname,f.replace('-original.svg','-preview.png'))});
   const out=await page.evaluate(()=>{let root=document.querySelector('svg').getBBox();return [...document.querySelectorAll('text')].map(t=>({text:t.textContent,b:t.getBBox()})).filter(x=>x.b.x<0||x.b.x+x.b.width>1280||x.b.y<0)});svgIssues.push({f,out});
 }
 await page.goto(pathToFileURL(path.join(__dirname,P+'reader.html')).href);await page.evaluate(()=>document.fonts.ready);
 const qa=await page.evaluate(()=>({width:innerWidth,documentWidth:document.documentElement.scrollWidth,height:document.documentElement.scrollHeight,images:[...document.images].map(x=>({src:x.getAttribute('src'),loaded:x.complete&&x.naturalWidth>0})),headings:document.querySelectorAll('h2,h3').length,tables:document.querySelectorAll('table').length,emptyLinks:[...document.querySelectorAll('a')].filter(x=>!x.getAttribute('href')).length}));
 const qaDir=process.argv[2];
 if(qaDir){fs.mkdirSync(qaDir,{recursive:true});
   const total=qa.height;
   for(let y=0,n=0;y<total;y+=950,n++){await page.evaluate(y=>scrollTo(0,y),y);await page.screenshot({path:path.join(qaDir,`reader-${String(n).padStart(2,'0')}.png`)});}
   fs.writeFileSync(path.join(qaDir,'render-check.json'),JSON.stringify({qa,svgIssues},null,2));
 }
 console.log(JSON.stringify({qa,svgIssues}));await browser.close();
}
render().catch(e=>{console.error(e);process.exit(1)});

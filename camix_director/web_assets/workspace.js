/* Shared navigation. All routes stay on this origin and in the authorized tab. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const surface = document.body.dataset.surface;
  const statusNames={queued:'准备中',running:'运行中',completed:'已完成',failed:'失败',cancelled:'已停止',interrupted:'连接中断'};
  const stages={train:'策略训练',evaluate:'独立评估',replay:'策略回放',corpus:'创建语料',enrich:'增强特征',
    'director-compare':'导演策略对比',export:'策略导出',shadow:'影子测试',correct:'纠正草稿',gate:'候选验收',
    demo:'合成流程测试',index:'创建索引',extract:'提取特征',quality:'数据质量检查',features:'提取特征',
    'aesthetic-train':'画面偏好训练','timing-train':'切镜时机训练','episode-train':'事件训练','quality-evaluate':'质量评估',
    'fusion-train':'联合训练','quality-train':'质量训练','activity-train':'活动训练','narrative-train':'叙事训练'};
  function stageName(kind) {
    if(!kind.startsWith('v2_'))return kind;
    const key=kind.replace(/^v2_(stage_)?/,'');
    return 'V2 · '+(stages[key]||key);
  }
  function taskStatus(job){
    const p=job.progress;
    const lines=[stageName(job.kind)+' · '+(statusNames[job.status]||job.status)];
    if(p?.epochs)lines.push('第 '+p.epoch+' / '+p.epochs+' 轮');
    if(p?.batches)lines.push('批次 '+p.batch+' / '+p.batches);
    lines.push(job.output_relative||job.id);
    return lines.join('\n');
  }
  window.CamixWorkspace={stageName,statusNames,taskStatus};
  const icons = {
    grid:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
    film:'M3 4h18v16H3z M7 4v16M17 4v16M3 9h4m-4 6h4M17 9h4m-4 6h4',
    screen:'M4 4h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2V6q0-2 2-2 M12 18v3m-4 0h8 M6 11h3l2-4 3 8 2-4h2',
    sliders:'M3 6h5m4 0h9M3 12h11m4 0h3M3 18h3m4 0h11M8 4h4v4H8zM14 10h4v4h-4zM6 16h4v4H6z',
    jobs:'M4 5l1.5 1.5L8 4 M4 12l1.5 1.5L8 11 M4 19l1.5 1.5L8 18M12 5h9m-9 7h9m-9 7h9',
    compare:'M10 4H4v16h6 M14 4h6v16h-6 M12 2v20 M7 10l-2 2 2 2 M17 10l2 2-2 2',
    chart:'M4 3v17h17 M9 15v-4m5 4V6m5 9V9',
    database:'M4 6a8 3 0 1 0 16 0a8 3 0 1 0-16 0v12a8 3 0 0 0 16 0V6M4 12a8 3 0 0 0 16 0',
    box:'M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5',
    cpu:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
    upRight:'M6 18 18 6M7 6h11v11',right:'M10 6l6 6-6 6',arrow:'M4 12h16m-7-7 7 7-7 7',
    plus:'M5 12h14M12 5v14', menu:'M3 6h18M3 12h18M3 18h18', close:'M5 5l14 14M5 19 19 5',
    search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6',
    refresh:'M20 10a8 8 0 1 0-1 7M20 4v6h-6',
    cut:'M8.5 8.5a3 3 0 1 1-4-4 3 3 0 0 1 4 4L20 20M8.5 15.5a3 3 0 1 0-4 4 3 3 0 0 0 4-4L20 4',
    shield:'M12 2 4 5v6q0 7 8 11 8-4 8-11V5z M8 12l3 3 5-6',
    export:'M4 15v5h16v-5M12 16V3m-5 5 5-5 5 5',
    play:'M9 7l8 5-8 5zM22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
  };
  const icon = name => '<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24"><path d="'+icons[name]+'"/></svg>';
  const pages = [
    ['overview','工作区概览','grid','/'], ['jobs','任务中心','jobs','/#jobs'],
    ['review','事件与审片','film','/v2'], ['model','策略训练','sliders','/v2-model'],
    ['monitor','导播监看台','screen','/v2-monitor'], ['p6','导演偏好','compare','/v2-model#p6'],
    ['reports','评估报告','chart','/v2-model#reports'],
    ['train','模型训练','cpu','/#train'], ['data','数据与预览','database','/#data'],
    ['annotate','审片与标注','cut','/#annotate'], ['quality','质量与版本','shield','/#quality'],
    ['evaluate','评估与导出','export','/#evaluate'], ['experiments','实验与回放','play','/#experiments']
  ];
  const flows = {
    review: {project:'场次设置',screen:'审片标注',compare:'A/B 比较',review:'内容审核',features:'索引与特征'},
    model: {data:'特征与语料',train:'策略训练',special:'专项训练',replay:'评估回放',p5:'部署演练',p6:'导演纠正',reports:'报告'}
  };
  const home = surface==='home', monitor = surface==='monitor';
  const refresh = surface==='model'?'s-refresh':'refresh';
  const rail = pages.map(([key,label,i,path],n)=>{
    const title = {0:'工作空间',2:'导播工作流 · V2',7:'基础工具 · V1'}[n];
    const attrs = home && (path.startsWith('/#') || key==='overview') ? ' data-tab="'+key+'"' : '';
    return (title?'<div class="rail-section">'+title+'</div>':'')+
      '<a class="rail-link" data-key="'+key+'" href="'+path+'"'+attrs+'>'+icon(i)+label+'</a>';
  }).join('');
  document.body.insertAdjacentHTML('afterbegin',
    '<a class="skip-link" href="#main">跳至内容</a>'+
    '<div id="rail" class="rail"><div class="rail-head"><a href="/" class="wordmark">'+
    '<svg viewBox="0 0 36 36" width="35" height="35" aria-hidden="true"><path fill="#5ce4c3" d="M1 10Q1 4 7 4H23V12H10V24H23V32H7Q1 32 1 26Z"/><path fill="#c3f9e7" d="M34 6V30L15 18Z"/></svg>'+
    '<span>Camix<small>DIRECTOR LAB</small></span></a>'+
    '<button type="button" id="rail-close" aria-label="收起菜单">'+icon('close')+'</button></div>'+
    '<nav aria-label="主导航">'+rail+'</nav><div class="rail-bottom">'+icon('shield')+
    '<div>本地工作区<small>仅供研究 · 不控制直播</small></div></div></div>'+
    '<button id="rail-mask" aria-label="关闭菜单" hidden></button>'+
    '<div class="desk-bar"><button type="button" id="rail-open" aria-label="打开导航" aria-controls="rail" aria-expanded="false">'+icon('menu')+'</button>'+
    '<div class="crumb"><span>Camix</span>'+icon('right')+'<b id="breadcrumb"></b></div>'+
    '<button id="quick-open" type="button" aria-label="查找功能">'+icon('search')+'<span>查找功能</span><kbd>⌘ K</kbd></button>'+
    (home?'<span id="connection" class="pill" role="status">连接中</span>':'')+
    (monitor?'':'<button type="button" class="refresh-desk" id="'+refresh+'" title="刷新工作区" aria-label="刷新工作区">'+icon('refresh')+'</button>')+
    '</div><dialog class="desk-find" id="quick" aria-label="查找功能">'+
    '<div><input id="quick-input" type="search" placeholder="输入功能名称，例如：监看、审片、训练" aria-label="查找功能"><button type="button" aria-label="关闭搜索" id="quick-close">'+icon('close')+'</button></div>'+
    '<nav aria-label="搜索结果"></nav><p hidden>没有匹配的功能</p></dialog>');
  document.querySelectorAll('[data-icon]').forEach(el=>{el.innerHTML=icon(el.dataset.icon);});
  if(!/Mac|iPhone|iPad/.test(navigator.platform))$('quick-open').querySelector('kbd').textContent='Ctrl K';
  const mobile = matchMedia('(max-width: 1050px)');
  function drawer(open) {
    document.body.classList.toggle('rail-visible',open);
    $('rail-mask').hidden=!open;
    $('rail-open').setAttribute('aria-expanded',String(open));
    $('rail').inert=mobile.matches && !open;
    for(const el of document.querySelectorAll('body > main, .desk-bar, .page-heading, #steps')) el.inert=open;
    if(open) $('rail-close').focus();
    else if(mobile.matches && $('rail').contains(document.activeElement)) $('rail-open').focus();
  }
  $('rail-mask').onclick=$('rail-close').onclick=()=>drawer(false);
  $('rail-open').onclick=()=>drawer(true);
  $('rail').addEventListener('click',e=>{if(e.target.closest('a'))drawer(false);});
  mobile.addEventListener('change',()=>drawer(false));drawer(false);
  function highlight(key){
    const page=pages.find(p=>p[0]===key);
    if(!page)return;
    $('breadcrumb').textContent=page[1];
    document.title=page[1]+' · Camix';
    document.querySelectorAll('.rail-link').forEach(link=>{
      if(link.dataset.key===key)link.setAttribute('aria-current','page');
      else link.removeAttribute('aria-current');
    });
  }
  const steps=flows[surface];
  if(steps){
    const compact=matchMedia('(max-width: 820px)');
    const cards=[...document.querySelectorAll('main > aside > .card')];
    // Retain the same form nodes and permissions when collapsing the inspector.
    for(const [i,card] of cards.entries()){
      const heading=card.querySelector('h2');
      const group=document.createElement('details');
      const task=card.querySelector('#s-job,#job-status');
      const layout=()=>{group.open=(i===0 || !!task) && !compact.matches;};
      layout();
      compact.addEventListener('change',layout);
      const summary=document.createElement('summary');
      summary.textContent=heading.textContent;
      heading.remove();
      group.append(summary,...card.childNodes);
      card.append(group);
    }
    $('steps').innerHTML=Object.entries(steps).map(([id,label])=>'<a href="#'+id+'">'+label+'</a>').join('');
    function revealStep(){
      const nav=$('steps'),current=nav.querySelector('[aria-current]');
      if(!current)return;
      const item=current.getBoundingClientRect(),bar=nav.getBoundingClientRect();
      if(item.left<bar.left||item.right>bar.right)nav.scrollLeft+=item.left-bar.left-(bar.width-item.width)/2;
    }
    new ResizeObserver(revealStep).observe($('steps'));
    function activate(){
      const hash=location.hash.slice(1);
      const id=Object.hasOwn(steps,hash)?hash:surface==='model'?'train':'project';
      document.querySelectorAll('.workspace > section[data-step]').forEach(card=>{card.hidden=card.dataset.step!==id;});
      for(const link of $('steps').children){
        if(link.hash==='#'+id)link.setAttribute('aria-current','step');
        else link.removeAttribute('aria-current');
      }
      revealStep();
      highlight(['reports','p6'].includes(id)?id:surface);
      document.body.dataset.activeStep=id;
      if(surface==='model'){
        document.querySelector('.page-heading h1').textContent=$('breadcrumb').textContent;
        $('source-settings').open=['data','replay','p5'].includes(id);
      }
      window.dispatchEvent(new CustomEvent('camix-step',{detail:id}));
      window.scrollTo(0,0);
    }
    window.addEventListener('hashchange',activate);
    window.addEventListener('DOMContentLoaded',activate);
  }else if(home){
    window.addEventListener('camix-tab',e=>highlight(e.detail));
  }else highlight(surface);

  document.querySelector('.skip-link').onclick=e=>{
    e.preventDefault();$('main').tabIndex=-1;$('main').focus();$('main').scrollIntoView();
  };
  const quick=$('quick'), input=$('quick-input'), results=quick.querySelector('nav');
  const entries=[...pages.map(([id,label,i,path],n)=>[label+(n>=7?' · V1':''),path,i])];
  for(const [flow,items] of Object.entries(flows)){
    for(const [id,label] of Object.entries(items)){
      const path=(flow==='review'?'/v2':'/v2-model')+'#'+id;
      if(!entries.some(e=>e[1]===path))entries.push([label+' · V2',path,'right']);
    }
  }
  function search(){
    const q=input.value.trim().toLowerCase();
    results.innerHTML=entries.filter(([label])=>label.toLowerCase().includes(q))
      .map(([label,path,i])=>'<a href="'+path+'">'+icon(i)+label+'</a>').join('');
    quick.querySelector('p').hidden=results.childElementCount>0;
  }
  $('quick-open').onclick=()=>{input.value='';search();quick.showModal();input.focus();};
  $('quick-close').onclick=()=>quick.close();
  input.oninput=search;
  results.onclick=e=>{if(e.target.closest('a'))quick.close();};
  quick.onkeydown=e=>{
    if(e.key==='Enter'&&e.target===input) results.firstElementChild?.click();
    if(e.key==='ArrowDown'||e.key==='ArrowUp'){
      e.preventDefault();
      const node=e.target===input ? results.firstElementChild : e.key==='ArrowDown'?e.target.nextElementSibling:e.target.previousElementSibling;
      (node||input).focus();
    }
  };
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&!$('rail-mask').hidden)drawer(false);
    if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'&&!document.querySelector('dialog[open]')){
      e.preventDefault();drawer(false);$('quick-open').click();
    }
  });
  // Make long-running job stops deliberate, also on the V2 pages.
  if(steps){
    const confirm=document.createElement('dialog');
    confirm.className='desk-find';
    confirm.innerHTML='<h2>停止当前任务？</h2><p>将请求工作进程协作停止。未完成的训练轮次可能需要重做。</p><form method="dialog"><button value="cancel" autofocus>继续运行</button><button value="stop">确认停止</button></form>';
    document.body.append(confirm);
    const stop=$(surface==='model'?'s-stop':'stop');
    let approved=false;
    stop.addEventListener('click',e=>{
      if(approved)return;
      e.stopImmediatePropagation();confirm.returnValue='';confirm.showModal();
    },true);
    confirm.onclose=()=>{
      if(confirm.returnValue==='stop'&&!stop.disabled){
        approved=true;stop.click();approved=false;
      }
    };
  }
})();

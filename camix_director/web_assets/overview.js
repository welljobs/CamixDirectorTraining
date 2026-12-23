/* Read-only dashboard. Only completed, locally stored observations are plotted. */
(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const chart=$('ov-chart'), trace=$('ov-trace');
  let histories=[],cursor=null,review=null,request=0,lastCatalogue=0;
  const colors=['#0d9585','#7365d6'];
  const fmt=n=>Number.isFinite(n)?n.toFixed(4):'—';
  function canvas(canvas){
    const w=canvas.clientWidth,h=canvas.clientHeight;
    if(!w||!h)return null;
    const ratio=Math.min(devicePixelRatio||1,3);
    canvas.width=w*ratio;canvas.height=h*ratio;
    const ctx=canvas.getContext('2d');
    ctx.scale(ratio,ratio);
    ctx.font='11px system-ui,sans-serif';ctx.textBaseline='middle';
    return {ctx,w,h};
  }
  function trend(){
    const job=histories.find(x=>x.id===$('ov-run').value);
    const data=job?jobHistory(job):[];
    const last=data.length-1;
    const active=data[cursor??last];
    $('ov-empty').hidden=!!data.length;
    $('ov-training').textContent=fmt(active?.train_loss);
    $('ov-validation').textContent=fmt(active?.validation_loss);
    $('ov-epoch').textContent=active?'第 '+active.epoch+' 轮':'';
    const plot=canvas(chart);
    if(!plot||!active)return;
    const {ctx,w,h}=plot, l=54,r=w-17,t=15,b=h-27;
    const values=data.flatMap(v=>[v.train_loss,v.validation_loss]).filter(Number.isFinite);
    const low=Math.min(...values),high=Math.max(...values);
    const range=Math.max(high-low,Math.abs(high)*.03,1e-5);
    const min=Math.max(low<0?-Infinity:0,low-range*.16),max=high+range*.16;
    const x=i=>l+(r-l)*(last?i/last:.5),y=v=>b-(v-min)/(max-min)*(b-t);
    const digits=Math.min(6,Math.max(1,Math.ceil(-Math.log10((max-min)/4))+1));
    const ticks=Math.min(last,w<450?3:7);
    ctx.strokeStyle='#e6ebef';ctx.fillStyle='#758396';ctx.lineWidth=1;
    for(let i=0;i<=4;i++){
      const v=min+(max-min)*i/4;
      ctx.textAlign='right';ctx.fillText(v.toFixed(digits),l-10,y(v),l-12);
      ctx.beginPath();ctx.moveTo(l,y(v));ctx.lineTo(r,y(v));ctx.stroke();
    }
    ctx.textAlign='center';
    for(let i=0;i<=ticks;i++){
      const idx=Math.round(i/(ticks||1)*last);
      ctx.fillText(data[idx].epoch,x(idx),h-10);
    }
    if(cursor!=null){
      ctx.strokeStyle='#9caebc';ctx.setLineDash([3,3]);
      ctx.beginPath();ctx.moveTo(x(cursor),t);ctx.lineTo(x(cursor),b);ctx.stroke();ctx.setLineDash([]);
    }
    ['train_loss','validation_loss'].forEach((key,index)=>{
      const series=data.map((v,i)=>[x(i),v[key]]);
      const c=colors[index];
      ctx.strokeStyle=c;ctx.lineJoin='round';ctx.lineWidth=2.3;
      ctx.beginPath();
      let gap=true;
      for(const [px,v] of series){
        if(!Number.isFinite(v)){gap=true;continue;}
        if(gap)ctx.moveTo(px,y(v));else ctx.lineTo(px,y(v));
        gap=false;
      }
      ctx.stroke();
      if(index===0&&series.every(([,v])=>Number.isFinite(v))){
        const fill=ctx.createLinearGradient(0,t,0,b);fill.addColorStop(0,c+'25');fill.addColorStop(1,c+'02');
        ctx.lineTo(r,b);ctx.lineTo(l,b);ctx.closePath();ctx.fillStyle=fill;ctx.fill();
      }
      series.forEach(([px,v],i)=>{
        if(!Number.isFinite(v)||(last>16&&i!==(cursor??last)))return;
        ctx.beginPath();ctx.arc(px,y(v),i===cursor?4.7:3.4,0,Math.PI*2);
        ctx.fillStyle=c;ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=1.6;ctx.stroke();
      });
    });
    chart.setAttribute('aria-label','第 '+active.epoch+' 轮，训练损失 '+fmt(active.train_loss)+'，验证损失 '+fmt(active.validation_loss)+'。用左右方向键逐轮查看。');
  }
  function inspect(index){
    const n=jobHistory(histories.find(j=>j.id===$('ov-run').value)||{}).length;
    if(!n)return;
    cursor=Math.max(0,Math.min(n-1,index(n-1)));
    trend();
  }
  chart.onpointermove=e=>inspect(last=>Math.round(last*(e.offsetX-54)/Math.max(1,chart.clientWidth-71)));
  chart.onpointerleave=chart.onblur=()=>{cursor=null;trend();};
  chart.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight'].includes(e.key))return;
    e.preventDefault();inspect(last=>(cursor??last)+(e.key==='ArrowRight'?1:-1));
  };
  $('ov-run').onchange=()=>{cursor=null;trend();};
  function timeline(){
    const plot=canvas(trace);
    if(!plot||!review)return;
    const {ctx,w,h}=plot;
    const path=review.variant;
    const shots=[{time_s:0,camera_id:path.initial_program},...path.cuts];
    const ids=[...new Set(shots.map(s=>s.camera_id))];
    const duration=review.nominal_mean_shot_s*(review.cut_count+1);
    const visible=ids.slice(0,4);
    if(ids.length>4)visible[3]='其他';
    const top=23, height=(h-top)/Math.max(visible.length,2);
    const left=61, length=w-left-9;
    const inks=['#58dbbb','#83a9fe','#c0a3fa','#eabe85'];
    ctx.fillStyle='#99afc1';ctx.strokeStyle='#344555';ctx.lineWidth=1;
    for(let n=0;n<=4;n++){
      const px=left+n*length/4,sec=n*duration/4;
      ctx.textAlign=n===4?'right':n===0?'left':'center';
      ctx.fillText((duration<15?sec.toFixed(1):Math.round(sec))+'s',px,9);
      ctx.beginPath();ctx.moveTo(px,top);ctx.lineTo(px,h-1);ctx.stroke();
    }
    visible.forEach((id,i)=>{
      const y=top+i*height;
      ctx.fillStyle='#cbdae6';ctx.textAlign='left';ctx.fillText(id,1,y+height/2,53);
      ctx.fillStyle='#c7d6e70c';ctx.fillRect(left,y+3,length,height-6);
    });
    shots.forEach((s,i)=>{
      const lane=Math.min(3,ids.indexOf(s.camera_id)),x=left+length*s.time_s/duration;
      const span=length*((shots[i+1]?.time_s??duration)-s.time_s)/duration;
      if(span<=0)return;
      ctx.fillStyle=inks[lane];ctx.beginPath();
      ctx.roundRect(x,top+lane*height+4,Math.max(1,span-2),height-8,4);ctx.fill();
    });
    trace.setAttribute('aria-label','离线回放：'+duration.toFixed(1)+' 秒，'+ids.length+' 个机位，切镜 '+review.cut_count+' 次');
  }
  async function displayTake(){
    const path=$('ov-take').value;
    const seq=++request;
    review=null;timeline();
    const empty=$('ov-trace-empty');
    empty.hidden=false;
    empty.textContent=path?'正在读取镜头时间线…':'暂无演练，先选择事件和策略，再打包演练。';
    $('ov-meta').textContent='本机离线回放 · 不接管直播';
    $('ov-open').firstChild.textContent=path?'进入监看台':'配置导播演练';
    $('ov-open').href=path?'/v2-monitor?run='+encodeURIComponent(path):'/v2-model#p5';
    if(!path)return;
    try{
      const read=p=>json('/api/studio/v2/report?path='+encodeURIComponent(p));
      const [doc,r]=await Promise.all([read(path),read(path.replace(/rehearsal\.json$/,'review/replay-report.json'))]);
      if(seq!==request)return;
      if(!r.variant||r.trace_sha256!==doc.trace_sha256||r.index_sha256!==doc.index_sha256||
          r.variant.cuts.length!==r.cut_count||r.execute_allowed!==false)throw Error();
      review=r;empty.hidden=true;
      $('ov-meta').textContent=(r.source==='synthetic'?'合成样例':'本地素材')+'  ·  切镜 '+r.cut_count+' 次  ·  平均镜长 '+r.nominal_mean_shot_s.toFixed(1)+' 秒';
      timeline();
    }catch{if(seq===request)empty.textContent='暂无可用时间线，请在监看台核验演练。';}
  }
  $('ov-take').onchange=displayTake;
  async function loadOverview(){
    lastCatalogue=Date.now();
    try{
      const [catalog,projects]=await Promise.all([json('/api/studio/v2/stages/catalog'),json('/api/studio/v2/projects')]);
      $('ov-projects').textContent=projects.projects.length;
      for(const key of ['corpora','policies','rehearsals'])$('ov-'+key).textContent=catalog[key].length;
      const takes=catalog.rehearsals.slice().reverse();
      replaceOptions($('ov-take'),takes.map(path=>({value:path,label:path.slice(8,-15).replaceAll('/',' / ')})),'没有演练记录');
      $('ov-error').hidden=true;
      await displayTake();
    }catch(e){
      $('ov-error').hidden=false;$('ov-error').textContent='读取 V2 工作区失败：'+e.message;
    }
  }
  const statusMap={running:['running','queued'],failed:['failed','interrupted']};
  function list(id,jobs){
    const box=$(id);
    const signature=jobs.map(j=>[j.id,j.status,id==='all-jobs'&&j.id===state.selectedJob].join(':')).join(',');
    if(box.dataset.signature===signature)return;
    box.dataset.signature=signature;
    box.replaceChildren();
    if(!jobs.length){box.textContent='暂无符合条件的任务';return;}
    for(const j of jobs){
      const row=document.createElement('button');
      row.type='button';row.className='job-row';
      if(id==='all-jobs'&&j.id===state.selectedJob)row.setAttribute('aria-current','true');
      const time=new Date(j.created_at);
      const when=Number.isFinite(time.getTime())?time.toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false}):'—';
      row.innerHTML='<span><b></b><small></small></span><time></time><span class="status-chip"></span><span aria-hidden="true">›</span>';
      row.querySelector('b').textContent=jobName(j.kind);
      row.querySelector('small').textContent=j.id;
      row.querySelector('time').textContent=when;
      const badge=row.querySelector('.status-chip');
      badge.dataset.status=j.status;badge.textContent=statusNames[j.status]||j.status;
      row.onclick=()=>{
        state.selectedJob=j.id;
        $('job-picker').value=j.id;
        renderJob(j);filter();
        if(document.body.dataset.tab!=='jobs')tab('jobs');
        else refresh();
        document.querySelector('.task-card').scrollIntoView({block:'nearest'});
      };
      box.append(row);
    }
  }
  function filter(){
    const q=$('job-search').value.toLowerCase().trim(), f=$('job-filter').value;
    const jobs=(state.snapshot?.jobs||[]).filter(j=>(!f||(statusMap[f]||[f]).includes(j.status))&&
      (jobName(j.kind)+' '+j.kind+' '+j.id).toLowerCase().includes(q));
    list('all-jobs',jobs);
  }
  $('job-search').oninput=$('job-filter').onchange=filter;
  window.addEventListener('camix-state',({detail:{snapshot,force}})=>{
    filter();
    if($('overview').hidden)return;
    const jobs=snapshot.jobs;
    list('ov-jobs',jobs.slice(0,5));
    histories=jobs.filter(j=>jobHistory(j).some(v=>Number.isFinite(v.validation_loss)||Number.isFinite(v.train_loss)));
    const run=$('ov-run'),ids=histories.map(j=>j.id).join(',');
    if(run.dataset.ids!==ids){
      run.dataset.ids=ids;
      replaceOptions(run,histories.map(j=>({value:j.id,label:(j.kind.startsWith('v2_')?'V2':'V1')+' · '+j.id.slice(0,8)+' / '+j.id.slice(-6)})),'暂无训练记录');
      cursor=null;
    }
    trend();
    if(force||Date.now()-lastCatalogue>60000)loadOverview();
  });
  const observer=new ResizeObserver(()=>{trend();timeline();});
  observer.observe(chart);observer.observe(trace);
})();

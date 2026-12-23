(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const token = new URLSearchParams(location.hash.slice(1)).get('token');
  if (token) {
    sessionStorage.setItem('camix-local-token', token);
    history.replaceState(null, '', location.pathname + location.search);
  }
  const api = async (path, body) => {
    const response = await fetch('/api/studio/v2/' + path, {
      method: body ? 'POST' : 'GET',
      headers: {'X-Camix-Token': sessionStorage.getItem('camix-local-token') || '', 'Content-Type':'application/json'},
      body: body ? JSON.stringify(body) : undefined
    });
    const value = await response.json();
    if (!response.ok) throw Error(value.error || response.status);
    return value;
  };
  const post = (name, body) => api('monitor/' + name, body);
  const reason = r => ({
    learned_suggestion:'模型建议', experimental_guard:'持镜保护', signal_fallback:'应急备机',
    operator_override:'人工接管', manual_model_fault:'模型异常 · 重新载入', quiet_hold:'静音持镜',
    manual_no_approved_backup:'没有可用的授权备机 · 请接管', manual_intervention_no_video:'无有效画面',
    manual_expired:'建议已过期', manual_intervention_scene:'场景不安全 · 请接管',
    scene_safe_wide:'安全全景', scene_approved_cover:'授权近景', scene_target_blocked:'空镜拦截',
    shared_speaker_unconfirmed:'缺少说话人证据', narrative_hold:'叙事持镜', activity_review_cut:'活动插镜'
  }[r] || r);
  const probe = document.createElement('canvas');
  probe.width = 24; probe.height = 14;
  const sample = probe.getContext('2d', {willReadFrequently:true});
  let run = null, revision = 0;
  function paint(id, source, message) {
    const c = $(id), ctx = c.getContext('2d'), v = source?.video;
    ctx.fillStyle = '#070a0d'; ctx.fillRect(0,0,c.width,c.height);
    if (v && !source.lost && !v.seeking && v.readyState >= 2 && v.videoWidth) {
      const scale = Math.min(c.width/v.videoWidth,c.height/v.videoHeight);
      const w = v.videoWidth*scale, h = v.videoHeight*scale;
      ctx.drawImage(v,(c.width-w)/2,(c.height-h)/2,w,h);
    } else {
      ctx.fillStyle = '#91a4b1'; ctx.font = '24px sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(message, c.width/2,c.height/2);
    }
  }
  function draw(s) {
    const pgm = s.sources.find(c => c.id === s.pgm);
    const ref = s.sources.find(c => c.id === s.ref);
    for (const c of s.sources) {
      c.card.classList.toggle('active',c===pgm && !c.lost && !c.off.checked);
      c.card.classList.toggle('lost',c.lost || c.off.checked);
      c.take.disabled = c.lost || c.off.checked || s.finished;
    }
    paint('live', pgm?.off.checked ? null : pgm, s.pgm ? '信号不可用' : '等待人工选择');
    paint('offline', ref, s.ref ? '源画面不可用' : '无离线建议');
    $('pgm').textContent = s.pgm || '—'; $('ref').textContent = s.ref || '—';
    $('time').textContent = String(Math.floor(s.t/60)).padStart(2,'0')+':'+(s.t%60).toFixed(1).padStart(4,'0');
    $('position').value = s.t;
    $('auto').disabled = !s.manual || s.finished;
    $('step').disabled = s.saving || s.busy || s.playing || s.finished || s.next>=s.ticks;
    $('play').disabled = s.saving || s.finished || (!s.playing && s.busy);
    $('record').disabled = !s.record_allowed || s.saved || s.saving || s.finished;
    $('draft').disabled = !s.differences || s.saved || s.saving || s.playing || s.busy;
    $('play').textContent = s.playing ? '暂停' : '▶ 播放';
  }
  function pause(s) {
    s.playing = false;
    cancelAnimationFrame(s.raf);
    for (const c of s.sources) c.video.pause();
    $('state').textContent = s.finished ? '演练结束 · 可重新载入' : '暂停';
    draw(s);
  }
  function reset() {
    revision++;
    if (run) {
      pause(run);
      post('close',{session:run.session}).catch(()=>{});
      for (const c of run.sources) { c.video.removeAttribute('src'); c.video.load(); }
    }
    run = null;
    $('record').checked=false; $('record').disabled=$('draft').disabled=$('review').hidden=true;
    $('feedback-state').textContent='载入演练后可记录';
    $('sources').replaceChildren();
    $('play').disabled = $('step').disabled = $('auto').disabled = true;
    $('state').textContent = '未载入';
    $('pgm').textContent = $('ref').textContent = '—';
    $('time').textContent = '00:00.0'; $('latency').textContent = '策略 — ms'; $('position').value = 0;
    $('decision').textContent = '主策略 · 缓存特征逐步推理'; $('reference').textContent = '原回放 · 不受模拟接管影响';
    paint('live',null,'等待载入'); paint('offline',null,'等待载入');
  }
  function error(e) {
    if (run) { run.finished = true; run.pgm = null; pause(run); }
    $('error').hidden = false; $('error').textContent = e.message || String(e);
    $('state').textContent = '已停止';
  }
  function setProgram(s,id,t) {
    if (s.pgm !== id) { s.pgm = id; s.since = t; }
  }
  function isBlack(v) {
    sample.drawImage(v,0,0,24,14);
    const data = sample.getImageData(0,0,24,14).data;
    let lit = 0;
    for(let i=0;i<data.length;i+=4) if(data[i]+data[i+1]+data[i+2]>=36) lit++;
    return lit < 6;
  }
  function sync(s, inspect=false) {
    for (const c of s.sources) {
      const v = c.video, t = s.t+c.video_offset_s;
      const outside = t<0 || t>=v.duration;
      if (outside || v.error) { v.pause(); c.lost = true; continue; }
      if (v.readyState >= 1 && !v.seeking && Math.abs(t-v.currentTime)>.18) v.currentTime=t;
      if (s.playing && v.paused && !v.ended) v.play().catch(()=>{c.lost=true;});
      if (inspect) {
        c.lost = v.readyState<2 || v.seeking || Math.abs(t-v.currentTime)>.22 || isBlack(v);
      }
    }
  }
  function createSource(s, camera) {
    const card = document.createElement('article'), video = document.createElement('video');
    const bar = document.createElement('div'), take = document.createElement('button');
    const off = document.createElement('input'), label = document.createElement('label');
    off.type='checkbox'; label.append(off,'断路'); take.textContent=camera.id;
    video.muted=true; video.playsInline=true; video.preload='auto';
    video.src='/api/media?path='+encodeURIComponent(camera.video);
    bar.append(take,label); card.append(video,bar); $('sources').append(card);
    const c = {...camera,card,video,take,off,lost:true};
    take.onclick = () => {
      if (c.lost || off.checked) return;
      s.manual=true; s.control++; setProgram(s,c.id,s.t);
      $('decision').textContent='人工接管 · '+c.id;
      draw(s);
    };
    off.onchange = () => {s.control++; draw(s);};
    video.onloadeddata = video.onseeked = video.onerror = () => {
      if (run===s) { sync(s,true); draw(s); }
    };
    return c;
  }
  async function tick(s) {
    if (s.busy || s.next>=s.ticks || s.finished) return;
    const idx=s.next, t=idx/s.decision_hz, control=s.control;
    sync(s,true);
    const unavailable=s.sources.filter(c=>c.lost || c.off.checked).map(c=>c.id);
    const started=performance.now(), lag=Math.max(0,s.t-t);
    s.busy=true; draw(s);
    try {
      const r=await post('step',{session:s.session,tick:idx,program:s.pgm,program_since:Math.min(t,s.since),
        operator_override:s.manual,unavailable,record:$('record').checked && lag<Math.min(.22,1/s.decision_hz)});
      if (run!==s || s.finished) return;
      if (r.tick!==idx || r.execute_allowed!==false || r.production_approved!==false || r.halted)
        throw Error('推理异常，已停止建议。请核实模型并重新载入。');
      s.next++; s.ref=r.offline_camera;
      s.differences=r.differing_clips;
      if (s.record_allowed && !s.saved) {
        const status = r.recording ? '记录中' : !$('record').checked ? '未记录' :
          !s.manual ? '请点选机位接管' : '本拍未记录，请检查信号、同步或段长上限';
        $('feedback-state').textContent=status+' · 累计 '+r.recorded_ticks+' 拍 · '+r.differing_clips+' 段有差异';
      }
      $('reference').textContent=reason(r.offline_reason)+' · '+(s.report.offline_heads.join(' / ') || '基础策略');
      $('latency').textContent='策略 '+r.step_ms.toFixed(1)+' ms';
      if (control===s.control && !s.manual && r.source_current_program===s.pgm) {
        const expired=r.selected_camera && (performance.now()-started)/1000+lag>=r.valid_until_s-r.decision_time_s;
        const target=s.sources.find(c=>c.id===r.selected_camera);
        const next=(!expired && target && !target.lost && !target.off.checked) ? target.id : null;
        const action = next ? (next===s.pgm?'保持 ':'切至 ')+next : '等待接管';
        setProgram(s,next,t);
        $('decision').textContent=action+' · '+(expired?'到达超时':reason(r.reason))+
          (Object.keys(r.media_faults).length?' · 来源异常：'+Object.keys(r.media_faults).join('、'):'');
      }
    } catch(e) { if(run===s) error(e); }
    finally { s.busy=false; if(run===s) draw(s); }
  }
  function frame(s) {
    if (!s.playing || run!==s) return;
    s.t=Math.min(s.duration_s,(performance.now()-s.origin)/1000);
    sync(s); draw(s);
    if (s.t>=s.duration_s) {s.finished=true;pause(s);return;}
    if (s.t>=s.next/s.decision_hz) tick(s);
    s.raf=requestAnimationFrame(()=>frame(s));
  }
  $('auto').onclick=()=>{$('record').checked=false;run.manual=false;run.control++;$('decision').textContent='已交还 AI · 等待下一时点';draw(run);};
  $('draft').onclick=async()=>{
    const s=run, reviewer=$('reviewer').value.trim();
    if (!reviewer) { $('feedback-state').textContent='请先填写记录人'; $('reviewer').focus(); return; }
    s.saving=true; $('open').disabled=$('runs').disabled=true; draw(s);
    try {
      const result=await post('draft',{session:s.session,reviewer,reason:$('reason').value});
      if (s!==run) return;
      s.saved=true; $('record').checked=false;
      $('review').href='/v2?project='+encodeURIComponent(result.project_id);
      $('review').hidden=false;
      $('feedback-state').textContent='已保存 '+result.comparisons+' 段，待审片选择 A / B / 平局。继续记录请重新载入。';
    } catch(e) { if (s===run) $('feedback-state').textContent=e.message; }
    finally {
      s.saving=false; $('open').disabled=$('runs').disabled=false;
      if (s===run) draw(s);
    }
  };
  $('play').onclick=()=>{
    const s=run;
    if (s.playing) { pause(s); return; }
    s.playing=true;s.origin=performance.now()-s.t*1000;
    $('state').textContent='模拟中';frame(s);
  };
  $('step').onclick=async()=>{
    const s=run;
    s.t=s.next/s.decision_hz;sync(s);s.busy=true;draw(s);
    await Promise.all(s.sources.map(c=>c.video.seeking ? new Promise(resolve=>{
      c.video.addEventListener('seeked',resolve,{once:true});setTimeout(resolve,800);
    }) : Promise.resolve()));
    if(run===s){s.busy=false;await tick(s);}
  };
  document.addEventListener('visibilitychange',()=>{if(document.hidden && run?.playing) pause(run);});
  window.addEventListener('pagehide',reset);
  function stats(report) {
    const metrics=$('metrics');metrics.hidden=false;metrics.replaceChildren();
    const drills=Object.values(report.drills);
    const items=[
      ['离线切镜 / 快速回切',report.offline.cut_count+' / '+report.offline.rapid_returns_3s],
      ['故障演练通过',drills.filter(x=>x.passed).length+' / '+drills.length],
      ['策略 P50 / P95 ms',report.adapter_ms.p50.toFixed(2)+' / '+report.adapter_ms.p95.toFixed(2)],
      ['INT8 存储候选 · 建议差异',report.int8_storage.differing_suggestions+' / '+report.recorded_pgm.ticks],
      ['生产放行','阻止']
    ];
    for (const [label,value] of items) {
      const box=document.createElement('div'), n=document.createElement('b');
      n.textContent=value;box.append(label,n);metrics.append(box);
    }
    const labels={no_valid_drill_sample:'没有可用演练样本',failed_drill:'故障演练未通过',
      manual_or_unavailable:'存在人工接管区间',adapter_over_budget:'策略耗时超出预算',
      no_cut_suggestions:'无切镜建议',no_closed_loop_cuts:'离线未切镜',unresolved_offline:'离线存在未处理区间'};
    const issues=report.engineering_blockers.map(k=>labels[k] || k);
    const pct=x=>x==null?'无标注':(100*x).toFixed(1)+'%';
    $('evidence').hidden=false;
    $('evidence').textContent='离线对照 · 机位命中 '+pct(report.offline.absolute_camera_rate)+
      ' · 事件覆盖 '+pct(report.offline.event_coverage_rate)+' · 待复核 '+report.offline.review_issue_count+' 处'+
      (issues.length?'。工程阻断：'+issues.join('、'):'。工程检查不代表节目质量通过。');
    $('event').textContent=(report.source==='synthetic'?'合成演示':'本地素材')+' · '+report.original_event_id+
      ' · '+report.split+' · '+report.bundle_id.slice(0,10);
  }
  function clearConsent() { $('scene').checked=$('mics').checked=false; }
  $('backup').oninput=()=>{clearConsent();if(run)reset();};
  async function select() {
    reset();clearConsent();
    const rev=revision, path=$('runs').value;
    $('open').disabled=true;$('error').hidden=true;$('backup').value='';$('metrics').hidden=$('evidence').hidden=true;
    const report=p=>api('report?path='+encodeURIComponent(p));
    const doc=await report(path);
    if (rev!==revision) return;
    stats(doc);
    const plan=doc.scene_guard;
    $('roles').textContent=plan?'安全全景：'+(plan.safe_wide||'未指定')+' · 近景：'+(plan.covers.join('、')||'未指定'):'';
    $('backup').disabled=!!plan;
    $('scene').disabled=!plan;$('mics').disabled=!doc.aligned_mics_confirmed;
    $('scene').closest('details').open=!!plan || doc.aligned_mics_confirmed;
    $('open').disabled=false;
  }
  $('runs').onchange=()=>select().catch(error);
  $('open').onclick=async()=>{
    reset();
    const rev=revision;
    $('open').disabled=true;$('runs').disabled=true;$('error').hidden=true;$('state').textContent='校验模型与原片…';
    const params={path:$('runs').value,confirm_aligned_mics:$('mics').checked,
      confirm_scene:$('scene').checked,backup:$('backup').value.trim() || null};
    clearConsent();
    try {
      const data=await post('open',params);
      if (revision!==rev) return;
      const s=run={...data,sources:[],t:0,next:0,since:0,control:0,manual:false,pgm:data.initial_program,ref:null};
      $('feedback-state').textContent=s.record_allowed ?
        (s.report.source==='synthetic'?'合成演示 · ':'')+'点选机位并勾选记录，等待下一拍' : '真实测试场次只用于留出评估，不采集纠正';
      s.sources=s.cameras.map(c=>createSource(s,c));
      $('position').max=s.duration_s;
      $('state').textContent='准备画面…';$('open').textContent='重新载入';
      await Promise.all(s.sources.map(c=>new Promise(resolve=>{
        if(c.video.readyState>=2 || c.video.error) resolve();
        else {c.video.addEventListener('loadeddata',resolve,{once:true});c.video.addEventListener('error',resolve,{once:true});setTimeout(resolve,4000);}
      })));
      if (run!==s) return;
      sync(s,true);
      if (s.sources.every(c=>c.video.error)) throw Error('浏览器无法解码这些原片。请使用 data 下可播放的 MP4/H.264 等素材。');
      stats(data.report);pause(s);
    } catch(e) {error(e);}
    finally { $('open').disabled=false;$('runs').disabled=false; }
  };
  async function init() {
    reset();
    const list=(await api('stages/catalog')).rehearsals || [];
    if (!list.length) throw Error('还没有演练记录，请先从训练台第 5 步打包并演练。');
    const requested=new URLSearchParams(location.search).get('run');
    for (const path of list.reverse()) $('runs').add(new Option(path.replace(/^runs\/v2\/|\/rehearsal\.json$/g,''),path));
    if (list.includes(requested)) $('runs').value=requested;
    await select();
  }
  init().catch(error);
})();

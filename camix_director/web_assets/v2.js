/* Additive V2 P0/P1 workflow; no network services outside this local origin. */
(()=>{'use strict';
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const clone=x=>JSON.parse(JSON.stringify(x));
const state={project:null,dirty:false,metaDirty:false,projects:[],time:1,playing:false,job:null,playEnd:null};
const fresh=new URLSearchParams(location.hash.slice(1)).get('token');
if(fresh){sessionStorage.setItem('camix-local-token',fresh);history.replaceState(null,'',location.pathname);}
async function api(path,body){const response=await fetch(path,{method:body?'POST':'GET',headers:{'X-Camix-Token':sessionStorage.getItem('camix-local-token')||'',...(body?{'Content-Type':'application/json'}:{})},...(body?{body:JSON.stringify(body)}:{})});const value=await response.json();if(!response.ok)throw new Error(value.error||response.status);return value;}
function notify(text){$('message').textContent=text;$('message').hidden=false;}
async function guard(fn){$('error').hidden=true;try{return await fn();}catch(e){$('error').textContent=e.message||String(e);$('error').hidden=false;return null;}}
function requireProject(){if(!state.project)throw new Error('先导入或打开一个 V2 事件');return state.project;}
function dirty(meta=false){state.dirty=true;state.metaDirty||=meta;$('dirty').textContent='有未保存修改；审核失效，保存后重新审核';}
function options(id,items){const select=$(id),previous=select.value;select.replaceChildren();for(const item of items){const o=document.createElement('option');o.value=item.value;o.textContent=item.label;select.append(o);}if(!items.length){const o=document.createElement('option');o.value='';o.textContent='暂无选项';select.append(o);}if(items.some(x=>x.value===previous))select.value=previous;}
const num=id=>{const raw=$(id).value.trim(),value=Number(raw);if(!raw||!Number.isFinite(value))throw new Error('填写有限数值：'+id);return value;};
const checked=id=>[...$(id).querySelectorAll('input:checked')].map(x=>x.value);
const mediaURL=path=>'/api/media?path='+encodeURIComponent(path);
function programAt(initial,cuts,time){let current=initial;for(const c of cuts)if(c.time_s<=time)current=c.camera_id;return current;}
function readMetadata(){const m=requireProject().manifest;m.original_event_id=$('event-id').value.trim();m.split=$('split').value;m.duration_s=num('duration');m.clock={mode:$('clock-mode').value,delay_s:num('clock-delay')};m.style.name=$('style-name').value.trim();m.style.pace=num('style-pace');m.style.reaction_bias=num('style-reaction');m.style.detail_bias=num('style-detail');m.scenario_tags=$('tags').value.split(',').map(x=>x.trim()).filter(Boolean);m.license={name:$('license-name').value.trim(),usage_confirmed:$('license-confirmed').checked};for(const input of $('camera-offsets').querySelectorAll('input')){if(!input.value.trim()||!Number.isFinite(Number(input.value)))throw new Error('机位偏移/延迟必须为有限数字');m.cameras[Number(input.dataset.slot)][input.dataset.key]=Number(input.value);}return m;}
function setChecks(id,cameras){$(id).innerHTML=cameras.map(c=>`<label><input type="checkbox" value="${esc(c.id)}">${esc(c.id)}</label>`).join('');}
function renderLabels(){const m=requireProject().manifest;$('label-list').innerHTML=['shot_preferences','events','comparisons'].flatMap(key=>m[key].map(row=>`<div class="label-row"><span>${esc(key)} · ${esc(row.id)} · ${row.start_s}–${row.end_s}s · ${esc(row.label||row.intent||'')}</span><button data-group="${key}" data-delete="${esc(row.id)}">删除草稿项</button></div>`)).join('');options('comparisons',m.comparisons.map(row=>({value:row.id,label:`${row.start_s}–${row.end_s}s · ${row.label} · ${row.id}`})));loadComparison();$('manifest-json').value=JSON.stringify(m,null,2);}
function renderProject(project){$('project-hint').hidden=true;pause();state.edits=[];state.project=project;state.dirty=false;state.metaDirty=false;const m=project.manifest;for(const [id,value] of Object.entries({'event-id':m.original_event_id,split:m.split,source:m.source,duration:m.duration_s,'clock-mode':m.clock.mode,'clock-delay':m.clock.delay_s,'style-name':m.style.name,'style-pace':m.style.pace||0,'style-reaction':m.style.reaction_bias||0,'style-detail':m.style.detail_bias||0,tags:m.scenario_tags.join(','),'license-name':m.license.name}))$(id).value=value;$('license-confirmed').checked=m.license.usage_confirmed;$('alignment-confirmed').checked=false;$('labels-confirmed').checked=false;
$('project-status').textContent=`修订 ${project.revision} · ${project.review?'已内容绑定审核':'未审核'} · ${m.source}`;$('dirty').textContent='已保存 · '+project.content_sha256.slice(0,12);$('scrub').max=Math.max(0,m.duration_s-.001);$('time').max=m.duration_s;
const choices=m.cameras.map(c=>({value:c.id,label:c.id}));for(const id of ['a-initial','b-initial','listen-camera'])options(id,choices);options('context-program',[{value:'',label:'与当前 PGM 无关（绝对候选集合）'},...choices]);setChecks('acceptable',m.cameras);setChecks('visible',m.cameras);
const keys=['video_offset_s','audio_offset_s','video_delay_s','audio_delay_s'];$('camera-offsets').innerHTML=`<table><thead><tr><th>机位</th>${keys.map(k=>`<th>${esc(k)}</th>`).join('')}</tr></thead><tbody>${m.cameras.map((c,slot)=>`<tr><td>${esc(c.id)}</td>${keys.map(key=>`<td><input aria-label="${esc(c.id+' '+key)}" type="number" step="any" data-slot="${slot}" data-key="${key}" value="${c[key]}"></td>`).join('')}</tr>`).join('')}</tbody></table>`;
$('media-grid').innerHTML=m.cameras.map(c=>`<div class="media-card"><h3>${esc(c.id)}</h3>${/\.(mp4|m4v|mov|webm)$/i.test(c.video)?`<video data-camera="${esc(c.id)}" muted playsinline preload="metadata"></video><p data-missing="${esc(c.id)}" hidden>源外时刻，不将最后一帧当有效画面</p>`:'<div class="unsupported">原片不能在此浏览器直接预览；不会伪装为已审片</div>'}<p>${esc(c.video)}</p></div>`).join('');
for(const video of $('media-grid').querySelectorAll('video')){video.muted=true;video.addEventListener('loadedmetadata',()=>syncMedia(true));}
renderLabels();refreshCuts();setTime(Math.min(state.time,m.duration_s-.001));}
async function refresh(){const [projects,status,media]=await Promise.all([api('/api/studio/v2/projects'),api('/api/studio/v2/status'),api('/api/studio/media-list')]);state.projects=projects.projects;options('projects',state.projects.map(p=>({value:p.id,label:`${p.original_event_id} · ${p.split} · r${p.revision} · ${p.reviewed?'已审':'草稿'}`})));options('indexes',status.indexes.map(p=>({value:p,label:p})));options('features',status.feature_reports.map(p=>({value:p,label:p})));options('replays',status.replays.map(p=>({value:p,label:p})));$('weight-paths').replaceChildren();for(const p of status.checkpoints){const o=document.createElement('option');o.value=p;$('weight-paths').append(o);}$('legacy-manifests').replaceChildren();for(const p of media.manifests){const o=document.createElement('option');o.value=p;$('legacy-manifests').append(o);}if(!$('weights').value&&status.checkpoints.length)$('weights').value=status.checkpoints[0];}
function setTime(time){if(!state.project)return;const max=state.project.manifest.duration_s-.001;state.time=Math.min(Math.max(0,time),max);$('time').value=state.time.toFixed(3);$('compare-time').textContent=state.time.toFixed(2)+' 秒';$('scrub').value=state.time;syncMedia();}
function syncVideo(video,camera,force=false){if(!camera||!video)return;const expected=mediaURL(camera.video),t=state.time+camera.video_offset_s;if(video.dataset.path!==camera.video){video.src=expected;video.dataset.path=camera.video;video.muted=true;video.load();}const outside=t<0||(Number.isFinite(video.duration)&&t>video.duration);video.hidden=outside;if(outside){video.pause();return;}if(video.readyState>=1&&(force||Math.abs(video.currentTime-t)>.2)){try{video.currentTime=t;}catch(_){/* Metadata may be changing. */}}if(state.playing&&video.paused)video.play().catch(()=>{});if(!state.playing)video.pause();}
function currentComparison(){const m=state.project?.manifest;return m?.comparisons.find(c=>c.id===$('comparisons').value)||null;}
function syncMedia(force=false){if(!state.project)return;const m=state.project.manifest;
if(m.trajectory_origin)$('edit-pgm').textContent='当前机位 '+programAt(m.initial_program,m.program_events,state.time);for(const video of $('media-grid').querySelectorAll('video')){const camera=m.cameras.find(c=>c.id===video.dataset.camera);syncVideo(video,camera,force);const hint=[...$('media-grid').querySelectorAll('[data-missing]')].find(x=>x.dataset.missing===camera.id);if(hint)hint.hidden=!video.hidden;}
const comparison=currentComparison();for(const key of ['a','b']){const video=$('variant-'+key);if(comparison){const id=programAt(comparison[key].initial_program,comparison[key].cuts,state.time);const camera=m.cameras.find(c=>c.id===id);$('variant-'+key+'-camera').textContent=id;if(camera&&/\.(mp4|m4v|mov|webm)$/i.test(camera.video))syncVideo(video,camera,force);else{video.pause();video.removeAttribute('src');$('variant-'+key+'-camera').textContent=id+' · 浏览器不支持此原片';}}else{video.pause();video.removeAttribute('src');}}
const camera=m.cameras.find(c=>c.id===$('listen-camera').value),audio=$('listen-audio');if(camera?.audio){if(audio.dataset.path!==camera.audio){audio.src=mediaURL(camera.audio);audio.dataset.path=camera.audio;audio.load();}const t=state.time+camera.audio_offset_s;if(audio.readyState>=1&&t>=0&&t<=audio.duration&&(force||Math.abs(audio.currentTime-t)>.25))audio.currentTime=t;if(state.playing&&t>=0&&t<audio.duration&&audio.paused)audio.play().catch(()=>{});if(!state.playing)audio.pause();}else{audio.pause();audio.removeAttribute('src');delete audio.dataset.path;}}
function pause(){state.playGeneration=(state.playGeneration||0)+1;state.playing=false;for(const video of document.querySelectorAll('video'))video.pause();$('listen-audio').pause();}
function play(end=null){requireProject();pause();state.playing=true;state.playEnd=end;const generation=state.playGeneration;let last=performance.now();function frame(now){if(!state.playing||generation!==state.playGeneration)return;const next=state.time+(now-last)/1000;last=now;const limit=state.playEnd??state.project.manifest.duration_s;if(next>=limit){setTime(Math.min(limit,state.project.manifest.duration_s-.001));pause();return;}setTime(next);requestAnimationFrame(frame);}syncMedia(true);requestAnimationFrame(frame);}
function loadComparison(){const row=currentComparison();
 for(const box of $('comparison-reasons').querySelectorAll('input'))box.checked=!!row?.reason_tags?.includes(box.value);
 if(!row){$('comparison-label').value='uncertain';$('comparison-notes').value='';return;}for(const [id,value] of Object.entries({'compare-start':row.start_s,'compare-end':row.end_s,'a-initial':row.a.initial_program,'b-initial':row.b.initial_program,'comparison-label':row.label,'comparison-reviewer':row.reviewer,'comparison-notes':row.notes}))$(id).value=value;for(const key of ['a','b'])$(key+'-cuts').value=row[key].cuts.map(c=>`${c.time_s},${c.camera_id}`).join('\n');syncMedia(true);}
function readCuts(id){return $(id).value.split('\n').filter(x=>x.trim()).map(line=>{const values=line.split(',').map(x=>x.trim());if(values.length!==2||!values[0]||!Number.isFinite(Number(values[0])))throw new Error('切换行应为 秒,机位');return {time_s:Number(values[0]),camera_id:values[1]};});}
function readComparison(id){if(state.metaDirty)throw new Error('先保存事件身份、时钟或媒体设置，再绑定 A/B 比较');const project=requireProject();if(!$('comparison-reviewer').value.trim())throw new Error('填写比较人（本地自声明）');return {id,start_s:num('compare-start'),end_s:num('compare-end'),source_identity:project.media_identity,a:{initial_program:$('a-initial').value,cuts:readCuts('a-cuts')},b:{initial_program:$('b-initial').value,cuts:readCuts('b-cuts')},label:$('comparison-label').value,reviewer:$('comparison-reviewer').value.trim(),reason_tags:checked('comparison-reasons'),notes:$('comparison-notes').value};}
async function startJob(name,payload){const job=await api('/api/studio/v2/'+name,payload);state.job=job.id;$('stop').disabled=false;$('stop').closest('details').open=true;notify('任务已提交；等待完成后再进行下一步。');pollJob(job.id);}
async function pollJob(id){await guard(async()=>{const job=await api('/api/job?id='+encodeURIComponent(id));if(state.job!==id)return;$('job-status').textContent=CamixWorkspace.taskStatus(job);const logs=await api('/api/logs?id='+encodeURIComponent(id));$('logs').textContent=logs.text;if(['completed','failed','cancelled','interrupted'].includes(job.status)){$('stop').disabled=true;await refresh();if(job.status==='completed')notify('任务完成；索引、特征或回放选项已刷新。');else throw new Error(job.error||'任务未完成，请检查日志');}else setTimeout(()=>pollJob(id),1000);});}
function on(id,fn,event='click'){$(id).addEventListener(event,()=>guard(fn));}
function refreshCuts(){
 const m=requireProject().manifest;
 $('edit-panel').hidden=!m.trajectory_origin;
 if(!m.trajectory_origin)return;
 options('edit-camera',m.cameras.map(c=>({value:c.id,label:c.id})));
 options('edit-cuts',m.program_events.map(c=>({value:String(c.time_s),label:c.time_s+'s → '+c.camera_id})));
 $('edit-undo').disabled=!state.edits.length;
 $('edit-delete').disabled=$('edit-jump').disabled=!m.program_events.length;
}
function editCut(kind){
 const m=requireProject().manifest;
 if(!m.trajectory_origin)throw new Error('只能修改纠正草稿');
 pause();
 if(kind==='undo'){
   if(!state.edits.length)return;
   m.program_events=state.edits.pop();
 }else{
   const at=kind==='insert'?Number(state.time.toFixed(3)):num('edit-cuts');
   if(at<0||at>=m.duration_s)throw new Error('请选择节目范围内的切点');
   const cuts=m.program_events.filter(c=>c.time_s!==at);
   if(kind==='insert')cuts.push({time_s:at,camera_id:$('edit-camera').value});
   if(cuts.length>50000)throw new Error('切点超过限制');
   state.edits.push(m.program_events);
   if(state.edits.length>20)state.edits.shift();
   m.program_events=cuts.sort((a,b)=>a.time_s-b.time_s);
 }
 dirty();refreshCuts();syncMedia(true);$('manifest-json').value=JSON.stringify(m,null,2);
}
on('edit-insert',()=>editCut('insert'));on('edit-delete',()=>editCut('delete'));
on('edit-undo',()=>editCut('undo'));on('edit-jump',()=>{pause();setTime(num('edit-cuts'));syncMedia(true);});
on('refresh',refresh);on('load-project',async()=>{const p=await api('/api/studio/v2/project?id='+encodeURIComponent($('projects').value));renderProject(p);});on('import',async()=>{const p=await api('/api/studio/v2/import-v1',{manifest:$('legacy-manifest').value});renderProject(p);await refresh();$('projects').value=p.id;notify('仅导入媒体与 PGM；旧标签和审核未被复制。');});on('demo',()=>startJob('demo',{ack_synthetic:$('ack-demo').checked}));on('baseline',async()=>{$('result').textContent=JSON.stringify(await api('/api/studio/v2/baseline'),null,2);});on('quality',()=>startJob('quality',{projects:state.projects.map(p=>({id:p.id,revision:p.revision}))}));
on('save',async()=>{const p=requireProject();const result=await api('/api/studio/v2/save',{id:p.id,revision:p.revision,manifest:readMetadata()});renderProject(result);await refresh();$('projects').value=result.id;notify('新修订已保存；请重新审核。');});
on('apply-json',()=>{requireProject();const m=JSON.parse($('manifest-json').value);if(!m||!Array.isArray(m.cameras)||!m.cameras.length||!Array.isArray(m.comparisons))throw new Error('V2 清单字段不完整');const p={...state.project,manifest:m,review:null};renderProject(p);dirty(true);notify('已应用到本地草稿；尚未保存或通过服务端校验。');});
for(const id of ['event-id','split','duration','clock-mode','clock-delay','style-name','style-pace','style-reaction','style-detail','tags','license-name','license-confirmed'])$(id).addEventListener('input',()=>dirty(true));$('camera-offsets').addEventListener('input',()=>dirty(true));
on('add-shot',()=>{const m=requireProject().manifest;const start=$('cut-start').value.trim(),end=$('cut-end').value.trim();if(Boolean(start)!==Boolean(end))throw new Error('切点区间两端同时填写或同时留空');m.shot_preferences.push({id:crypto.randomUUID(),start_s:num('shot-start'),end_s:num('shot-end'),acceptable_cameras:checked('acceptable'),cut_window_s:start?[num('cut-start'),num('cut-end')]:null,context_program:$('context-program').value||null,intent:$('intent').value,reason_tags:[]});dirty();renderLabels();});
on('add-event',()=>{const m=requireProject().manifest;m.events.push({id:crypto.randomUUID(),start_s:num('marker-start'),end_s:num('marker-end'),label:$('event-label').value.trim(),visible_cameras:checked('visible'),importance:num('importance')});dirty();renderLabels();});
on('add-comparison',()=>{const m=requireProject().manifest;const row=readComparison(crypto.randomUUID());m.comparisons.push(row);dirty();renderLabels();$('comparisons').value=row.id;loadComparison();});on('update-comparison',()=>{const m=requireProject().manifest,row=currentComparison();if(!row)throw new Error('先选择比较');m.comparisons[m.comparisons.indexOf(row)]=readComparison(row.id);dirty();renderLabels();});$('label-list').addEventListener('click',event=>guard(()=>{const button=event.target.closest('[data-delete]');if(!button)return;const m=requireProject().manifest;m[button.dataset.group]=m[button.dataset.group].filter(r=>r.id!==button.dataset.delete);dirty();renderLabels();}));on('comparisons',()=>{pause();loadComparison();if(currentComparison())setTime(currentComparison().start_s);},'change');
on('review',async()=>{const p=requireProject();if(state.dirty)throw new Error('先保存所有草稿改动，再审核');renderProject(await api('/api/studio/v2/review',{id:p.id,revision:p.revision,reviewer:$('reviewer').value,alignment_confirmed:$('alignment-confirmed').checked,labels_confirmed:$('labels-confirmed').checked}));await refresh();notify('当前内容已绑定本地自声明审核；不是专业级质量认证。');});
on('time',()=>setTime(num('time')),'change');on('jump-time',()=>setTime(num('time')));on('scrub',()=>setTime(num('scrub')),'input');on('listen-camera',()=>syncMedia(true),'change');on('play',()=>play());on('pause',pause);on('pause-comparison',pause);on('play-comparison',()=>{const row=currentComparison();if(!row)throw new Error('先保存并打开一个比较');setTime(row.start_s);play(row.end_s);});
on('index',()=>{const p=requireProject();if(state.dirty)throw new Error('先保存草稿');return startJob('index',{id:p.id,revision:p.revision,decision_hz:num('decision-hz'),chunk_steps:num('chunk-steps'),history_s:num('history'),purpose:$('purpose').value,allow_synthetic:$('allow-synthetic').checked});});
on('inspect-weights',async()=>{const r=await api('/api/studio/v2/weights?path='+encodeURIComponent($('weights').value));$('weight-sha').value=r.sha256;notify('已读取本地权重 SHA256；请核对来源，不代表授权或效果已验证。');});
on('extract',()=>startJob('extract',{index:$('indexes').value,encoder:$('encoder').value,weights:$('weights').value,weights_sha256:$('weight-sha').value.trim()}));async function readFeature(){const report=await api('/api/studio/v2/report?path='+encodeURIComponent($('features').value));$('cache-id').value=report.cache_id;if(report.index&&[...$('indexes').options].some(o=>o.value===report.index))$('indexes').value=report.index;$('result').textContent=JSON.stringify(report,null,2);}
on('features',readFeature,'change');on('read-feature',readFeature);
on('replay',()=>startJob('replay',{index:$('indexes').value,cache_id:$('cache-id').value.trim(),policy:$('policy').value,min_hold_s:num('min-hold')}));on('show-report',async()=>{$('result').textContent=JSON.stringify(await api('/api/studio/v2/report?path='+encodeURIComponent($('replays').value)),null,2);});on('stop',async()=>{if(state.job)await api('/api/stop',{id:state.job});});
for(const id of ['variant-a','variant-b'])$(id).addEventListener('loadedmetadata',()=>syncMedia(true));$('listen-audio').addEventListener('loadedmetadata',()=>syncMedia(true));
window.addEventListener('camix-step',()=>{if(state.playing)pause();});
window.addEventListener('beforeunload',event=>{if(state.dirty){event.preventDefault();event.returnValue='';}});
guard(async()=>{
 const s=await api('/api/state');$('workspace').textContent='工作区：'+s.workspace+' · 不操作真实节目';await refresh();
 const id=new URLSearchParams(location.search).get('project');
 if(id&&!state.dirty){
   const project=await api('/api/studio/v2/project?id='+encodeURIComponent(id));
   if(state.dirty)return;
   $('projects').value=project.id;renderProject(project);
   if(currentComparison()){
     setTime(currentComparison().start_s);
     if(!location.hash) location.replace('#compare');
   }
 }
});
})();

(()=>{'use strict';
const $=id=>document.getElementById(id),state={catalog:null,job:null};
const fresh=new URLSearchParams(location.hash.slice(1)).get('token');if(fresh){sessionStorage.setItem('camix-local-token',fresh);history.replaceState(null,'',location.pathname);}
async function api(path,body){const r=await fetch(path,{method:body?'POST':'GET',headers:{'X-Camix-Token':sessionStorage.getItem('camix-local-token')||'',...(body?{'Content-Type':'application/json'}:{})},...(body?{body:JSON.stringify(body)}:{})});const value=await r.json();if(!r.ok)throw new Error(value.error||r.status);return value;}
async function guard(fn){$('s-error').hidden=true;try{return await fn();}catch(e){$('s-error').textContent=e.message||String(e);$('s-error').hidden=false;}}
function note(text){$('s-message').textContent=text;$('s-message').hidden=false;}
function options(id,values){const e=$(id),old=e.value;e.replaceChildren();for(const v of values){const o=document.createElement('option');o.value=typeof v==='string'?v:v.value;o.textContent=typeof v==='string'?v:v.label;e.append(o);}if(!values.length){const o=document.createElement('option');o.value='';o.textContent='暂无已完成结果';e.append(o);}if([...e.options].some(o=>o.value===old))e.value=old;}
function datalist(id,values){const e=$(id);e.replaceChildren();for(const v of values){const o=document.createElement('option');o.value=v;e.append(o);}}
const number=id=>{const raw=$(id).value.trim(),n=Number(raw);if(!raw||!Number.isFinite(n))throw new Error('填写有限数值：'+id);return n;};
const base=()=>({corpus:$('s-corpus').value,allow_synthetic:$('s-synthetic').checked});
const checkpoint=()=>({checkpoint:$('s-checkpoint').value.trim()});
const member=()=>({index:$('s-index').value.trim(),cache_id:$('s-cache').value.trim()});
const protection=()=>({min_hold_s:number('s-hold'),min_probability:number('s-probability')});
function config(){const text=$('s-config').value.trim();return text?JSON.parse(text):null;}
async function refresh(){const [c,legacy]=await Promise.all([api('/api/studio/v2/stages/catalog'),api('/api/studio/v2/status')]);state.catalog=c;options('s-corpus',c.corpora);datalist('s-policies',c.policies);datalist('s-resume-list',c.resume_checkpoints);datalist('s-quality-list',c.qualities);datalist('s-replay-list',c.replays);
datalist('s-activity-models',c.activities||[]);
datalist('s-narrative-models',c.narratives||[]);
datalist('s-aesthetic-models',c.aesthetics||[]);
$('s-aesthetic-consent').checked=false;$('s-aesthetic-confirm').checked=false;$('s-narrative-consent').checked=false;$('s-narrative-confirm').checked=false;
const reports=[...(c.aesthetic_reports||[]),...(c.activity_reports||[]),...(c.narrative_reports||[]),...c.training_reports,...c.validations,...c.features,...c.replays,...c.quality_reports,...c.evaluations,...c.quality_evaluations,...c.exports,...c.shadows,...c.gates,...c.smokes,...c.packet_reports];options('s-report',reports);datalist('s-reports-list',reports);options('s-replay-member',c.members.map((m,i)=>({value:String(i),label:m.label})));datalist('s-encoder-list',legacy.checkpoints);
const selected=new Set([...$('s-members').querySelectorAll('input:checked')].map(x=>x.dataset.identity));$('s-members').replaceChildren();c.members.forEach((m,i)=>{const label=document.createElement('label');label.className='check';const input=document.createElement('input');input.type='checkbox';input.value=String(i);input.disabled=!m.eligible;input.dataset.identity=m.cache_id;input.checked=m.eligible&&selected.has(m.cache_id);label.append(input,document.createTextNode(m.label+(m.eligible?'':' · 未审核/预览，不能训练')));$('s-members').append(label);});
if(!$('s-quality-checkpoint').value&&c.qualities.length)$('s-quality-checkpoint').value=c.qualities.at(-1);if(!$('s-encoder-weights').value&&legacy.checkpoints.length)$('s-encoder-weights').value=legacy.checkpoints[0];
if(!$('s-config').value){const dim=c.members[0]?.feature_dim||32;$('s-config').value=JSON.stringify({visual_dim:dim,perception:!!c.members[0]?.perception,shared_mix:!!c.members[0]?.shared_mix,aligned_mics:false,max_cameras:8,hidden_dim:64,heads:4,layers:2,short_tokens:16,shot_tokens:8,slow_tokens:8,slow_stride_s:5,dropout:0.1},null,2);}if(c.warnings.length)note(c.warnings.join('\n'));}
async function start(command,payload){
 if(['shadow','replay'].includes(command)&&!$('s-scene').checked&&($('s-wide').value.trim()||$('s-covers').value.trim()))throw new Error('已指定备机，请启用空镜保护或清空机位');
 if(['shadow','replay'].includes(command)&&$('s-rhythm').checked){
   if(!$('s-scene').checked)throw new Error('对话节奏依赖访谈空镜保护，请先启用人体与人脸检查');
   payload.rhythm=true;
 }
 if(command==='replay'&&$('s-aesthetic-confirm').checked){
   payload.aesthetic_checkpoint=$('s-aesthetic-model').value.trim();
   if(!payload.aesthetic_checkpoint)throw new Error('请选择本次回放的视觉评分权重');
   payload.confirm_aesthetic=true;
   $('s-aesthetic-confirm').checked=false;
 }
 if(command==='replay'&&$('s-activity-confirm').checked){
   if(!payload.rhythm||payload.min_probability!==0)throw new Error('备选粗剪需要启用对话节奏，实验概率门槛设为 0');
   payload.activity_checkpoint=$('s-activity-model').value.trim();
   payload.activity_cameras=$('s-activity-cameras').value.split(',').map(x=>x.trim()).filter(Boolean);
   if(!payload.activity_checkpoint||!payload.activity_cameras.length)throw new Error('选择活动分支权重，并填写已授权的活动机位');
   payload.activity_confirmed=true;
   $('s-activity-confirm').checked=false;
 }
 if(command==='replay'&&$('s-narrative-confirm').checked){
   if(!payload.rhythm||payload.min_probability!==0||!payload.activity_checkpoint)throw new Error('P4 连续性复核需要同次启用活动备选、对话节奏，实验概率门槛设为 0');
   payload.narrative_checkpoint=$('s-narrative-model').value.trim();
   payload.narrative_cameras=$('s-narrative-cameras').value.split(',').map(x=>x.trim()).filter(Boolean);
   if(!payload.narrative_checkpoint||!payload.narrative_cameras.length)throw new Error('请选择叙事分支权重，并填写已授权的复核机位');
   payload.narrative_confirmed=true;
   $('s-narrative-confirm').checked=false;
 }
 if(['packets','shadow','replay'].includes(command)&&$('s-scene').checked){
   if(!$('s-scene-confirm').checked)throw new Error('请确认本次处理和机位权限');
   payload.scene_guard=true;payload.scene_confirmed=true;
   if(command!=='packets'){
     payload.safe_wide=$('s-wide').value.trim()||null;
     payload.cover_cameras=$('s-covers').value.split(',').map(s=>s.trim()).filter(Boolean);
   }
   $('s-scene-confirm').checked=false;
 }
 if(['evaluate','shadow','replay'].includes(command)){
   payload.confirm_aligned_mics=$('s-mics').checked;
   $('s-mics').checked=false;
 }
 const job=await api('/api/studio/v2/stages/'+command,payload);state.job=job.id;$('s-stop').disabled=false;note('任务已提交；关闭网页不等于停止任务。');poll(job.id);}
function summarize(r){
 const pct=x=>x==null?'无样本':(100*x).toFixed(1)+'%';
 const lines=[];
 if(r.shared_mix&&r.group_camera_ticks)lines.push('公共混音 · 有效时点 '+r.windows+' · 可用人脸机位时点 '+r.group_camera_ticks.speaker+'（不是识别准确率）','离线增强耗时 '+r.total_compute_s.toFixed(2)+' 秒，不含基础特征');
 if(r.scene_guard&&r.scene_counts){
   const g=r.scene_counts;
   lines.push('空镜保护 · 全景兜底 '+g.wide_fallbacks+' 次 · 应急近景 '+g.cover_fallbacks+' 次 · 拦截目标 '+g.blocked_targets+' 次',
     '需要人工介入 '+g.unresolved_ticks+' 个时点 · 有人体证据但缺说话轨迹 '+g.person_without_track_ticks+' 个时点',
     '仅离线诊断；疑似离席不等同于确认无人。');
 }
 if(r.event_duration)lines.push('可见事件时长覆盖（加权） '+pct(r.event_duration.weighted_tick_rate)+' · 包含信号丢失和未建议的时点');
 if(r.aesthetic){
   const a=r.aesthetic;
   const labels={manual_gap:'人工接管',missing_sample:'样本缺失',unverified_geometry:'无法比较两侧构图',similar_framing:'构图相近',eye_line_change:'眼线高度变化',scale_change:'景别变化',brightness_change:'亮度变化',check_activity_visibility:'核对演示主体可见性',limited_face_evidence:'人脸证据不足',check_exposure:'核对亮暗区域',check_detail:'核对清晰度',check_face_boundary:'疑似截边或重叠',background_motion:'背景位移',look_room:'检查朝向留白'};
   lines.push('逐镜复核 · '+a.qualification+' · '+a.flagged_shots+'/'+a.shots+' 段有提示 · '+a.file,
     '有画面测量 '+a.measured+'/'+a.ticks+' · 人工接管 '+a.manual_ticks+' · 可比构图 '+a.geometry_cuts+'/'+a.observed_cuts+' 个切点（仅相邻采样）',
     '不改变选镜；人脸不明不等于无人。'+(a.training_media_overlap?'该素材参与过视觉训练。':''));
   for(const v of a.review_examples)lines.push(v.event_in_s.toFixed(2)+'s '+(v.camera||'—')+' · '+v.review.split('|').map(k=>labels[k]||k).join('、'));
 }
 if(r.format==='camix_aesthetic_training_v2'){
   const v=r.validation;
   lines.push('视觉分支 · '+r.qualification+' · 验证排序 '+v.correct+'/'+v.ranked+' · 平局 '+v.ties,
     r.qualification==='weak_technical_only'?'仅合成退化辨别，不是导演偏好。':'仅离线 A/B 研究，不是独立盲评。');
 }
 if(r.format==='camix_ami_aesthetic_diagnostic_v2'){
   const a=r.totals,c=r.control;
   if(r.detail_only)lines.push('退化对照 · 学习分数 '+r.technical_validation.correct+'/'+r.technical_validation.ranked+' · 仅边缘细节 '+r.detail_only.correct+'/'+r.detail_only.ranked+'，不代表导演偏好');
   lines.push('逐镜复核 · '+a.shots+' 段 · 可比构图 '+a.geometry_cuts+'/'+a.observed_cuts+' 个切点',
     '单场开发验证，重复四种起播 · 活动覆盖：受保护策略 '+c.protected_hits+'/'+c.activity_ticks+' · 仅按技术分 '+c.technical_hits+'/'+c.activity_ticks+'（负对照，不用于切镜）');
 }
 if(r.activity)lines.push('活动备选粗剪 · '+r.activity.qualification+' · 替代切镜 '+(r.activity.counts.alternative_cuts||0)+' 次 · 返回需复核 '+(r.activity.counts.manual_returns||0)+' 次，不代表人物身份已确认');
 if(r.narrative)lines.push('P4 叙事连续性复核 · '+r.narrative.qualification+' · 延迟切换 '+(r.narrative.counts.held_episodes||0)+' 段 / '+(r.narrative.counts.held_ticks||0)+' 个时点 · 话题提示 '+(r.narrative.counts.topic_reviews||0)+' 处','只延后普通低置信度建议；不选择新机位、不执行 TAKE，不能作为专业导演能力证据。');
 if(r.format==='camix_activity_training_v2'){
   const a=r.validation;
   lines.push('活动分支 · '+r.qualification+' · 验证集可见候选居首 '+a.top1_hits+'/'+a.positive_ticks+' · 无活动时误报 '+a.false_alarm_ticks+'/'+a.negative_ticks+'（时点）','不代表专业切镜偏好或跨机位身份识别');
 }
 if(r.format==='camix_ami_activity_diagnostic_v2'){
   lines.push('单场开发活动弱标签 · 重复起播，非独立验收');
   for(const [k,v] of Object.entries(r.results)){
     const name=({rhythm:'对话节奏',second_person:'检测第二人',local_only:'移除跨视角信息',learned:'学习活动镜头'})[k]||k;
     lines.push(name+' · 活动覆盖 '+pct(v.action_rate)+' · 发言人编号命中 '+pct(v.speaker_match)+' · 平均切镜 '+v.mean_cuts+' · 3 秒回切 '+v.mean_rapid_returns);
   }
 }
 if(r.format==='camix_narrative_training_v2'){
   const v=r.validation.full;
   lines.push('叙事分支 · '+r.qualification+' · 验证联合命中 '+v.joint_hits+'/'+v.ticks+' · 去语音 '+r.validation.no_language.joint_hits+'/'+v.ticks+' · 去历史 '+r.validation.no_history.joint_hits+'/'+v.ticks,'仅离线审核意图研究，不等于叙事导演、转写准确率或独立盲评。');
 }
 if(r.format==='camix_ami_narrative_diagnostic_v2'){
   lines.push('单场 P4 弱监督诊断，四种重复起播，不是独立验收。');
   for(const [k,v] of Object.entries(r.results))lines.push(k+' · 活动覆盖 '+v.activity_hits+'/'+v.activity_ticks+' · 发言人编号命中 '+pct(v.speaker_match)+' · 相对 P2 基线路径差异 '+v.changes+' · P4 延迟 '+(v.counts.held_episodes||0)+' 段');
 }
 if(r.rhythm&&r.rhythm.counts){
   const c=r.rhythm.counts;
   lines.push('对话节奏 · 暂缓 '+(c.held_episodes||0)+' 段 / '+(c.held_ticks||0)+' 个时点 · 长镜头缺少发言证据 '+(c.unsupported_holds||0)+' 段',
     '疑似多人竞争 '+(c.possible_overlap_ticks||0)+' 个时点（不等于确认抢话）',
     r.rhythm.motion_code?'反应候选 '+(c.possible_head_response||0)+' 处 · 仅头部动作 '+(c.head_motion_only||0)+' 处，须审片':'记录影子仅验证节奏，不分析头部动作');
 }
 if(r.format==='camix_ami_rhythm_diagnostic_v2'){
   const {scene,fixed3,rhythm}=r.results;
   lines.push('同场弱标签，四种开场 · 空镜保护 / 固定 3 秒 / 自适应',
     ...[scene,fixed3,rhythm].map(m=>'平均切镜 '+m.mean_cuts+' · 3 秒回切 '+m.mean_rapid_returns+' · 发言人命中 '+pct(m.speaker_match)+' · 短段覆盖 '+m.short.covered+'/'+m.short.turns+'（新切入 '+m.short.acquired+'）'),
     '去重后，转录词重叠 '+r.interaction.overlap_ticks+' 个时点 · 竞争提示命中 '+r.interaction.flagged_and_overlap+' 个 / 提示 '+r.interaction.flagged+' 个；非导演评分');
 }
 if(r.format==='camix_ami_scene_diagnostic_v2'){
   const {unchanged,simulated_covers}=r.results;
   lines.push('单场开发验证 · 模拟授权近景，不是真实全景',
     '每种开场平均疑似无人时长 '+unchanged.mean_vacant_s+' 秒 → '+simulated_covers.mean_vacant_s+' 秒',
     '弱标签机位命中 '+pct(unchanged.speaker_match)+' → '+pct(simulated_covers.speaker_match));
 }
 if(r.perception&&r.group_camera_ticks){
   const g=r.group_camera_ticks;
   lines.push('可用机位时点数（不是识别准确率）','语音 '+g.speech+' · 声画关联 '+g.speaker+' · 动作物体 '+g.action_objects+' · 视频时序 '+g.temporal+' · 技术画质 '+g.quality,
     '每窗计算 P95 '+(r.window_compute_p95_s?.toFixed(2)??'—')+' 秒，仅限离线');
 }
 const metrics=m=>'切镜精确率 '+pct(m.precision)+' · 召回 '+pct(m.recall)+' · F1 '+pct(m.f1);
 for(const x of r.teacher_context||[])if(x.ablation==='full')lines.push(x.original_event_id+' 参考节目状态 · '+metrics(x.switch_metrics));
 for(const x of r.closed_loop||(r.switch_metrics?[r]:[])){
   const name=({learned:'模型',audio_ema:'平滑音量',audio_rms:'瞬时音量',hold_valid:'保持'})[x.policy]||x.policy;
   lines.push(x.original_event_id+' · '+name+' · 绝对机位命中 '+pct(x.absolute_camera_rate)+' · 切镜 '+x.cut_count+' · 3 秒回切 '+x.rapid_returns_3s+' · 无画面 '+x.no_valid_video_ticks);
   if(x.shared_mix)lines.push('  缺人脸轨迹的主画面时点 '+x.unverified_program_ticks+' · 连续至少 2 秒 '+x.unverified_program_runs_2s+' 段，需审片，不代表空镜');
   if(x.rough_cut)lines.push('  可修改镜头表 '+x.rough_cut.file+' · '+x.rough_cut.shots+' 段，保留原始音轨，需复核');
   if(x.switch_abstentions)lines.push('  另有 '+x.switch_abstentions+' 个需人工处理的切镜判断未纳入 F1；机位命中按未命中计入');
   if(x.switch_metrics)lines.push('  逐时点 '+metrics(x.switch_metrics));
   if(x.reference_cut_timing)lines.push('  与原时间线 ±0.5 秒匹配 F1 '+pct(x.reference_cut_timing.f1)+'（不是专家评分）');
   if(x.policy==='learned'&&x.review_issue_count){
      const names={activity_review_cut:'备选活动镜头',activity_review_return:'结束活动，返回原机位',activity_return_review:'没有获准且有效的返回镜头，请复核',narrative_hold:'P4 叙事连续性延后',rhythm_return:'暂缓快速回切',rhythm_pace:'控制镜头长度',rhythm_unconfirmed:'等待新证据',rhythm_overlap:'多人竞争',rhythm_tail:'保留收尾',rhythm_brief:'发言尚短',unsupported_hold:'长镜头缺少发言证据',possible_head_response:'可能的反应镜头',head_motion_only:'头部动作，发言人不确定',scene_safe_wide:'安全全景',scene_approved_cover:'应急近景',scene_target_blocked:'目标未确认有人',scene_recovery_hold:'恢复保护',manual_intervention_scene:'无安全备机，人工介入',unverified_program_face:'主画面缺人脸轨迹',missed_event:'漏掉事件',rapid_return:'快速回切',outside_reviewed_camera_set:'偏离标注',signal_fallback:'信号降级',manual_intervention_no_video:'无有效画面'};
      lines.push('  建议复核 '+x.review_issue_count+' 处，前 5 项：'+x.review_issues.slice(0,5).map(i=>i.time_s.toFixed(2)+'s '+(names[i.reason]||i.reason)+(i.after?' → '+i.after:'')).join(' / '));
   }
 }
 if(r.format==='camix_ami_shared_diagnostic_v2'){
   const {learned,raw_asd,visual_scores,delayed_audio,hold_valid}=r.results;
   lines.push('同一公共波形 · 单场弱标签，四种开场不是四场独立测试',
    '模型 '+pct(learned.all.speaker_match)+' · 直接按声画最高分 '+pct(raw_asd.all.speaker_match)+' · 保持 '+pct(hold_valid.all.speaker_match),
    '替换为视觉分 '+pct(visual_scores.all.speaker_match)+' · 声画关联音频延后 0.5 秒 '+pct(delayed_audio.all.speaker_match),
    '每路召回 '+Object.entries(learned.all.per_camera).map(([c,v])=>c+' '+pct(v)).join(' / '),
    '全量 '+learned.all.labelled_ticks+' 个标签时点 · 目标机位有轨迹 '+(learned.tracked_target?.labelled_ticks??'—')+' 个 · 子集命中 '+pct(learned.tracked_target?.speaker_match),
    '平均切镜 '+learned.all.mean_cuts+' · 3 秒回切 '+learned.all.mean_rapid_returns+' · 仅离线审片');
 }
 if(r.format==='camix_ami_validation_diagnostic_v2'){
   const {learned,audio_ema,mixed_audio,rotated_audio}=r.results;
   lines.push('仅单场验证，四种开场不是四场独立测试。', '模型 '+pct(learned.all.speaker_match)+' · 平滑音量 '+pct(audio_ema.all.speaker_match),
    '16 秒之后 '+pct(learned.continuation.speaker_match)+' · 平滑音量 '+pct(audio_ema.continuation.speaker_match),
    '等音量 '+pct(mixed_audio.all.speaker_match)+' · 错位 '+pct(rotated_audio.all.speaker_match),
    '每路召回 '+Object.entries(learned.all.per_camera).map(([c,v])=>c+' '+pct(v)).join(' / '));
 }
 if(r.qualification==='weak_ami_only'&&r.diagnostic)lines.push('单人发言弱标签 · 仅验证诊断，不代表专业导播', '模型 '+pct(r.diagnostic.full.speaker_match)+' · 平滑音量 '+pct(r.diagnostic.audio_ema.speaker_match));
 $('s-summary').textContent=lines.join('\n');$('s-summary').hidden=!lines.length;
}
async function show(path){const report=await api('/api/studio/v2/report?path='+encodeURIComponent(path));summarize(report);$('s-result').textContent=JSON.stringify(report,null,2);return report;}
async function poll(id){await guard(async()=>{const job=await api('/api/job?id='+encodeURIComponent(id));if(state.job!==id)return;$('s-job').textContent=`${job.kind} · ${job.status}\n${job.output_relative||''}`;const p=job.progress;if(p&&p.batches)$('s-progress').value=100*p.batch/p.batches;$('s-logs').textContent=(await api('/api/logs?id='+encodeURIComponent(id))).text;if(!['completed','failed','cancelled','interrupted'].includes(job.status)){setTimeout(()=>poll(id),1200);return;}$('s-stop').disabled=true;await refresh();if(job.status!=='completed')throw new Error(job.error||'任务未完成，请查看日志');note('研究任务完成；请检查输出与证据边界，不代表生产批准。');const out=job.output_relative,kind=job.kind.replace('v2_stage_','');
if(kind==='enrich'){$('s-activity-confirm').checked=false;$('s-scene-confirm').checked=false;const r=await show(out+'/feature-report.json');$('s-index').value=r.index;$('s-cache').value=r.cache_id;$('s-replay-member').value=String(state.catalog.members.findIndex(m=>m.cache_id===r.cache_id));$('s-consent').checked=false;note('已填入增强缓存。请在第 1 步勾选同一组增强特征。');}
if(kind==='aesthetic-train'){$('s-aesthetic-model').value=out+'/aesthetic.pt';await show(out+'/aesthetic-training.json');}
if(kind==='narrative-train'){$('s-narrative-model').value=out+'/narrative.pt';$('s-narrative-confirm').checked=false;await show(out+'/narrative-training.json');}
if(kind==='activity-train'){$('s-activity-model').value=out+'/activity.pt';$('s-activity-confirm').checked=false;await show(out+'/activity-training.json');}
if(kind==='corpus'){$('s-corpus').value=out+'/corpus.json';$('s-activity-consent').checked=false;}if(kind==='train'){$('s-activity-confirm').checked=false;$('s-scene-confirm').checked=false;$('s-checkpoint').value=out+'/best.pt';await show(out+'/training-report.json');}if(kind==='quality-train'){$('s-quality-checkpoint').value=out+'/quality-best.pt';await show(out+'/quality-training-report.json');}if(kind==='quality-evaluate'){$('s-quality-report').value=out+'/quality-test.json';await show(out+'/quality-test.json');}if(kind==='evaluate'){$('s-evaluation').value=out+'/evaluation.json';await show(out+'/evaluation.json');}if(kind==='replay'){$('s-replay-report').value=out+'/replay-report.json';await show(out+'/replay-report.json');}if(kind==='export'){$('s-export-report').value=out+'/export-report.json';await show(out+'/export-report.json');}if(kind==='packets'){$('s-packets-path').value=(await show(out+'/packets-report.json')).path;}if(kind==='shadow'){$('s-shadow-report').value=out+'/shadow-report.json';await show(out+'/shadow-report.json');}if(kind==='gate')await show(out+'/gate-report.json');if(kind==='correct'){await show(out+'/correction.json');note('未审核纠正草稿已建立，请回审片页刷新；不能直接把模型路径当专家标签。');}if(kind==='smoke')await show(out+'/stages-smoke-report.json');});}
function on(id,fn){$(id).addEventListener('click',()=>guard(fn));}
for(const id of ['s-index','s-cache','s-wide','s-covers','s-scene','s-rhythm','s-checkpoint','s-replay-member','s-packets-path','s-activity-model','s-activity-cameras','s-probability','s-hold'])$(id).addEventListener('input',()=>{$('s-scene-confirm').checked=false;$('s-activity-confirm').checked=false;});
for(const id of ['s-index','s-cache','s-checkpoint','s-replay-member','s-aesthetic-model','s-activity-model','s-scene','s-rhythm','s-wide','s-covers','s-activity-cameras','s-probability','s-hold'])$(id).addEventListener('input',()=>{$('s-aesthetic-confirm').checked=false;});
$('s-corpus').addEventListener('input',()=>{$('s-activity-consent').checked=false;$('s-aesthetic-consent').checked=false;});
on('s-aesthetic-train',()=>{
 if(!$('s-aesthetic-consent').checked)throw new Error('请确认本批视觉分析权限');
 $('s-aesthetic-consent').checked=false;
 return start('aesthetic-train',{...base(),confirm_aesthetic:true});
});
on('s-activity-train',()=>{
 if(!$('s-activity-consent').checked)throw new Error('请确认本批活动分析权限');
 $('s-activity-consent').checked=false;
 return start('activity-train',{...base(),confirm_activity:true});
});
on('s-narrative-train',()=>{
 if(!$('s-narrative-consent').checked)throw new Error('请确认本批语音、人体与叙事处理权限');
 $('s-narrative-consent').checked=false;
 return start('narrative-train',{...base(),language:$('s-narrative-language').value,confirm_narrative:true});
});
$('s-shared').addEventListener('change',()=>{$('s-language').disabled=$('s-shared').checked;$('s-consent').checked=false;});
on('s-refresh',refresh);on('s-enrich',()=>{
 if(!$('s-consent').checked)throw new Error('请先确认本地语音和人脸处理权限');
 return start('enrich',{...member(),shared_mix:$('s-shared').checked,language:$('s-language').value,processing_confirmed:true});
});
on('s-create-corpus',()=>{
 const members=[...$('s-members').querySelectorAll('input:checked')].map(e=>state.catalog.members[Number(e.value)]);
 if(!members.length)throw new Error('请选择至少一个已审核事件');
 if(members.some(m=>m.feature_dim!==members[0].feature_dim||m.perception!==members[0].perception||m.shared_mix!==members[0].shared_mix))throw new Error('请选择同一类型、同维度的特征');
 $('s-config').value=JSON.stringify({...config(),visual_dim:members[0].feature_dim,perception:members[0].perception,shared_mix:members[0].shared_mix,...(members[0].shared_mix?{aligned_mics:false}:{speaker_prior:null})},null,2);
 const entries=members.map(({index,cache_id})=>({index,cache_id}));
 return start('corpus',{entries,allow_synthetic:$('s-synthetic').checked});
});
on('s-read-config',async()=>{const path=$('s-resume').value.trim()||$('s-parent').value.trim()||$('s-teacher').value.trim()||$('s-checkpoint').value.trim();const r=await api('/api/studio/v2/stages/policy-config?path='+encodeURIComponent(path));$('s-config').value=JSON.stringify(r.config,null,2);if($('s-resume').value.trim()){for(const [id,key] of Object.entries({'s-mode':'mode','s-device':'device','s-epochs':'epochs','s-lr':'lr','s-patience':'patience','s-seed':'seed','s-beta':'beta','s-distill-weight':'distill_weight'}))$(id).value=r.settings[key];}note('已读取原配置。恢复时还需保持数据、代码及教师身份一致；改变计划请微调。');});
on('s-train',()=>start('train',{...base(),config:config(),mode:$('s-mode').value,device:$('s-device').value,epochs:number('s-epochs'),lr:number('s-lr'),patience:number('s-patience'),seed:number('s-seed'),beta:number('s-beta'),distill_weight:number('s-distill-weight'),init_checkpoint:$('s-parent').value.trim()||null,resume_checkpoint:$('s-resume').value.trim()||null,teacher_checkpoint:$('s-teacher').value.trim()||null}));
on('s-evaluate',()=>start('evaluate',{...base(),...checkpoint(),split:$('s-split').value,allow_seen:$('s-seen').checked,min_hold_s:number('s-hold')}));on('s-read-member',()=>{$('s-aesthetic-confirm').checked=false;$('s-activity-confirm').checked=false;$('s-narrative-confirm').checked=false;$('s-scene-confirm').checked=false;const m=state.catalog.members[Number($('s-replay-member').value)];if(!m)throw new Error('先选择事件特征');$('s-index').value=m.index;$('s-cache').value=m.cache_id;});on('s-replay',()=>start('replay',{...checkpoint(),...member(),...protection()}));on('s-correct',()=>start('correct',{index:$('s-index').value.trim(),replay_report:$('s-replay-report').value.trim()}));
on('s-quality-train',()=>start('quality-train',{...base(),epochs:number('s-quality-epochs'),lr:number('s-quality-lr')}));on('s-quality-evaluate',()=>start('quality-evaluate',{...base(),checkpoint:$('s-quality-checkpoint').value.trim()}));on('s-export',()=>start('export',{...checkpoint(),coreml:$('s-coreml').checked,steps:12}));on('s-packets',()=>start('packets',member()));on('s-shadow',()=>start('shadow',{...checkpoint(),...protection(),packets:$('s-packets-path').value.trim()}));
on('s-gate',()=>start('gate',{...checkpoint(),evaluation:$('s-evaluation').value.trim(),export_report:$('s-export-report').value.trim()||null,shadow_report:$('s-shadow-report').value.trim()||null,quality_evaluation:$('s-quality-report').value.trim()||null}));on('s-show-report',()=>show($('s-report').value));on('s-stop',()=>state.job?api('/api/stop',{id:state.job}):null);
on('s-weight-hash',async()=>{$('s-encoder-sha').value=(await api('/api/studio/v2/weights?path='+encodeURIComponent($('s-encoder-weights').value))).sha256;});on('s-smoke',()=>start('smoke',{allow_synthetic:$('s-synthetic').checked,weights:$('s-encoder-weights').value.trim(),weights_sha256:$('s-encoder-sha').value.trim(),coreml:$('s-smoke-coreml').checked}));
guard(refresh);
})();

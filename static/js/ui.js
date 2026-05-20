let baselineAccChart, baselineF1Chart;
let ghAccChart, ghF1Chart, ghErrChart;

function $(sel){ return document.querySelector(sel); }

async function postJSON(url, body){
  const res = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body||{})});
  const txt = await res.text();
  let json;
  try{ json = JSON.parse(txt); } catch{ json = {ok:false, error:txt}; }
  return { status: res.ok, body: json };
}

async function getJSON(url){
  const res = await fetch(url);
  if(!res.ok){ return { status:false, body:{ok:false}}; }
  return { status:true, body: await res.json() };
}

function initTabs(){
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', ()=>{
      document.querySelectorAll('.tab-btn').forEach(b=> b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p=> p.classList.remove('active'));
      btn.classList.add('active');
      const id = btn.dataset.tab;
      const pane = document.getElementById(`tab-${id}`);
      if(pane) pane.classList.add('active');
    });
  });
}

function initCharts(){
  const accCtx = document.getElementById('baselineAccChart');
  const f1Ctx = document.getElementById('baselineF1Chart');
  const ghAccCtx = document.getElementById('ghAccChart');
  const ghF1Ctx = document.getElementById('ghF1Chart');
  const ghErrCtx = document.getElementById('ghErrChart');

  if(accCtx){
    baselineAccChart = new Chart(accCtx, { type:'bar', data:{ labels:['Accuracy'], datasets:[{label:'Baseline', data:[0], backgroundColor:'#4f46e5'}] }, options:{ scales:{ y:{min:0, max:1}}}});
  }
  if(f1Ctx){
    baselineF1Chart = new Chart(f1Ctx, { type:'bar', data:{ labels:['F1-score'], datasets:[{label:'Baseline', data:[0], backgroundColor:'#0ea5e9'}] }, options:{ scales:{ y:{min:0, max:1}}}});
  }
  if(ghAccCtx){
    ghAccChart = new Chart(ghAccCtx, { type:'bar', data:{ labels:['Baseline','Improved'], datasets:[{label:'Accuracy', data:[0,0], backgroundColor:['#64748b','#16a34a']}]}, options:{ scales:{ y:{min:0, max:1}}}});
  }
  if(ghF1Ctx){
    ghF1Chart = new Chart(ghF1Ctx, { type:'bar', data:{ labels:['Baseline','Improved'], datasets:[{label:'F1-score', data:[0,0], backgroundColor:['#64748b','#16a34a']}]}, options:{ scales:{ y:{min:0, max:1}}}});
  }
  if(ghErrCtx){
    ghErrChart = new Chart(ghErrCtx, { type:'bar', data:{ labels:['Baseline','Improved'], datasets:[{label:'Error Rate (1-Acc)', data:[0,0], backgroundColor:['#f59e0b','#ef4444']}]}, options:{ scales:{ y:{min:0, max:1}}}});
  }
}

function drawConfusionMatrix(canvasId, cm){
  const canvas = document.getElementById(canvasId);
  if(!canvas || !cm) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0,0,w,h);
  const pad = 20;
  const gridW = w - pad*2;
  const gridH = h - pad*2;
  const cellW = gridW/2, cellH = gridH/2;
  const labels = [['TN','FP'],['FN','TP']];
  ctx.strokeStyle = '#94a3b8';
  ctx.fillStyle = '#111827';
  ctx.lineWidth = 1;
  ctx.font = '12px system-ui';
  for(let r=0;r<2;r++){
    for(let c=0;c<2;c++){
      const x = pad + c*cellW;
      const y = pad + r*cellH;
      ctx.strokeRect(x,y,cellW,cellH);
      const val = cm[r][c];
      ctx.fillText(labels[r][c]+': '+val, x+8, y+18);
    }
  }
  ctx.fillText('Predicted', w/2 - 24, pad - 6);
  ctx.save(); ctx.translate(6, h/2 + 24); ctx.rotate(-Math.PI/2); ctx.fillText('Actual', 0, 0); ctx.restore();
}

function setStatusFlag(status){
  const el = $('#statusFlag');
  if(!el) return;
  if(status.improved_trained){ el.textContent = 'Improved model active'; el.className='badge badge-green'; }
  else if(status.baseline_trained){ el.textContent = 'Baseline model trained'; el.className='badge badge-blue'; }
  else { el.textContent = 'Model not trained'; el.className='badge'; }
}

async function refreshStatus(){
  const res = await getJSON('/api/eval');
  if(res.status && res.body && res.body.status){ setStatusFlag(res.body.status); }
}

function bindTraining(){
  const btn = $('#trainBaselineBtn');
  if(!btn) return;
  btn.addEventListener('click', async ()=>{
    const s = $('#trainBaselineStatus'); s.textContent = 'Training baseline...';
    const res = await postJSON('/api/train_baseline', {});
    if(res.status && res.body.ok){
      s.textContent = 'Baseline model trained successfully.';
      const m = res.body.metrics || {};
      const acc = m.accuracy || 0, f1 = m.f1 || 0;
      baselineAccChart.data.datasets[0].data = [acc]; baselineAccChart.update();
      baselineF1Chart.data.datasets[0].data = [f1]; baselineF1Chart.update();
      drawConfusionMatrix('baselineCM', m.confusion_matrix);
      $('#baselinePredMs').textContent = (m.avg_pred_time_ms||0).toFixed(2);
      $('#baselineTrainSec').textContent = (m.train_time_sec||0).toFixed(2);
      $('#baselineName').textContent = (res.body.selected_baseline||'-');
      await refreshStatus();
    } else {
      s.textContent = 'Training failed.';
    }
  });
}

function bindImprove(){
  const btn = $('#improveBtn');
  if(!btn) return;
  btn.addEventListener('click', async ()=>{
    const s = $('#improveStatus'); s.textContent = 'Improving model...';
    const res = await postJSON('/api/improve_model', {});
    if(res.status && res.body.ok){
      s.textContent = 'Improved hybrid model trained and evaluated.';
      const b = res.body.baseline_metrics || {}; const i = res.body.improved_metrics || {}; const pct = res.body.improvement_pct || {};
      ghAccChart.data.datasets[0].data = [b.accuracy||0, i.accuracy||0]; ghAccChart.update();
      ghF1Chart.data.datasets[0].data = [b.f1||0, i.f1||0]; ghF1Chart.update();
      ghErrChart.data.datasets[0].data = [1-(b.accuracy||0), 1-(i.accuracy||0)]; ghErrChart.update();
      drawConfusionMatrix('ghBaselineCM', b.confusion_matrix);
      drawConfusionMatrix('ghImprovedCM', i.confusion_matrix);
      $('#baselineMs').textContent = (b.avg_pred_time_ms||0).toFixed(2);
      $('#improvedMs').textContent = (i.avg_pred_time_ms||0).toFixed(2);
      $('#accImp').textContent = (pct.accuracy!=null? pct.accuracy.toFixed(2) : '-');
      await refreshStatus();
    } else {
      s.textContent = 'Improvement failed.';
    }
  });
}

function bindLive(){
  const form = $('#liveForm');
  if(!form) return;
  form.addEventListener('submit', async (ev)=>{
    ev.preventDefault();
    const fd = new FormData(form);
    const payload = Object.fromEntries(Array.from(fd.entries()).map(([k,v])=> [k, (k==='mode'? v : Number(v))]));
    const s = $('#predictStatus'); s.textContent = 'Predicting...';
    const res = await postJSON('/api/input', payload);
    if(res.status && res.body.ok){
      const prob = res.body.prob ?? null; const risk = res.body.risk_level || '-';
      $('#riskLevel').textContent = risk; $('#riskLevel').className = `pill ${risk.toLowerCase()}`;
      $('#riskProb').textContent = prob!=null ? Number(prob).toFixed(3) : '-';
      // Basic alert text from risk level
      let alert = '-';
      if(risk==='High') alert = 'High risk: Consider taking a break and limiting short-form content consumption.';
      else if(risk==='Medium') alert = 'Moderate risk: Try a brief pause or switch to mindful content.';
      else if(risk==='Low') alert = 'Low risk: Maintain healthy usage patterns.';
      $('#alertMsg').textContent = alert;
      const tf = $('#topFactors'); tf.innerHTML='';
      const factors = (res.body.explain?.top_factors)||[];
      factors.forEach(f=>{ const li = document.createElement('li'); li.textContent = `${f.feature}: z=${f.z?.toFixed? f.z.toFixed(2): f.z} (value=${Number(f.value).toFixed(2)})`; tf.appendChild(li); });
      s.textContent = 'Prediction complete.';
    } else {
      s.textContent = res.body?.error || 'Prediction failed.';
    }
  });
}

window.addEventListener('DOMContentLoaded', async ()=>{
  initTabs();
  initCharts();
  bindTraining();
  bindImprove();
  bindLive();
  await refreshStatus();
});

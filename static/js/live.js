function $(sel){ return document.querySelector(sel); }

async function getJSON(url){
  try{
    const res = await fetch(url);
    if(!res.ok) return {status:false};
    return {status:true, body: await res.json()};
  }catch{ return {status:false}; }
}

async function postJSON(url, body){
  try{
    const res = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body||{})});
    const txt = await res.text();
    try { return {status: res.ok, body: JSON.parse(txt)}; } catch { return {status:false, body:{error:txt}}; }
  }catch(e){ return {status:false, body:{error:String(e)}}; }
}

function setStatusFlag(status){
  const el = $('#statusFlag');
  if(!el || !status) return;
  if(status.improved_trained){ el.textContent='Improved model active'; el.className='badge badge-green'; }
  else if(status.baseline_trained){ el.textContent='Baseline model trained'; el.className='badge badge-blue'; }
  else { el.textContent='Model not trained'; el.className='badge'; }
}

let accCompChart, f1CompChart, errCompChart;
function initCompCharts(){
  const accCtx = document.getElementById('accCompChart');
  const f1Ctx = document.getElementById('f1CompChart');
  const errCtx = document.getElementById('errCompChart');
  if(accCtx){
    accCompChart = new Chart(accCtx, { type:'bar', data:{ labels:['Baseline','Improved'], datasets:[{label:'Accuracy', data:[0,0], backgroundColor:['#64748b','#16a34a']}]}, options:{ scales:{ y:{min:0, max:1}}}});
  }
  if(f1Ctx){
    f1CompChart = new Chart(f1Ctx, { type:'bar', data:{ labels:['Baseline','Improved'], datasets:[{label:'F1-score', data:[0,0], backgroundColor:['#64748b','#16a34a']}]}, options:{ scales:{ y:{min:0, max:1}}}});
  }
  if(errCtx){
    errCompChart = new Chart(errCtx, { type:'bar', data:{ labels:['Baseline','Improved'], datasets:[{label:'Error Rate (1-Acc)', data:[0,0], backgroundColor:['#f59e0b','#ef4444']}]}, options:{ scales:{ y:{min:0, max:1}}}});
  }
}

function updateCompCharts(accB, f1B, accI, f1I){
  if(accCompChart){ accCompChart.data.datasets[0].data = [accB||0, accI||0]; accCompChart.update(); }
  if(f1CompChart){ f1CompChart.data.datasets[0].data = [f1B||0, f1I||0]; f1CompChart.update(); }
  if(errCompChart){ errCompChart.data.datasets[0].data = [1-(accB||0), 1-(accI||0)]; errCompChart.update(); }
}

let errTrendChart;
function initErrTrendChart(){
  const ctx = document.getElementById('errTrendChart');
  if(!ctx) return;
  errTrendChart = new Chart(ctx, {
    type: 'line',
    data: { labels: [], datasets: [
      { label: 'Baseline Error', data: [], borderColor: '#f59e0b', fill:false },
      { label: 'Improved Error', data: [], borderColor: '#10b981', fill:false }
    ]},
    options: { scales: { y: { min:0, max:1 } } }
  });
}

async function refreshStatus(){
  const res = await getJSON('/api/eval');
  if(res.status && res.body && res.body.status){ setStatusFlag(res.body.status); }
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
    if(res.status && res.body && res.body.ok){
      const prob = res.body.prob ?? null; const risk = res.body.risk_level || '-';
      $('#riskLevel').textContent = risk; $('#riskLevel').className = `pill ${risk.toLowerCase()}`;
      $('#riskProb').textContent = prob!=null ? Number(prob).toFixed(3) : '-';
      let alert = '-';
      if(risk==='High') alert = 'High risk: Consider taking a break and limiting short-form content consumption.';
      else if(risk==='Medium') alert = 'Moderate risk: Try a brief pause or switch to mindful content.';
      else if(risk==='Low') alert = 'Low risk: Maintain healthy usage patterns.';
      $('#alertMsg').textContent = alert;
      const tf = $('#topFactors'); tf.innerHTML='';
      const factors = (res.body.explain?.top_factors)||[];
      factors.forEach(f=>{ const li = document.createElement('li'); li.textContent = `${f.feature}: z=${(typeof f.z==='number'? f.z.toFixed(2): f.z)} (value=${Number(f.value).toFixed(2)})`; tf.appendChild(li); });
      s.textContent = 'Prediction complete.';
    } else {
      s.textContent = res.body?.error || 'Prediction failed.';
    }
  });
}

window.addEventListener('DOMContentLoaded', async ()=>{
  await refreshStatus();
  // Load and display metrics if available
  try{
    const res = await getJSON('/api/metrics');
    if(res.status && res.body){
      let bm = res.body.baseline_metrics?.metrics || res.body.baseline_metrics; // support both saved and response shapes
      if(bm){
        $('#mBaseAcc').textContent = (bm.accuracy??'-');
        $('#mBasePrec').textContent = (bm.precision??'-');
        $('#mBaseRec').textContent = (bm.recall??'-');
        $('#mBaseF1').textContent = (bm.f1??'-');
        $('#mBaseMs').textContent = (bm.avg_pred_time_ms!=null? Number(bm.avg_pred_time_ms).toFixed(3) : '-');
        $('#mBaseTrain').textContent = (bm.train_time_sec!=null? Number(bm.train_time_sec).toFixed(3) : '-');
        $('#mBaseCM').textContent = JSON.stringify(bm.confusion_matrix||'-');
      }
      const im = res.body.improved_metrics?.improved_metrics || res.body.improved_metrics; // support saved shape
      const ib = res.body.improved_metrics?.baseline_metrics; // baseline copy in improved file
      // If baseline metrics missing above, fall back to baseline copy embedded in improved file
      if(!bm && ib){
        $('#mBaseAcc').textContent = (ib.accuracy??'-');
        $('#mBasePrec').textContent = (ib.precision??'-');
        $('#mBaseRec').textContent = (ib.recall??'-');
        $('#mBaseF1').textContent = (ib.f1??'-');
        $('#mBaseMs').textContent = (ib.avg_pred_time_ms!=null? Number(ib.avg_pred_time_ms).toFixed(3) : '-');
        $('#mBaseCM').textContent = JSON.stringify(ib.confusion_matrix||'-');
        bm = ib; // for charts/improvement calc
      }
      if(im){
        $('#mImpAcc').textContent = (im.accuracy??'-');
        $('#mImpPrec').textContent = (im.precision??'-');
        $('#mImpRec').textContent = (im.recall??'-');
        $('#mImpF1').textContent = (im.f1??'-');
        $('#mImpMs').textContent = (im.avg_pred_time_ms!=null? Number(im.avg_pred_time_ms).toFixed(3) : '-');
        $('#mImpTrain').textContent = (im.train_time_sec!=null? Number(im.train_time_sec).toFixed(3) : '-');
        $('#mImpCM').textContent = JSON.stringify(im.confusion_matrix||'-');
      }
      // If both are present, compute accuracy improvement
      const aB = Number(bm?.accuracy ?? $('#mBaseAcc').textContent);
      const aI = Number(im?.accuracy ?? $('#mImpAcc').textContent);
      if(!isNaN(aB) && aB>0 && !isNaN(aI)){
        const imp = ((aI - aB) / aB) * 100.0;
        $('#mAccImprovement').textContent = imp.toFixed(2);
        // Update comparison charts
        initCompCharts();
        updateCompCharts(aB, (bm?.f1 ?? Number($('#mBaseF1').textContent)), aI, (im?.f1 ?? Number($('#mImpF1').textContent)));
      }
    }
  }catch(e){ /* ignore */ }
  bindLive();
});

function bindTestEval(){
  const btn = document.getElementById('testEvalBtn');
  if(!btn) return;
  btn.addEventListener('click', async ()=>{
    const status = document.getElementById('testEvalStatus');
    const nEl = document.getElementById('testNSamples');
    const n = Number(nEl?.value || 800);
    status.textContent = 'Evaluating...';
    const res = await postJSON('/api/test_eval', { n });
    if(!(res.status && res.body && res.body.ok)){
      status.textContent = res.body?.error || 'Evaluation failed';
      return;
    }
    status.textContent = 'Evaluation complete.';
    const b = res.body.baseline || {}; const i = res.body.improved || {};
    // Update metric cards with this test's results
    document.getElementById('mBaseAcc').textContent = (b.accuracy ?? '-');
    document.getElementById('mBasePrec').textContent = (b.precision ?? '-');
    document.getElementById('mBaseRec').textContent = (b.recall ?? '-');
    document.getElementById('mBaseF1').textContent = (b.f1 ?? '-');
    document.getElementById('mBaseMs').textContent = (b.avg_pred_time_ms!=null? Number(b.avg_pred_time_ms).toFixed(3): '-');
    document.getElementById('mBaseCM').textContent = JSON.stringify(b.confusion_matrix || '-');

    document.getElementById('mImpAcc').textContent = (i.accuracy ?? '-');
    document.getElementById('mImpPrec').textContent = (i.precision ?? '-');
    document.getElementById('mImpRec').textContent = (i.recall ?? '-');
    document.getElementById('mImpF1').textContent = (i.f1 ?? '-');
    document.getElementById('mImpMs').textContent = (i.avg_pred_time_ms!=null? Number(i.avg_pred_time_ms).toFixed(3): '-');
    document.getElementById('mImpCM').textContent = JSON.stringify(i.confusion_matrix || '-');

    // Accuracy improvement for this test run
    if(typeof b.accuracy === 'number' && b.accuracy>0 && typeof i.accuracy === 'number'){
      const imp = ((i.accuracy - b.accuracy)/b.accuracy)*100.0;
      document.getElementById('mAccImprovement').textContent = imp.toFixed(2);
    }

    // Update comparison charts for this test
    initCompCharts();
    updateCompCharts(b.accuracy, b.f1, i.accuracy, i.f1);

    // Error trend chart
    initErrTrendChart();
    if(errTrendChart){
      errTrendChart.data.labels = res.body.error_trend?.labels || [];
      errTrendChart.data.datasets[0].data = res.body.error_trend?.baseline || [];
      errTrendChart.data.datasets[1].data = res.body.error_trend?.improved || [];
      errTrendChart.update();
    }
  });
}

// Bind after DOMContentLoaded
document.addEventListener('DOMContentLoaded', bindTestEval);

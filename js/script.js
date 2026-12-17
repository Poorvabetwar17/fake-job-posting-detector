/* Simple tokenizer + multinomial naive bayes implementation in JS */
const dataset = [
  {text:"Hiring for data entry job, work from home, no registration fee", label:"real"},
  {text:"Urgent requirement for software developer, contact HR immediately", label:"real"},
  {text:"Congratulations! You have won a free iPhone, click the link to claim", label:"fake"},
  {text:"Part-time typing job, earn ₹5000 per day easily", label:"fake"},
  {text:"Looking for experienced Python developer at Google office", label:"real"},
  {text:"Register now and earn money instantly by filling online surveys", label:"fake"},
  {text:"We are hiring AI engineers with 2 years of experience", label:"real"},
  {text:"Limited time offer! Work from home and make ₹1 lakh per month", label:"fake"}
];

let model = null;

// utilities
function tokenize(s){
  return s.toLowerCase().replace(/[^a-z0-9\s₹]/g,' ').split(/\s+/).filter(Boolean);
}

// train multinomial NB with Laplace smoothing
function train(data, alpha=1){
  const classes = {};
  const vocab = new Set();
  data.forEach(d => {
    const cls = d.label;
    classes[cls] = classes[cls] || {count:0, wordCounts:{}};
    classes[cls].count += 1;
    const tokens = tokenize(d.text);
    tokens.forEach(t => {
      vocab.add(t);
      classes[cls].wordCounts[t] = (classes[cls].wordCounts[t] || 0) + 1;
    });
  });

  const totalDocs = data.length;
  const model = {classes, vocabSize: vocab.size, totalDocs, alpha};
  // precompute denominators
  for(const cls in classes){
    const wc = Object.values(classes[cls].wordCounts).reduce((a,b)=>a+b,0);
    classes[cls].denom = wc + alpha * model.vocabSize;
    classes[cls].prior = classes[cls].count / totalDocs;
  }
  return model;
}

function predict(model, text){
  const tokens = tokenize(text);
  const scores = {};
  for(const cls in model.classes){
    // log-probability
    let logp = Math.log(model.classes[cls].prior + 1e-12);
    tokens.forEach(t => {
      const count = model.classes[cls].wordCounts[t] || 0;
      const prob = (count + model.alpha) / model.classes[cls].denom;
      logp += Math.log(prob + 1e-12);
    });
    scores[cls] = logp;
  }
  // convert log scores to probabilities
  const maxLog = Math.max(...Object.values(scores));
  const exps = {};
  let sum = 0;
  for(const cls in scores){
    exps[cls] = Math.exp(scores[cls] - maxLog);
    sum += exps[cls];
  }
  const probs = {};
  for(const cls in exps) probs[cls] = exps[cls] / sum;
  // choose best
  let best = null; let bestP = -1;
  for(const cls in probs) { if(probs[cls] > bestP){best = cls; bestP = probs[cls];} }
  return {label: best, probabilities: probs};
}

// train initial model
function retrain() {
  model = train(dataset, 1);
}

// UI wiring
document.addEventListener("DOMContentLoaded", ()=>{
  retrain();
  const input = document.getElementById("inputText");
  const checkBtn = document.getElementById("checkBtn");
  const result = document.getElementById("result");
  const confidence = document.getElementById("confidence");
  const prog = document.getElementById("progbar");

  checkBtn.onclick = ()=>{
    const txt = input.value.trim();
    if(!txt){ alert("Enter a job description"); return; }
    const out = predict(model, txt);
    if(out.label === "fake"){
      result.textContent = "⚠️ This job post seems FAKE!";
      result.style.color = "var(--danger)";
    } else {
      result.textContent = "✅ This job post seems REAL!";
      result.style.color = "var(--good)";
    }
    const conf = Math.max(...Object.values(out.probabilities));
    confidence.textContent = `Confidence: ${(conf*100).toFixed(1)}%`;
    prog.style.width = `${(conf*100).toFixed(1)}%`;
  };

  document.getElementById("clearBtn").onclick = ()=>{
    input.value = ""; result.textContent=""; confidence.textContent=""; prog.style.width = "0%";
  };

  // sidebar example buttons
  document.querySelectorAll(".examples button, .example-inline").forEach(b=>{
    b.addEventListener("click", (e)=>{
      const t = e.currentTarget.getAttribute("data-text");
      input.value = t;
    });
  });

  // add & retrain
  document.getElementById("addRetrain").addEventListener("click", ()=>{
    const stext = document.getElementById("sampleText").value.trim();
    const sl = document.getElementById("sampleLabel").value;
    if(!stext){ alert("Enter sample text before adding."); return; }
    dataset.push({text: stext, label: sl});
    retrain();
    alert("Sample added and model retrained in browser.");
    document.getElementById("sampleText").value = "";
  });

});
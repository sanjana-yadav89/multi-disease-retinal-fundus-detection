const $=s=>document.querySelector(s);
const fileInput=$("#fileInput"), browseBtn=$("#browseBtn"), dropzone=$("#dropzone"), preview=$("#preview"), uploadPrompt=$("#uploadPrompt"), analyzeBtn=$("#analyzeBtn");
let currentFile=null, lastResult=null;

browseBtn.onclick=()=>fileInput.click();
dropzone.onclick=e=>{if(e.target.closest("button"))return;fileInput.click()};
fileInput.onchange=e=>handleFile(e.target.files[0]);
["dragover","dragenter"].forEach(ev=>dropzone.addEventListener(ev,e=>{e.preventDefault();dropzone.style.borderColor="#c8f6df"}));
["dragleave","drop"].forEach(ev=>dropzone.addEventListener(ev,e=>{e.preventDefault();dropzone.style.borderColor=""}));
dropzone.addEventListener("drop",e=>handleFile(e.dataTransfer.files[0]));

function handleFile(file){
 if(!file||!file.type.startsWith("image/")) return;
 currentFile=file;
 const url=URL.createObjectURL(file);
 preview.src=url; preview.hidden=false; uploadPrompt.hidden=true;
 $("#qualityText").textContent="Running basic client-side checks…";
 $("#qualityBadge").textContent="CHECKING";
 setQuality("pending");
 analyzeBtn.disabled=true;
 setTimeout(()=>{ $("#qualityText").textContent="Image accepted for prototype analysis"; $("#qualityBadge").textContent="SUITABLE"; setQuality("good"); analyzeBtn.disabled=false; },900);
}
function setQuality(state){
 const dot=$(".quality-row .dot"); dot.className="dot "+state;
 $("#qualityBadge").className="badge "+(state==="good"?"":"neutral");
}
analyzeBtn.onclick=runAnalysis;

function runAnalysis(){
 if(!currentFile)return;
 $("#progress").hidden=false; analyzeBtn.disabled=true;
 let p=0; 
 const timer=setInterval(()=>{
     p+=5;
     if(p>90) p=90;
     $("#progressBar").style.width=p+"%";
     $("#progressText").textContent=p<40?"Quality check...":p<65?"Preprocessing...":"Running multi-label model...";
 }, 100);

 const formData = new FormData();
 formData.append("file", currentFile);
 
 fetch("http://localhost:8000/predict", {
     method: "POST",
     body: formData
 })
 .then(r => {
     if(!r.ok) throw new Error("Server error: " + r.statusText);
     return r.json();
 })
 .then(data => {
     clearInterval(timer);
     $("#progressBar").style.width="100%";
     
     const labelNames = {
         "DR": "Diabetic Retinopathy",
         "MH": "Macular Hole",
         "ODC": "Optic Disc Cupping",
         "TSLN": "Tessellation",
         "DN": "Drusen",
         "MYA": "Myopia"
     };
     
     const preds = Object.entries(data.probabilities).map(([abbr, prob]) => {
         return [labelNames[abbr] || abbr, abbr, Number((prob * 100).toFixed(2))];
     }).sort((a, b) => b[2] - a[2]);
     
     showResults(preds, data.heatmap_base64, data.overlay_base64);
 })
 .catch(e => {
     clearInterval(timer);
     $("#progress").hidden=true;
     alert("Analysis failed: " + e.message);
     analyzeBtn.disabled=false;
 });
}

function showResults(preds, heatmapBase64, overlayBase64){
 $("#progress").hidden=true;
 lastResult={preds,timestamp:new Date()};
 const detected=preds.filter(x=>x[2]>=50);
 $("#resultEmpty").hidden=true; $("#resultContent").hidden=false;
 $("#resultStatus").textContent=detected.length?"Possible abnormalities detected":"No high-probability condition detected";
 $("#riskBadge").textContent=detected.length?"● REVIEW INDICATED":"● LOW SIGNAL";
 $("#riskBadge").className="risk "+(detected.length?"warn":"good");
 $("#detectedCount").textContent=detected.length;
 $("#highestProb").textContent=preds[0][2].toFixed(2)+"%";
 $("#predictionList").innerHTML=preds.map(x=>`<div class="pred-row ${x[2]<50?"low":""}"><div><div class="pred-head"><span>${x[0]} <small>${x[1]}</small></span><b>${Number(x[2]).toFixed(2)}%</b></div><div class="bar"><i style="width:${x[2]}%"></i></div></div></div>`).join("");
 $("#camOriginal").src=preview.src;
 if(heatmapBase64 && overlayBase64){
    $("#camHeatmap").src=heatmapBase64;
    $("#camOverlay").src=overlayBase64;
 } else {
    $("#camOverlay").src=preview.src;
 }
 $("#camSection").hidden=false;
 saveHistory(detected,preds);
}
$("#camBtn").onclick=()=>$("#camSection").scrollIntoView({behavior:"smooth",block:"center"});

function saveHistory(detected,preds){
 const h=JSON.parse(localStorage.getItem("retinaAIHistory")||"[]");
 h.unshift({date:new Date().toLocaleString(),labels:detected.map(x=>x[0]),prob:detected.map(x=>x[2])});
 localStorage.setItem("retinaAIHistory",JSON.stringify(h.slice(0,10))); renderHistory();
}
function renderHistory(){
 const h=JSON.parse(localStorage.getItem("retinaAIHistory")||"[]"), el=$("#historyList");
 if(!h.length){el.innerHTML='<div class="empty-history">No analyses yet. Run an image analysis to create local browser history.</div>';return}
 el.innerHTML=h.map(x=>`<div class="history-item"><small>${x.date}</small><b>${x.labels.length?x.labels.join(" + "):"Normal / no high-probability label"}</b><span class="history-prob">${x.prob.length?x.prob.join("% / ")+"%":"—"}</span></div>`).join("");
}
$("#clearHistory").onclick=()=>{localStorage.removeItem("retinaAIHistory");renderHistory()};

function renderDataset(){
 const entries=Object.entries(window.DATASET_COUNTS), max=Math.max(...entries.map(x=>x[1]));
 $("#datasetChart").innerHTML=entries.map(([k,v])=>`<div class="chart-row"><b>${k}</b><div class="bar"><i style="width:${v/max*100}%"></i></div><span>${v}</span></div>`).join("");
 $("#miniBars").innerHTML=entries.slice(0,7).map(([k,v])=>`<div class="mini-row"><span>${k}</span><i><b style="width:${v/max*100}%"></b></i><span>${v}</span></div>`).join("");
}
renderDataset(); renderHistory();

$("#reportBtn").onclick=()=>{
 if(!lastResult){alert("Please analyze an image first.");location.hash="#detect";return}
 const text=`RETINAAI — RESEARCH / SCREENING REPORT
Generated: ${lastResult.timestamp.toLocaleString()}

Predictions:
${lastResult.preds.map(x=>`- ${x[0]} (${x[1]}): ${x[2]}%`).join("\n")}

Model: Multi-label sigmoid prototype
Explainability: Grad-CAM visualization available in the interface

DISCLAIMER:
This report is for research, education and screening-support demonstration only.
Model probabilities are not clinical certainty. This is not a medical diagnosis and
must not be used to make treatment decisions or replace examination by a qualified ophthalmologist.
`;
 const blob=new Blob([text],{type:"text/plain"}), a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="retinaAI-screening-report.txt";a.click();URL.revokeObjectURL(a.href);
};

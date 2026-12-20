const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const detected = document.getElementById("detected");
const confidence = document.getElementById("confidence");
const bar = document.getElementById("bar");
const sentence = document.getElementById("sentence");
const statusEl = document.getElementById("status");
const hint = document.getElementById("hint");

let stream = null;
let hands = null;
let camera = null;
let words = [];
let lastSign = "";
let lastAddedTime = 0;
let predictionBusy = false;
// A sign is added once per continuous gesture. Lower-confidence/no-hand frames re-arm it.
let candidateHistory = [];
let committedSign = "";
let neutralFrameCount = 0;
const STABLE_VOTES = 6;
const REARM_NEUTRAL_FRAMES = 8;
let frameBuffer = [];
let lastSampleAt = 0;
const BUFFER_SIZE = 30;
const SAMPLE_INTERVAL = 80;
const TRAINING_KEY = "signbridgeSequenceModelV1";
let trainingMode = false;
let trainingLabel = "";
let trainingFrames = [];
let trainingStartedAt = 0;
const TRAIN_DURATION = 2800;

function speak(text){
  if(!text) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.rate = 0.9;
  speechSynthesis.speak(u);
}

function getModel(){
  try{return JSON.parse(localStorage.getItem(TRAINING_KEY)||"{}");}
  catch{return {};}
}
function saveModel(model){localStorage.setItem(TRAINING_KEY,JSON.stringify(model));}
function trainedLabels(){return Object.keys(getModel()).filter(k=>Array.isArray(getModel()[k])&&getModel()[k].length);}

function clearSentence(){
  words=[];
  lastSign="";
  lastAddedTime=0;
  candidateHistory=[];
  committedSign="";
  neutralFrameCount=0;
  sentence.textContent="Your signs will appear here.";
}
document.getElementById("clear").onclick=()=>{
  clearSentence();
  detected.textContent="—";
  confidence.textContent="0%";
  bar.style.width="0%";
};

async function enableCamera(){
  try{
    if(stream){statusEl.textContent="Camera already running";return;}
    stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:1280},height:{ideal:720}},audio:false});
    video.srcObject=stream;
    await video.play();
    statusEl.textContent="Camera on";
    hint.style.display="none";
    startHands();
  }catch(e){
    console.error(e);
    statusEl.textContent="Camera permission needed";
    hint.textContent="Allow camera access in Chrome, then click Enable camera again.";
  }
}
document.getElementById("start").onclick=enableCamera;

function startHands(){
  if(hands)return;
  hands=new Hands({locateFile:file=>`https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`});
  hands.setOptions({maxNumHands:2,modelComplexity:1,minDetectionConfidence:0.65,minTrackingConfidence:0.65});
  hands.onResults(onResults);
  camera=new Camera(video,{onFrame:async()=>{await hands.send({image:video});},width:1280,height:720});
  camera.start();
}

function normalizeHand(points){
  if(!points||points.length<21)return new Array(63).fill(0);
  const w=points[0];
  let scale=0;
  for(const p of points)scale=Math.max(scale,Math.hypot(p.x-w.x,p.y-w.y,p.z-w.z));
  scale=Math.max(scale,0.05);
  const out=[];
  for(const p of points){
    out.push((p.x-w.x)/scale,(p.y-w.y)/scale,(p.z-w.z)/scale);
  }
  return out;
}

function frameFeatures(allHands, handedness){
  const slots={Left:null,Right:null};
  const fallback=[];
  allHands.forEach((h,i)=>{
    const label=handedness?.[i]?.classification?.[0]?.label;
    if(label&&slots[label]===null)slots[label]=h;
    else fallback.push(h);
  });
  for(const h of fallback){
    if(slots.Left===null)slots.Left=h; else if(slots.Right===null)slots.Right=h;
  }
  const left=normalizeHand(slots.Left), right=normalizeHand(slots.Right);
  // Keep wrist position so movement signs can be learned, while normalizing the scale.
  const wrist=[];
  for(const slot of [slots.Left,slots.Right]){
    if(slot){wrist.push(slot[0].x,slot[0].y,slot[0].z);}
    else wrist.push(0,0,0);
  }
  return left.concat(right,wrist);
}

function resampleSequence(seq,n=24){
  if(!seq.length)return [];
  if(seq.length===n)return seq;
  const out=[];
  for(let i=0;i<n;i++){
    const pos=i*(seq.length-1)/(n-1);
    const a=Math.floor(pos), b=Math.min(seq.length-1,a+1), t=pos-a;
    out.push(seq[a].map((v,j)=>v*(1-t)+seq[b][j]*t));
  }
  return out;
}

function sequenceDistance(a,b){
  const A=resampleSequence(a,24),B=resampleSequence(b,24);
  let total=0,count=0;
  for(let i=0;i<24;i++){
    // Shape features are first 126 dimensions; wrist trajectory is last 6.
    for(let j=0;j<126;j++){total+=Math.abs(A[i][j]-B[i][j]);count++;}
    for(let j=126;j<132;j++){total+=0.7*Math.abs(A[i][j]-B[i][j]);count+=0.7;}
  }
  return total/count;
}

function predictFromModel(seq){
  const model=getModel();
  const labels=Object.keys(model).filter(k=>model[k]?.length);
  if(!labels.length)return {sign:"TRAIN A SIGN",confidence:0};
  const scores=[];
  for(const label of labels){
    const samples=model[label];
    let best=Infinity;
    for(const sample of samples)best=Math.min(best,sequenceDistance(seq,sample));
    scores.push({label,d:best});
  }
  scores.sort((a,b)=>a.d-b.d);
  const best=scores[0];
  const second=scores[1]?.d ?? best.d+1;
  // Convert distance and margin into a conservative confidence.
  const absolute=Math.max(0,1-best.d/1.65);
  const margin=Math.min(1,Math.max(0,(second-best.d)/(second+0.001))*2);
  const conf=Math.min(0.98,0.55*absolute+0.45*margin);
  return {sign:conf>=0.55?best.label:"UNCERTAIN",confidence:conf};
}

function staticShapeFromFrame(allHands){
  // Static signs are intentionally limited to avoid false semantic claims.
  if(allHands.length!==1)return null;
  const p=allHands[0];
  const ext=[];
  const angle=(a,b,c)=>{
    const ba=[a.x-b.x,a.y-b.y,a.z-b.z],bc=[c.x-b.x,c.y-b.y,c.z-b.z];
    const ma=Math.hypot(...ba),mc=Math.hypot(...bc);if(!ma||!mc)return 0;
    const d=(ba[0]*bc[0]+ba[1]*bc[1]+ba[2]*bc[2])/(ma*mc);
    return Math.acos(Math.max(-1,Math.min(1,d)))*180/Math.PI;
  };
  const finger=(m,pip,dip,tip)=>angle(p[m],p[pip],p[dip])>145&&angle(p[pip],p[dip],p[tip])>145&&Math.hypot(p[tip].x-p[0].x,p[tip].y-p[0].y)>Math.hypot(p[pip].x-p[0].x,p[pip].y-p[0].y)*1.04;
  const thumb=angle(p[2],p[3],p[4])>145&&Math.hypot(p[4].x-p[0].x,p[4].y-p[0].y)>Math.hypot(p[3].x-p[0].x,p[3].y-p[0].y)*1.04;
  ext.push(thumb,finger(5,6,7,8),finger(9,10,11,12),finger(13,14,15,16),finger(17,18,19,20));
  const n=ext.filter(Boolean).length;
  if(ext[0]&&ext[1]&&ext[4]&&!ext[2]&&!ext[3])return {sign:"I LOVE YOU",confidence:.92};
  if(ext[0]&&!ext.slice(1).some(Boolean))return {sign:p[4].y<p[0].y-.08?"GOOD":"BAD",confidence:.86};
  if(ext[1]&&!ext[2]&&!ext[3]&&!ext[4])return {sign:"ONE",confidence:.9};
  if(ext[1]&&ext[2]&&!ext[3]&&!ext[4])return {sign:"TWO",confidence:.9};
  if(ext[1]&&ext[2]&&ext[3]&&!ext[4])return {sign:"THREE",confidence:.9};
  if(!ext[0]&&ext[1]&&ext[2]&&ext[3]&&ext[4])return {sign:"FOUR",confidence:.9};
  if(n===5)return {sign:"FIVE",confidence:.92};
  return null;
}

function addToSentence(sign,conf){
  if(!sign || ["NO HAND","UNKNOWN","UNCERTAIN","TRAIN A SIGN","GET READY","FIST"].includes(sign) || conf<.62){
    neutralFrameCount++;
    candidateHistory=[];
    if(neutralFrameCount>=REARM_NEUTRAL_FRAMES) committedSign="";
    return;
  }
  neutralFrameCount=0;
  candidateHistory.push(sign);
  if(candidateHistory.length>STABLE_VOTES) candidateHistory.shift();
  if(candidateHistory.length<STABLE_VOTES) return;
  const counts={};
  for(const item of candidateHistory) counts[item]=(counts[item]||0)+1;
  const [stableSign,votes]=Object.entries(counts).sort((a,b)=>b[1]-a[1])[0];
  if(votes<STABLE_VOTES-1 || stableSign!==sign) return;
  // Do not append the same sign repeatedly while the hand remains in the same pose.
  if(stableSign===committedSign) return;
  words.push(stableSign);
  sentence.textContent=words.join(" ");
  lastSign=stableSign;
  lastAddedTime=Date.now();
  committedSign=stableSign;
  candidateHistory=[];
}

function updateRecognition(data){
  const sign=data.sign||"UNKNOWN",conf=Number(data.confidence||0),pct=Math.round(conf*100);
  detected.textContent=sign;confidence.textContent=`${pct}%`;bar.style.width=`${pct}%`;
  if(trainingMode)return;
  addToSentence(sign,conf);
}

async function onResults(results){
  canvas.width=video.videoWidth||1280;canvas.height=video.videoHeight||720;ctx.clearRect(0,0,canvas.width,canvas.height);
  const allHands=results.multiHandLandmarks||[];
  if(!allHands.length){
    detected.textContent=trainingMode?"READY":"NO HAND";confidence.textContent="0%";bar.style.width="0%";
    if(!trainingMode) addToSentence("NO HAND",0);
    frameBuffer=[];
    return;
  }
  allHands.forEach(l=>{drawConnectors(ctx,l,HAND_CONNECTIONS,{color:"#fff",lineWidth:3});drawLandmarks(ctx,l,{color:"#7569ff",lineWidth:1,radius:5});});
  const feat=frameFeatures(allHands,results.multiHandedness);
  const now=performance.now();
  if(now-lastSampleAt>=SAMPLE_INTERVAL){
    frameBuffer.push(feat);if(frameBuffer.length>BUFFER_SIZE)frameBuffer.shift();lastSampleAt=now;
  }
  if(trainingMode){
    trainingFrames.push(feat);
    const elapsed=Date.now()-trainingStartedAt;
    const remaining=Math.max(0,TRAIN_DURATION-elapsed);
    const pct=Math.min(100,Math.round(elapsed/TRAIN_DURATION*100));
    detected.textContent=`RECORDING ${trainingLabel}`;confidence.textContent=`${pct}%`;bar.style.width=`${pct}%`;
    if(elapsed>=TRAIN_DURATION)finishTraining();
    return;
  }
  if(frameBuffer.length<12){updateRecognition(staticShapeFromFrame(allHands)||{sign:"GET READY",confidence:.3});return;}
  if(predictionBusy)return;
  predictionBusy=true;
  try{
    const trained=predictFromModel(frameBuffer);
    const staticPrediction=staticShapeFromFrame(allHands);
    // Trained sequence signs take priority; static signs are fallback only when no trained model is confident.
    if(trained.confidence>=.55)updateRecognition(trained);else updateRecognition(staticPrediction||trained);
  }finally{predictionBusy=false;}
}

document.getElementById("speak").onclick=()=>speak(words.length?words.join(" "):sentence.textContent);

// ---------------- Personal ISL sequence trainer ----------------
const trainSelect=document.getElementById("trainSign");
const trainButton=document.getElementById("trainButton");
const trainStatus=document.getElementById("trainStatus");
const trainCounts=document.getElementById("trainCounts");
const eraseModel=document.getElementById("eraseModel");
const TRAIN_LABELS=[
  "HELLO","THANK YOU","GOOD BYE","HELP","PLEASE","SORRY","YES","NO","HOW YOU","NICE MEET YOU","GOOD MORNING","GOOD NIGHT","SEE YOU LATER","WELCOME","STOP","I NEED HELP","YOU OK",
  "MORE","BOOK","SCHOOL","WANT","MAYBE","GAME","NAME","LEARN",
  "ONE","TWO","THREE","FOUR","FIVE","I LOVE YOU","GOOD","BAD","OK","PEACE"
];
if(trainSelect){
  trainSelect.innerHTML=TRAIN_LABELS.map(x=>`<option value="${x}">${x}</option>`).join("");
  trainButton.onclick=async()=>{await enableCamera();startTraining(trainSelect.value);};
  eraseModel.onclick=()=>{localStorage.removeItem(TRAINING_KEY);renderTrainCounts();trainStatus.textContent="Training library cleared. Record 3–5 examples per sign.";};
  renderTrainCounts();
}
function renderTrainCounts(){
  if(!trainCounts)return;
  const m=getModel();
  trainCounts.innerHTML=TRAIN_LABELS.map(x=>`<span class="train-chip">${x}: <b>${m[x]?.length||0}</b></span>`).join("");
}
function startTraining(label){
  if(trainingMode)return;
  trainingMode=true;trainingLabel=label;trainingFrames=[];trainingStartedAt=Date.now();
  frameBuffer=[];trainStatus.textContent=`Recording ${label} for 2.8 seconds. Keep every required hand visible and perform the full movement naturally.`;
}
function finishTraining(){
  if(!trainingMode)return;
  trainingMode=false;
  if(trainingFrames.length<15){trainStatus.textContent="Not enough frames. Try again with your whole hand visible.";return;}
  const model=getModel();model[trainingLabel]=model[trainingLabel]||[];model[trainingLabel].push(resampleSequence(trainingFrames,24));
  if(model[trainingLabel].length>8)model[trainingLabel]=model[trainingLabel].slice(-8);
  saveModel(model);renderTrainCounts();
  trainStatus.textContent=`Saved ${trainingLabel}. Record 3–5 varied examples. For two-hand signs, keep both hands visible throughout the recording.`;
  detected.textContent="READY";confidence.textContent="0%";bar.style.width="0%";
}

const phraseData = [
  ["Greetings","👋","Hello","HELLO","Practice the greeting clearly."],
  ["Greetings","🙂","How are you?","HOW YOU","Practice the complete phrase."],
  ["Greetings","😊","I am fine.","ME FINE","Useful response to a greeting."],
  ["Greetings","🤝","Nice to meet you.","NICE MEET YOU","Useful during introductions."],
  ["Greetings","🙋","My name is...","MY NAME","Follow with fingerspelling."],
  ["Greetings","🌅","Good morning","GOOD MORNING","Practice as a complete phrase."],
  ["Greetings","🌙","Good night","GOOD NIGHT","Useful for ending the day."],

  ["Manners","🙏","Thank you","THANK YOU","Important everyday phrase."],
  ["Manners","🤲","Please","PLEASE","Use for a polite request."],
  ["Manners","🙇","Sorry","SORRY","Useful when apologizing."],
  ["Manners","❓","I don't understand","I DON'T UNDERSTAND","Use when communication is unclear."],
  ["Manners","🐢","Please slow down","PLEASE SLOW DOWN","Ask the other person to sign slowly."],
  ["Manners","🔁","Please sign again","PLEASE SIGN AGAIN","Ask someone to repeat a sign."],

  ["Daily Life","🚻","Where is the bathroom?","BATHROOM WHERE","Useful in public places."],
  ["Daily Life","💧","I need water","ME NEED WATER","Everyday need."],
  ["Daily Life","🍽️","I need food","ME NEED FOOD","Practice the complete phrase."],
  ["Daily Life","🚌","Where is the bus?","BUS WHERE","Useful while travelling."],
  ["Daily Life","🚆","Where is the train?","TRAIN WHERE","Useful at railway stations."],
  ["Daily Life","💰","How much?","HOW MUCH","Useful while shopping."],
  ["Daily Life","🛒","I want this","ME WANT THIS","Useful while shopping."],

  ["Help","🆘","Do you need help?","HELP NEED","Offer assistance."],
  ["Help","🤝","How can I help you?","HELP YOU HOW","Direct offer of assistance."],
  ["Help","💚","Are you okay?","YOU OK","Check on someone."],
  ["Help","✋","Stop","STOP","Urgent stop instruction."],

  ["Emergency","🚑","I need a doctor","ME NEED DOCTOR","Medical emergency phrase."],
  ["Emergency","📞","Call an ambulance","CALL AMBULANCE","Request medical assistance."],
  ["Emergency","🚓","Call the police","CALL POLICE","Request police assistance."],
  ["Emergency","❤️","I am hurt","ME HURT","Communicate an injury."],
  ["Emergency","📍","I am lost","ME LOST","Ask for assistance."],
  ["Emergency","👨‍👩‍👧","Call my family","CALL MY FAMILY","Request family contact."],
  ["Emergency","🏥","Where is the hospital?","HOSPITAL WHERE","Emergency question."],
  ["Emergency","⚠️","Emergency","EMERGENCY","Urgent assistance."],

  ["Both Hands","🆘","Help","HELP","Closed fist with thumb up rests on the open palm; lift both hands together. Record this movement in AI Trainer."],
  ["Both Hands","✋","Stop","STOP","Bring the edge of one open hand down onto the other palm. Record this movement in AI Trainer."],
  ["Both Hands","🤏","More","MORE","Bring pinched fingertips together, pull apart and tap again. Record this movement in AI Trainer."],
  ["Both Hands","📖","Book","BOOK","Hold palms together like a closed book, then open outward. Record this movement in AI Trainer."],
  ["Both Hands","👏","School","SCHOOL","Clap open hands together twice. Record this movement in AI Trainer."],
  ["Both Hands","🤲","Want","WANT","Hold palms up with curved fingers and pull both hands toward you. Record this movement in AI Trainer."],
  ["Both Hands","↕️","Maybe","MAYBE","Hold palms up and move hands up and down alternately. Record this movement in AI Trainer."],
  ["Both Hands","🤙","Game","GAME","Make Y handshapes with both hands and tap knuckles together. Record this movement in AI Trainer."],
  ["Both Hands","👐","Name","NAME","Tap the index and middle fingers of both hands together twice. Record this movement in AI Trainer."],
  ["Both Hands","🧠","Learn","LEARN","Scoop the dominant hand from the other palm toward the forehead. Record this movement in AI Trainer."],

  ["One Hand","👋","Hello","HELLO","Train your own clear ISL greeting example in AI Trainer."],
  ["One Hand","🙏","Thank you","THANK YOU","Train the one-hand variation used by your ISL instructor."],
  ["One Hand","👋","Goodbye","GOOD BYE","Train a clear one-hand goodbye movement."],
  ["One Hand","🤟","I love you","I LOVE YOU","Hold the thumb, index and little finger extended."],
  ["One Hand","☝️","One","ONE","Extend the index finger."],
  ["One Hand","✌️","Two","TWO","Extend the index and middle fingers."],
  ["One Hand","👍","Good","GOOD","Thumbs-up handshape; train the ISL form you have learned."],
  ["Basic Signs","👍","Good","GOOD","Practice the positive concept."],
  ["Basic Signs","👎","Bad","BAD","Practice the opposite concept."],
  ["Basic Signs","❤️","I love you","I LOVE YOU","Practice the hand shape carefully."],
  ["Basic Signs","👌","OK","OK","Practice the hand shape."],
  ["Basic Signs","✌️","Peace","PEACE","Practice the two-finger shape."],
  ["Basic Signs","1️⃣","One","ONE","Practice with one extended finger."],
  ["Basic Signs","2️⃣","Two","TWO","Practice with two extended fingers."],
  ["Basic Signs","3️⃣","Three","THREE","Practice with three extended fingers."],
  ["Basic Signs","4️⃣","Four","FOUR","Practice with four extended fingers."],
  ["Basic Signs","5️⃣","Five","FIVE","Practice with five extended fingers."]
].map(([cat,icon,title,gloss,tip])=>({cat,icon,title,gloss,tip}));

const categories = ["All",...new Set(phraseData.map(x=>x.cat))];
const filters = document.getElementById("filters");
const cards = document.getElementById("cards");
let activeCategory = "All";

filters.innerHTML = categories.map(c=>`<button class="filter ${c==="All"?"active":""}" data-category="${c}">${c}</button>`).join("");
filters.querySelectorAll(".filter").forEach(btn=>{
  btn.onclick=()=>{
    activeCategory=btn.dataset.category;
    filters.querySelectorAll(".filter").forEach(x=>x.classList.toggle("active",x===btn));
    renderCards();
  };
});

function renderCards(){
  const list=activeCategory==="All"?phraseData:phraseData.filter(x=>x.cat===activeCategory);
  cards.innerHTML=list.map(item=>{
    const index=phraseData.indexOf(item);
    return `<button class="card" data-index="${index}">
      <div class="sign-icon">${item.icon}</div>
      <b>${item.title}</b>
      <small>${item.gloss}</small>
      <span>Practice →</span>
    </button>`;
  }).join("");
  cards.querySelectorAll(".card").forEach(card=>{
    card.onclick=()=>openPractice(phraseData[Number(card.dataset.index)]);
  });
}

function openPractice(item){
  const section=document.getElementById("practice");
  section.hidden=false;
  document.getElementById("practiceTitle").textContent=item.title;
  document.getElementById("practiceGloss").innerHTML=`<strong>ISL gloss:</strong> ${item.gloss}<br><span>${item.tip}</span>`;
  section.scrollIntoView({behavior:"smooth",block:"center"});
  document.getElementById("practiceSpeak").onclick=()=>speak(item.title);
  document.getElementById("practiceCamera").onclick=enableCamera;
}

document.getElementById("practiceClose").onclick=()=>{
  document.getElementById("practice").hidden=true;
};

let dailyQuestions=[];
let currentQuestion=0;
let dailyScore=0;

function createDailyPractice(){
  const today=new Date().toISOString().slice(0,10);
  let saved=JSON.parse(localStorage.getItem("signbridgeDaily")||"null");

  if(!saved || saved.date!==today){
    const shuffled=[...phraseData].sort(()=>Math.random()-0.5);
    saved={
      date:today,
      questions:shuffled.slice(0,5).map(x=>phraseData.indexOf(x)),
      score:0
    };
    localStorage.setItem("signbridgeDaily",JSON.stringify(saved));
  }
  dailyQuestions=saved.questions;
  dailyScore=saved.score||0;
  currentQuestion=0;
  renderDailyQuestion();
}

function renderDailyQuestion(){
  const box=document.getElementById("dailyQuestion");
  if(currentQuestion>=dailyQuestions.length){
    box.innerHTML=`<div class="daily-complete">
      <div class="daily-big">🎉</div>
      <h3>Daily practice complete!</h3>
      <p>Your score: <strong>${dailyScore}/${dailyQuestions.length}</strong></p>
      <button class="primary" onclick="createDailyPractice()">Practice Again</button>
    </div>`;
    return;
  }

  const item=phraseData[dailyQuestions[currentQuestion]];
  box.innerHTML=`<div class="daily-top"><span>Question ${currentQuestion+1}/${dailyQuestions.length}</span><span>Score: ${dailyScore}</span></div>
    <div class="daily-icon">${item.icon}</div>
    <h3>${item.title}</h3>
    <p>${item.tip}</p>
    <div class="daily-actions">
      <button class="primary" onclick="openDailyCamera()">📷 Show Sign</button>
      <button onclick="speak(${JSON.stringify(item.title)})">🔊 Hear Phrase</button>
      <button onclick="showDailyAnswer()">👁 Show Answer</button>
    </div>
    <div id="dailyAnswer" class="daily-answer" hidden>
      <strong>${item.gloss}</strong><br>
      Practice this sign in front of the camera.
      <div class="daily-mark">
        <button class="primary" onclick="dailyCorrect()">✓ I got it</button>
        <button onclick="dailyWrong()">Try Again</button>
      </div>
    </div>`;
}

function showDailyAnswer(){
  const el=document.getElementById("dailyAnswer");
  if(el) el.hidden=!el.hidden;
}
function openDailyCamera(){
  enableCamera();
  document.getElementById("translate").scrollIntoView({behavior:"smooth"});
}
function dailyCorrect(){
  dailyScore++;
  saveDailyScore();
  currentQuestion++;
  renderDailyQuestion();
}
function dailyWrong(){
  currentQuestion++;
  renderDailyQuestion();
}
function saveDailyScore(){
  const saved=JSON.parse(localStorage.getItem("signbridgeDaily")||"{}");
  saved.score=dailyScore;
  saved.questions=dailyQuestions;
  saved.date=new Date().toISOString().slice(0,10);
  localStorage.setItem("signbridgeDaily",JSON.stringify(saved));
}

const emergencyItems=[
  "Medical emergency","I need help","Call my family","Call police",
  "I am lost","I need water","I need a doctor","Call an ambulance"
];
document.getElementById("emergencyGrid").innerHTML=emergencyItems.map(t=>`<button onclick="speak(${JSON.stringify(t)})">${t}</button>`).join("");

renderCards();
createDailyPractice();

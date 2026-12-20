import fs from "node:fs";
const data=JSON.parse(fs.readFileSync("training.json","utf8"));
const split=28*96;
const names=["outdoorAirGain","massAirGain","outdoorMassGain","airMassGain","solarAirGain","solarMassGain","occupiedInternalGain","occupiedExtraOutdoorGain","coolingTempGain","sensibleCapReference","capOutdoorSensitivity","capHumiditySensitivity","controllerResponse","initialMassOffset"];
const lower=[.001,.004,.0002,.0002,0,0,.001,0,.05,1.6,0,0,.6,-3];
const upper=[.15,.42,.05,.12,1.9,.15,1.9,.16,.75,6.0,.35,.3,1.37,3];
const start=[.025,.095,.006,.016,.25,.04,.18,.025,.26,3.9,.13,.12,1,0];
const initialSteps=[.01,.026,.004,.006,.13,.015,.07,.018,.06,.45,.08,.06,.1,.55];

function runCase(rows,p,n,collect=false){
 const [ao,am,mo,ma,sa,sm,i,v,k,cap,co,cw,resp,init]=p;
 let air=rows[0][5],mass=air+init,loss=0;
 const out=collect?[]:null;
 for(let j=0;j<n;j++){
   const [outdoor,sun,humidity,occ,setpoint,actual,qref]=rows[j];
   const free=air+(ao+v*occ)*(outdoor-air)+am*(mass-air)+sa*sun+i*occ;
   const capNow=Math.max(0,Math.min(6.5,cap-co*Math.max(0,outdoor-air)-cw*(humidity-14)));
   const q=occ?Math.max(0,Math.min(capNow,(free-setpoint)*resp/k)):0;
   const newAir=free-k*q;
   mass+=(mo*(outdoor-mass)+ma*(air-mass)+sm*sun);
   air=newAir;
   const diff=air-actual;
   const qdiff=q-qref;
   loss+=diff*diff*(occ?1.4:1)+0.22*qdiff*qdiff;
   if(collect)out.push([air,q]);
 }
 return collect?out:loss/n;
}
function objective(p){
 return data.reduce((value,record)=>value+runCase(record,p,split),0)/data.length;
}
function local(p,steps,order){
 let val=objective(p);
 for(let pass=0;pass<75;pass++){
   let progress=0;
   for(const i of order){
     let next=p[i],best=val;
     const old=p[i];
     for(const sign of [-1,1]){
       const candidate=Math.max(lower[i],Math.min(upper[i],old+sign*steps[i]));
       if(candidate===old) continue;
       p[i]=candidate;
       const score=objective(p);
       if(score<best-1e-10){best=score;next=candidate;}
     }
     p[i]=next;
     if(best<val){progress+=val-best;val=best;}
   }
   if(progress<.0012 || (pass+1)%14===0) steps=steps.map(x=>x*.72);
   if(steps[0]<.000035)break;
 }
 return {p,val};
}
const order=names.map((_,i)=>i);
const alt=start.map((x,i)=>i===1?x*.65:i===7?x*1.7:i===9?4.3:x);
const first=local([...start],[...initialSteps],order);
const second=local([...alt],[...initialSteps],[...order].reverse());
const fitted=first.val<=second.val?first:second;
const prediction=data.map(rows=>runCase(rows,fitted.p,rows.length,true));

function errors(caseIndex,from,to,onlyOccupied){
 let a=0,b=0,aq=0,bq=0,aqref=0,n=0,bias=0,max=0;
 const rows=data[caseIndex], fit=prediction[caseIndex];
 for(let i=from;i<to;i++){
   if(onlyOccupied&&!rows[i][3])continue;
   const x=fit[i][0]-rows[i][5], y=fit[i][1]-rows[i][6];
   a+=Math.abs(x);b+=x*x;bias+=x;max=Math.max(max,Math.abs(x));
   aq+=Math.abs(y);bq+=y*y;aqref+=rows[i][6];n++;
 }
 return {n,tempMAE:a/n,tempRMSE:Math.sqrt(b/n),tempBias:bias/n,tempMaxAE:max,coolingMAE:aq/n,coolingRMSE:Math.sqrt(bq/n),coolingMean:aqref/n};
}
const labels=["baseline","fixed_precooling","measured_pv_precooling"];
const stats=labels.map((caseName,i)=>({caseName,train:errors(i,0,split,true),test:errors(i,split,3360,true),testAll:errors(i,split,3360,false)}));
const model={modelType:"simplified setpoint-driven two-state RC surrogate",timeStepMinutes:15,trainingEndIndex:split,
  trainingPeriod:"07-06 to 08-02",testPeriod:"08-03 to 08-09",
  fittedSource:"EnergyPlus simulated data",parameters:Object.fromEntries(names.map((name,i)=>[name,fitted.p[i]])),cost:fitted.val,stats};
fs.writeFileSync("model.json",JSON.stringify(model,null,2));
fs.writeFileSync("predictions.json",JSON.stringify(prediction));
console.log(JSON.stringify(model,null,2));

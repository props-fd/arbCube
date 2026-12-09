// JSON-lines server for branching on physical CFOP goals. No learned scores here.
const cube = require('./vendor/package');
const {normalize, relabel, frameList, cat, key, identity}=require('./geometry.cjs');
const readline=require('node:readline');
const faces='URFDLB';
const names=Array.from(faces).flatMap(f=>[f,f+'2',f+"'"]);
const inverseFrames=frameList.map(f=>frameList.find(g=>key(cat(g,f))===key(identity)));
const movesByFrame=frameList.map(f=>relabel(names,f));
const undoFrame=inverseFrames.map(f=>Object.fromEntries(names.map((m,i)=>[m,names.indexOf(relabel([m],f)[0])])));
const crossFaces=frameList.map((f,i)=>faces[Math.floor(undoFrame[i]['U']/3)]);
const representative=Object.fromEntries(Array.from(faces).map(face=>[face,crossFaces.indexOf(face)]));
const squeeze = ids => {
 const stack=[];
 for(const a of ids){if(stack.length && Math.floor(stack.at(-1)/3)===Math.floor(a/3)){
  const b=stack.pop(), power=(b%3+a%3+2)%4;if(power) stack.push(3*Math.floor(a/3)+power-1);
 } else stack.push(a);}
 return stack;
};
function next(q){
 const fi=representative[q.cross];const rot=movesByFrame[fi];
 const source=q.path.map(i=>rot[i].replace("'",'prime')).join(' ');
 const original=cube.RubiksCube.FromMoves(source);
 function compiled(tokens){
   const local=tokens.map(t=>t[0]+(t.includes('2')?'2':/prime/i.test(t)?"'":''));return squeeze(normalize(local).map(t=>undoFrame[fi][t]));
 }
 const output=[];
 if(q.kind==='cross'){
  for(let pivot=0;pivot<(q.width||1);pivot++){
   const s=new cube.CrossSolver(original.clone());const e=s._getCrossEdges();
   const order=[...e.slice(pivot),...e.slice(0,pivot)];if(pivot>1)order.reverse();
   const raw=order.flatMap(edge=>s._solve({edge}).moves);
   output.push({kind:'cross',moves:compiled(raw)});
  }
 } else if(q.kind==='pair'){
   const s=new cube.F2LSolver(original.clone());const pairs=s.getAllPairs();
   for(const {edge,corner} of pairs){
    if(s.isPairSolved({edge,corner}))continue;
    const id=edge.colors().sort().join('');
    for(const setup of (q.width>1?['','D']:[''])){
     const t=original.clone();if(setup)t.move(setup);
     const ss=new cube.F2LSolver(t);const pair=ss.getAllPairs().find(p=>p.edge.colors().sort().join('')===id);
     output.push({kind:'pair',moves:compiled([...(setup?[setup]:[]),...ss._solve(pair).moves])});
    }
   }
 } else if(q.kind==='oll'||q.kind==='pll'){
  for(const setup of (q.width>1?['','D','Dprime']:[''])){
   const t=original.clone();if(setup)t.move(setup);
   const s=q.kind==='oll'?new cube.OLLSolver(t):new cube.PLLSolver(t);
   output.push({kind:q.kind,moves:compiled([...(setup?[setup]:[]),...s.solve().moves])});
  }
 }
 const seen=new Set();return output.filter(r=>{const k=r.moves.join(',');if(seen.has(k))return false;seen.add(k);return true;});
}
readline.createInterface({input:process.stdin}).on('line',line=>{
 try { console.log(JSON.stringify(JSON.parse(line).map(next))); }
 catch(e){ console.log(JSON.stringify({error:e.stack})); }
});

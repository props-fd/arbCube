const fs=require('node:fs');
const path=require('node:path');
const solver=require(path.resolve(process.argv[4]||path.join(__dirname,'../solver/vendor/package')));
const rows=fs.readFileSync(process.argv[2],'utf8').trim().split('\n').map(JSON.parse);
const out=fs.openSync(process.argv[3],'w');
for(const row of rows){
 const p=solver(row.scramble.replaceAll("'",'prime'),{partitioned:true});
 const groups=[p.cross.join(' '),...p.f2l,p.oll,p.pll];
 fs.writeSync(out,JSON.stringify({...row,groups:groups.map(s=>s.replaceAll('prime',"'"))})+'\n');
}fs.closeSync(out);

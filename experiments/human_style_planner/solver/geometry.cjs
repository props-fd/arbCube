// Permutation geometry for fixed-frame, wide/slice, and whole-cube rotations.
const faces = {R:[0,1], L:[0,-1], U:[1,1], D:[1,-1], F:[2,1], B:[2,-1]};
const tiles=[];
for(let x=-1;x<2;x++) for(let y=-1;y<2;y++) for(let z=-1;z<2;z++) {
  const p=[x,y,z];
  for(const [axis,sign] of Object.values(faces)) if(p[axis]===sign) {
    const n=[0,0,0]; n[axis]=sign; tiles.push([p,n]);
  }
}
const tileKey = ([p,n]) => [...p,...n].join(',');
const pos = new Map(tiles.map((t,i)=>[tileKey(t),i]));
const identity = tiles.map((_,i)=>i);
const cat = (p,q) => q.map(i=>p[i]);
const key = p => p.join(',');
const permCache = new Map();
function perm(input) {
  if(permCache.has(input)) return permCache.get(input);
  const m = /^([URFDLBurfdlbMESxyz])([2']?)$/.exec(input);
  if(!m) throw Error('Unsupported: '+input);
  const [_,letter,suffix]=m;
  const slice = {M:'L',E:'D',S:'F'}[letter];
  const all = {x:'R',y:'U',z:'F'}[letter];
  const [axis,sign]=faces[slice||all||letter.toUpperCase()];
  let steps = ((-sign*(suffix==="'" ? -1 : suffix==='2' ? 2 : 1))%4+4)%4;
  const spin = v => {let w=v.slice(); for(let i=0;i<steps;i++){
      const [a,b,c]=w; w = axis===0?[a,-c,b]:axis===1?[c,b,-a]:[-b,a,c];
    } return w; };
  const turn = identity.slice();
  for(let i=0;i<54;i++){
    const [p,n]=tiles[i];
    if(all || (slice ? p[axis]===0 : letter===letter.toLowerCase() ? p[axis]*sign>=0 : p[axis]===sign)){
      const j=pos.get(tileKey([spin(p),spin(n)])); turn[j]=i;
    }
  }
  permCache.set(input,turn); return turn;
}
const frameList=[identity];
const frameSet=new Set([key(identity)]);
for(const frame of frameList) for(const rotation of ['x','y','z']){
  const next=cat(frame,perm(rotation)); if(!frameSet.has(key(next))){frameSet.add(key(next));frameList.push(next);}
}
const invFrame = new Map();
for(const frame of frameList) invFrame.set(frame,key(frame));
const canonical=[[]];
const suffixes=['',"'",'2'];
for(const f of Object.keys(faces)) for(const s of suffixes) canonical.push([f+s]);
for(const [a,b] of [['R','L'],['U','D'],['F','B']]) for(const s of suffixes) for(const t of suffixes) canonical.push([a+s,b+t]);
const conversions=new Map();
for(const tokens of canonical){
  const strict=tokens.reduce((p,t)=>cat(p,perm(t)),identity);
  for(const frame of frameList) conversions.set(key(cat(strict,frame)),[tokens,frame]);
}
const cache = new Map();
function normalize(tokens){
  let frame=identity, result=[];
  for(const token of tokens){const k=invFrame.get(frame)+';'+token;
    if(!cache.has(k)) cache.set(k,conversions.get(key(cat(frame,perm(token)))));
    const found=cache.get(k); if(!found) throw Error('No equivalent for '+token);
    result.push(...found[0]); frame=found[1];
  } return result;
}
const faceByPerm = new Map(canonical.filter(a=>a.length===1).map(a=>[key(perm(a[0])),a[0]]));
function relabel(tokens, frame){
  const inv=frameList.find(f=>key(cat(f,frame))===key(identity));
  return tokens.map(t=>faceByPerm.get(key(cat(cat(inv,perm(t)),frame))));
}
module.exports={normalize, relabel, frameList, cat, key, identity};

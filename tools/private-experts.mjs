// Turns an expert list of this machine into a private list, and prints the entries for
// the route. The numbers and the key stay in the file. What it prints may be sent on.
import {existsSync,readFileSync,renameSync,writeFileSync} from 'node:fs';
import {parseArgs} from 'node:util';
import {fileURLToPath} from 'node:url';
import {flashRouted} from '../runtime/wan/flash-model.mjs';
import {routed} from '../runtime/wan/network.mjs';
import {newPrivateKey,parsePrivateList,privateListKind,privateSet,readPrivateList} from '../runtime/wan/private-experts.mjs';

const usage='node tools/private-experts.mjs LIST --model nano|flash --site NAME --owner VulkanN --card BACKEND/PCI=VulkanN [--card ...] --out PRIVATE.json\n'+
  'LIST has "model SHA256" and lines "block backend/pci experts", as from tools/expert-place.mjs. All lines belong to one owner.\n'+
  'An existing PRIVATE.json keeps its key and gets the new sets as well.';
const need=(ok,why)=>{if(!ok) throw Error(why);};

export function privateEntries(text,{model,site,owner,cards,old}) {
  const blocks={nano:routed,flash:flashRouted}[model],lines=text.split('\n').map(l=>l.trim()).filter(l=>l&&!l.startsWith('#'));
  need(blocks&&site&&/^Vulkan\d+$/.test(owner??''),usage);
  const modelSha256=/^model ([a-f0-9]{64})$/.exec(lines.find(l=>l.startsWith('model '))??'')?.[1];
  need(modelSha256,'The list names no model');
  if(old) parsePrivateList(old,model,modelSha256);
  const key=old?.key??newPrivateKey(),sets=[...(old?.sets??[])],moves=[];
  for(const line of lines.filter(l=>!/^(model|route) /.test(l))) {
    const [,block,where,ids]=/^(\d+) (\S+) (\d+(?:,\d+)*)$/.exec(line)??[],layer=blocks.indexOf(Number(block))+1,to=cards.get(where);
    need(layer>0,'The list has an invalid line or a block without experts');
    need(to&&to!==owner,'Name the card of '+where+' with --card '+where+'=VulkanN');
    const list=ids.split(',').map(Number),set=privateSet(key,modelSha256,layer,list);
    if(!sets.some(s=>privateSet(key,modelSha256,s.layer,s.ids)===set)) sets.push({layer,ids:list});
    moves.push({site,from:owner,to,layer,experts:list.length,set});
  }
  need(moves.length,'The list holds no experts');
  return {file:{kind:privateListKind,modelSha256,key,sets},moves};
}

if(process.argv[1]===fileURLToPath(import.meta.url)) {
  const {values:o,positionals}=parseArgs({allowPositionals:true,options:{model:{type:'string'},site:{type:'string'},owner:{type:'string'},
    card:{type:'string',multiple:true},out:{type:'string'},help:{type:'boolean'}}});
  if(o.help||positionals.length!==1||!o.out||!o.card) {console.log(usage);process.exit(o.help?0:1);}
  const cards=new Map(o.card.map(c=>{const [,where,id]=/^(\S+)=(Vulkan\d+)$/.exec(c)??[];need(where,usage);return [where,id];}));
  let old;
  if(existsSync(o.out)) {
    const text=readFileSync(o.out,'utf8');
    try {old=JSON.parse(text);} catch {throw Error('The existing private list is not valid JSON');}
    readPrivateList(o.out,o.model,old.modelSha256);
  }
  const {file,moves}=privateEntries(readFileSync(positionals[0],'utf8'),{...o,cards,old});
  // A new file with its own mode, then one step into place: never half a list.
  writeFileSync(o.out+'.new',JSON.stringify(file)+'\n',{flag:'wx',mode:0o600});
  renameSync(o.out+'.new',o.out);
  console.log(JSON.stringify(moves,null,2));
}

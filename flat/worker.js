// Làm phẳng giấy: mạng UVDoc (Magne và cộng sự, 2023, giấy phép MIT) chạy bằng TensorFlow.js trên máy.
// Trang chính ghép tf-core, tf-backend-wasm và tệp này thành một Worker, rồi gửi model.json vào.
// Vào: ảnh RGBA 488x712. Ra: lưới 45x31 điểm, toạ độ x rồi y trong khoảng -1..1 trên ảnh vào.
let net=null;
const bytes=s=>{const b=atob(s),d=new Uint8Array(b.length);for(let i=0;i<b.length;i++)d[i]=b.charCodeAt(i);return d};
async function load(text){
  const m=JSON.parse(text),bin=bytes(m.wasm),raw=bytes(m.weights).buffer;
  self.fetch=async()=>new Response(bin,{headers:{'content-type':'application/wasm'}});
  tf.wasm.setWasmPaths('./');await tf.setBackend('wasm');await tf.ready();
  const L=m.layers.map(({s,w,k,b})=>{const n=s[0]*s[1]*s[2]*s[3],o=s[3],q=new Int8Array(raw,w,n),f=new Float32Array(raw,k,o),v=new Float32Array(n);for(let i=0;i<n;i++)v[i]=q[i]*f[i%o];return{w:tf.tensor4d(v,s),b:tf.tensor1d(new Float32Array(raw,b,o))}});
  const conv=(x,i,stride=1,dil=1,act='relu',pad=dil*(L[i].w.shape[0]>>1))=>tf.fused.conv2d({x,filter:L[i].w,bias:L[i].b,strides:stride,pad,dilations:dil,activation:act});
  const block=(x,i,dil)=>tf.relu(tf.add(conv(conv(x,i,1,dil),i+1,1,dil,'linear'),x));
  const down=(x,i)=>tf.relu(tf.add(conv(conv(x,i+1,2),i+2,1,1,'linear'),conv(x,i,2,1,'linear')));
  const chain=(x,i,ds)=>ds.reduce((y,d,n)=>conv(y,i+n,1,d),x),mir=x=>tf.mirrorPad(x,[[0,0],[2,2],[2,2],[0,0]],'reflect');
  net=x=>{let y=conv(conv(x,0,2),1,2);y=block(y,2,1);y=block(y,4,3);y=block(y,6,3);y=down(y,8);for(const i of[11,13,15])y=block(y,i,3);y=down(y,17);for(const i of[20,22,24,26,28])y=block(y,i,3);
    y=tf.concat([conv(y,30),conv(y,31,1,2),conv(y,32,1,5),chain(y,33,[8,3,2]),chain(y,36,[12,7,4]),chain(y,39,[18,12,6])],3);y=conv(y,42);
    y=conv(mir(y),43,1,1,'linear',0);y=tf.sub(tf.relu(y),tf.mul(tf.relu(tf.neg(y)),m.alpha));return tf.transpose(conv(mir(y),44,1,1,'linear',0),[0,3,1,2])};
}
self.onmessage=async e=>{const{id,model,rgba}=e.data;try{if(model)await load(model);if(!rgba)return postMessage({id});
  const f=new Float32Array(488*712*3);for(let i=0,j=0;i<rgba.length;i+=4){f[j++]=rgba[i]/255;f[j++]=rgba[i+1]/255;f[j++]=rgba[i+2]/255}
  const o=tf.tidy(()=>net(tf.tensor4d(f,[1,712,488,3]))),d=await o.data();o.dispose();postMessage({id,grid:d},[d.buffer])}catch(x){postMessage({id,err:String(x&&x.message||x)})}};

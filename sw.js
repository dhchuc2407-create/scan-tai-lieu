// Mở được khi mất mạng: trang lấy bản mới trên mạng trước, bộ nhận chữ và làm phẳng lấy bản đã lưu trước.
const C='scan-v6',A=['./','index.html','manifest.webmanifest','icon-v2-180.png','icon-v2-192.png','icon-v2-512.png'],O=['ocr/core.js','ocr/worker.min.js','ocr/tesseract.min.js','ocr/vie.json','flat/tf-core.min.js','flat/tf-backend-wasm.min.js','flat/worker.js','flat/model.json','pdf/pdf.min.js','pdf/pdf.worker.min.js'];
const keep=(q,r)=>{if(r.ok||r.type==='opaque'){const k=r.clone();caches.open(C).then(c=>c.put(q,k))}return r};
self.addEventListener('install',e=>e.waitUntil(caches.open(C).then(c=>c.addAll(A)).then(()=>self.skipWaiting())));
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(n=>n.startsWith('scan-')&&n!==C).map(n=>caches.delete(n)))).then(()=>self.clients.claim()).then(()=>{caches.open(C).then(c=>c.addAll(O)).catch(()=>{})})));
self.addEventListener('fetch',e=>{const q=e.request;if(q.method!=='GET')return;
  if(/\/(ocr|flat|pdf)\//.test(q.url))return e.respondWith(caches.match(q).then(r=>r||fetch(q).then(r=>keep(q,r))));
  e.respondWith(fetch(q).then(r=>keep(q,r)).catch(()=>caches.match(q,{ignoreSearch:true})))});

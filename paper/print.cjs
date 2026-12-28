const {chromium} = require("playwright");
const fs=require('fs');
(async()=>{
 const browser=await chromium.launch({headless:true, ...(process.env.CHROME?{executablePath:process.env.CHROME}:{})});
 try {
 const p=await browser.newPage({viewport:{width:794,height:1123}});
 await p.setContent(fs.readFileSync(0,'utf8'));
 await p.emulateMedia({media:'print'});
 await p.evaluate(()=>document.fonts.ready);
 const gaps=await p.evaluate(()=>Array.from(document.querySelectorAll('section'),s=>{
 const content=s.querySelector('article'),footer=s.querySelector('footer');
 return Math.round(footer.getBoundingClientRect().top-content.getBoundingClientRect().bottom);
 }));
 console.log('Clearance in CSS pixels',gaps);
 if(gaps.some(n=>n<5))throw Error('Page overflow');
 if(process.env.PREVIEW) await p.locator('section').nth(+process.env.PREVIEW-1).screenshot({path:'local/preview.png'});
 await p.pdf({path:'paper/TRACE_OPT.pdf',preferCSSPageSize:true,printBackground:true,tagged:true,outline:true});
 } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1})

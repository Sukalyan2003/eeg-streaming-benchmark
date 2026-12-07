// Uses an existing Playwright installation; set paths explicitly to reproduce elsewhere.
const fs = require('fs');
const path = require('path');
const playwrightPath = process.env.EEG_PLAYWRIGHT_PATH || '/mnt/c/Avinya/repos/avinya-dashboard/node_modules/playwright';
const executablePath = process.env.EEG_CHROMIUM_PATH || '/home/suka/.cache/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-linux64/chrome-headless-shell';
const { chromium } = require(playwrightPath);
(async () => {
  const browser = await chromium.launch({headless: true, executablePath});
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:8766');
  for (let i=0;i<5;i++) await page.evaluate(i=>requestWindow(10+i),i);
  const rows=[];
  for (let repetition=0;repetition<3;repetition++) {
    for (let request=0;request<20;request++) {
      const timing=await page.evaluate(i=>requestWindow(10+i),request);
      rows.push({repetition,request,...timing});
    }
  }
  const out=path.join(__dirname,'results','revision');
  fs.writeFileSync(path.join(out,'reference_viewer_requests.json'),JSON.stringify(rows,null,2)+'\n');
  const summary={browser:browser.version(),transport:'HTTP loopback, sequential, EDF read per request',
    renderer:'headless Chromium canvas, two requestAnimationFrame callbacks after drawing',
    warmups:5,requests:rows.length,metrics:{}};
  for(const key of Object.keys(rows[0]).filter(k=>k.endsWith('_ms'))) {
    const values=rows.map(r=>r[key]).sort((a,b)=>a-b);
    summary.metrics[key]={median:values[Math.floor(values.length/2)],p95:values[Math.ceil(.95*values.length)-1],max:values[values.length-1]};
  }
  fs.writeFileSync(path.join(out,'reference_viewer_summary.json'),JSON.stringify(summary,null,2)+'\n');
  await page.screenshot({path:path.join(out,'reference_viewer.png')});
  console.log(JSON.stringify(summary));
  await browser.close();
})().catch(error=>{console.error(error);process.exit(1)});

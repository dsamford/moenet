# Build a portable, offline edition of the Markdown chapters. Requires PowerShell 7.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$paths = @('README.md','docs/00-nano.md','docs/01-evidence.md','docs/02-feasibility.md','docs/03-architecture.md','docs/04-assurance.md','docs/05-delivery.md')
$names = @('Decision','Nano on AMD + NVIDIA','Evidence','Feasibility','Architecture','Assurance','Delivery')
$intro = @'
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Moenet · CipherSwarm engineering review</title>
<style>
:root{--paper:#fffcf5;--ink:#152b32;--muted:#46616a;--line:#ccd7d4;--tone:#edf4f0;--brand:#006961;--accent:#85450d;--cover:#102e34;--white:#f5f8ea;--mint:#91e2c1}
@media(prefers-color-scheme:dark){:root{--paper:#112126;--ink:#ecf4f2;--muted:#b4c7c7;--line:#345058;--tone:#1b3337;--brand:#8ce5c3;--accent:#ffc688;--cover:#0b191e}}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:17px/1.59 'Segoe UI',system-ui,sans-serif;overflow-wrap:anywhere}
a{color:var(--brand);text-underline-offset:.18em}
a:hover{color:var(--accent)}
header{background:var(--cover);color:var(--white)}
.wrap,article{width:min(1050px,90%);margin:auto}
header .wrap{padding:56px 0 50px;display:grid;grid-template-columns:3fr 1fr;align-items:center;gap:32px}
header svg{max-width:100%;width:215px;color:var(--mint);justify-self:end}
.kicker,aside,b.num{letter-spacing:.13em;text-transform:uppercase;font:600 .78rem/1.4 'Consolas',monospace;letter-spacing:.1em}
.kicker{color:var(--mint)}
.display,h1,h2{font-family:Georgia,serif;font-weight:400;letter-spacing:-.03em;line-height:1.12;text-wrap:balance}
.display{font-size:clamp(40px,5.2vw,72px);margin:.35em 0}
header p{font-size:1.1rem;max-width:59ch;margin:0;color:var(--white)}
nav{position:sticky;top:0;background:var(--paper);border-bottom:1px solid var(--line);z-index:2}
nav div{display:flex;gap:8px 20px;flex-wrap:wrap;padding:14px 0}
nav a{font-weight:600;font-size:14px;text-decoration:none}
.num,aside{color:var(--accent)}
article{padding:56px 0 30px;scroll-margin-top:70px}
article+article{border-top:2px solid var(--brand)}
h1{font-size:clamp(32px,4.5vw,58px);margin:12px 0 22px}
h2{font-size:clamp(25px,3vw,35px);margin:1.6em 0 .6em;scroll-margin-top:72px}
article p,li{max-width:83ch}
article:first-child>p:nth-of-type(1),article:not(:first-child) h1+p{font-size:14px;color:var(--muted)}
article:first-child>p:nth-of-type(2){font:400 clamp(21px,2.5vw,27px)/1.5 Georgia,serif;letter-spacing:-.012em;max-width:69ch}
li{margin:.65em 0;padding-left:.26em}
ul,ol{padding-left:1.35em}
li::marker{color:var(--brand);font-weight:700}
pre{padding:1.3em;background:var(--tone);border-left:3px solid var(--brand);white-space:pre-wrap;font-size:14px}
.scroll{overflow-x:auto;margin:20px 0 28px}
table{border-collapse:collapse;width:100%;font-size:15px;line-height:1.5;font-variant-numeric:tabular-nums}
td,th{vertical-align:top;border-bottom:1px solid var(--line);padding:13px 14px;text-align:left;min-width:116px}
th{background:var(--tone);color:var(--brand);font-size:14px;border-top:1px solid var(--brand)}
td:first-child{font-weight:600;min-width:150px}
tbody tr:hover{background:var(--tone)}
.flow{display:grid;grid-template-columns:1fr 1fr 2fr;gap:10px;align-items:stretch;background:var(--tone);padding:22px;margin:25px 0}
.flow>div{display:flex;align-items:center;padding:.7em .85em;background:var(--paper);font-size:15px;border-left:3px solid var(--brand)}
.flow>.label{font-weight:600;background:none;border:none;color:var(--muted)}
.flow>div:last-child,.flow>.lab{border-color:var(--accent)}
.flow small{display:block;color:var(--muted);line-height:1.4}
.flow p{margin:0}
.flow strong{color:var(--brand)}
footer{padding:2em 0;border-top:1px solid var(--line);font-size:14px}
@media(max-width:760px){header .wrap{grid-template-columns:1fr;padding:34px 0}header svg{display:none}nav{position:static}article{padding-top:32px}nav div{gap:8px 12px}.flow{grid-template-columns:1fr}.flow>.label{display:none}.flow>div:nth-child(3n+1){margin-top:12px;border-top:1px solid var(--line)}body{font-size:16px}td,th{padding:9px}table{min-width:600px}}
@media print{@page{margin:16mm}body{--paper:white;--ink:#14272a;--brand:#035356;--line:#bcc8c4;--tone:#eff3f2;--muted:#425156;--accent:#74420b;font-size:10pt}header,.wrap,article{width:100%;background:transparent;color:var(--ink)}nav,header svg,footer{display:none}header p,.kicker{color:var(--ink)}header .wrap{display:block;padding:0}article{padding:1em 0}article+article{break-before:page}h1{font-size:25pt}h2{font-size:18pt}h1,h2,th{break-after:avoid}.display{font-size:32pt}.scroll{overflow:visible}table{min-width:0;font-size:9pt}td,th,td:first-child{padding:5px;min-width:0}tr,.flow{break-inside:avoid}thead{display:table-header-group}a{text-decoration:none}p,li{orphans:3;widows:3}}
</style>
</head>
<body id="top"><header><div class="wrap">
<div><div class="kicker">Moenet &nbsp; / &nbsp; Research and engineering &nbsp; / &nbsp; 27 Dec 2026</div>
<div class="display">Where should inference run?</div>
<p>CipherSwarm with Mistral 5 Nano across AMD and NVIDIA GPUs. A design for private requests, volunteer capacity and regional inference.</p></div>
<svg viewBox="0 0 220 180" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.6">
<path d="M22 90L80 22M22 90L80 90M22 90L80 158M80 22L140 56M80 90L140 56M80 90L140 124M80 158L140 124M140 56L198 90M140 124L198 90" opacity=".47"/>
<path d="M22 90L80 90L140 56L198 90" stroke-width="3.5"/>
<g fill="var(--cover)"><circle cx="22" cy="90" r="11"/><circle cx="80" cy="22" r="9"/><circle cx="80" cy="90" r="13"/><circle cx="80" cy="158" r="9"/><circle cx="140" cy="56" r="13"/><circle cx="140" cy="124" r="10"/><circle cx="198" cy="90" r="11"/></g><g fill="currentColor"><circle cx="80" cy="90" r="6"/><circle cx="140" cy="56" r="6"/></g></svg>
</div></header>
'@
$map = @'
<div class="flow" role="group" aria-label="Authorized execution paths">
<div class="label">Client policy</div><div class="label">Connection</div><div class="label">Where the model runs</div>
<div><strong>Local only</strong></div><div>Offline</div><div><p>Tier 0 · User's device<small>All model state stays local after prefetch.</small></p></div>
<div><strong>Named or confidential</strong></div><div>Sealed session →</div><div><p>Tier 1 · Approved regional replica<small>Keep KV, routing and sampling inside. Verify CPU and GPU evidence for confidential sessions.</small></p></div>
<div><strong>Public work</strong></div><div>Leased item →</div><div><p>Tier 2 · Volunteer replicas<small>Public batch or approved public stages only.</small></p></div>
<div class="lab">Research only</div><div class="lab">Tier 0 or 1 spine ⇄</div><div><p>Tier 2 · Projection workers<small>Encrypted jobs on public fixtures. Two round trips per remote layer.</small></p></div>
</div>
'@
$nav = '<nav aria-label="Chapters"><div class="wrap">'
$body = ''
for ($i = 0; $i -lt $paths.Count; $i++) {
    $nav += '<a href="#part'+$i+'"><b class="num">0'+$i+'</b> '+$names[$i]+'</a>'
    $chapter = (ConvertFrom-Markdown -LiteralPath (Join-Path $root $paths[$i])).Html
    $chapter = $chapter -replace '(?s)<pre class="mermaid">.*?</pre>', $map
    $chapter = $chapter -replace '<table>', '<div class="scroll"><table>' -replace '</table>', '</table></div>'
    $chapter = $chapter -replace 'href="\.\./tools/', 'href="tools/'
    for ($j = 0; $j -lt $paths.Count; $j++) {
        $fileName = Split-Path -Leaf $paths[$j]
        $chapter = $chapter.Replace('href="'+$paths[$j]+'"','href="#part'+$j+'"').Replace('href="'+$fileName+'"','href="#part'+$j+'"').Replace('href="../'+$fileName+'"','href="#part'+$j+'"')
    }
    $body += '<article id="part'+$i+'"><aside>0'+$i+' &nbsp; / &nbsp; '+$names[$i]+'</aside>'+$chapter+'</article>'
}
$html = $intro + $nav + '</div></nav><main>' + $body + '</main><footer><div class="wrap"><a href="#top">Back to top</a> &nbsp; · &nbsp; Moenet engineering review &nbsp; · &nbsp; 27 December 2026</div></footer></body></html>'
Set-Content -LiteralPath (Join-Path $root 'Moenet-review.html') -Value $html -Encoding utf8

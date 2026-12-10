$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$dataDir = Join-Path $repo 'runs/symbolic_v2'
$rows = Get-ChildItem -LiteralPath $dataDir -Filter 'val_*.json' | ForEach-Object { Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json }
$policies = @('deadline_residual_v2','predictive','qos_current','linear_q','ns_crpo')
$labels = @('Symbolic V2','Predictive','QoS Current','Linear Q','Compact NS-CRPO')
$colors = @([System.Drawing.Color]::FromArgb(43,140,190),[System.Drawing.Color]::FromArgb(123,204,196),[System.Drawing.Color]::FromArgb(65,171,93),[System.Drawing.Color]::FromArgb(253,174,107),[System.Drawing.Color]::FromArgb(215,48,31))
$bitmap = [System.Drawing.Bitmap]::new(1450,800)
$g = [System.Drawing.Graphics]::FromImage($bitmap)
$g.Clear([System.Drawing.Color]::White)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
$titleFont = [System.Drawing.Font]::new('Arial',20,[System.Drawing.FontStyle]::Bold)
$headFont = [System.Drawing.Font]::new('Arial',16,[System.Drawing.FontStyle]::Bold)
$font = [System.Drawing.Font]::new('Arial',11)
$brush = [System.Drawing.SolidBrush]::new([System.Drawing.Color]::FromArgb(24,33,43))
$muted = [System.Drawing.SolidBrush]::new([System.Drawing.Color]::FromArgb(83,96,107))
$gridPen = [System.Drawing.Pen]::new([System.Drawing.Color]::FromArgb(228,232,235),1)
$axisPen = [System.Drawing.Pen]::new([System.Drawing.Color]::FromArgb(91,101,112),2)
$g.DrawString('Validation deadline compliance by policy',$titleFont,$brush,44,20)
$panels = @(@{X=55; X1=700; Metric='ctrl_on_time'; Title='Control on-time'},@{X=750; X1=1395; Metric='rt_on_time'; Title='Realtime on-time'})
foreach ($panel in $panels) {
    $x0=$panel.X; $x1=$panel.X1; $top=150; $bottom=630
    $g.DrawString($panel.Title,$headFont,$brush,$x0+12,96)
    $g.DrawLine($axisPen,$x0+70,$top,$x0+70,$bottom); $g.DrawLine($axisPen,$x0+70,$bottom,$x1,$bottom)
    foreach ($tick in @(0,25,50,75,100)) {
        $y=$bottom-($bottom-$top)*$tick/100
        $g.DrawLine($gridPen,$x0+70,$y,$x1,$y); $g.DrawString([string]$tick,$font,$muted,$x0+24,$y-9)
    }
    $groupWidth=($x1-($x0+85))/2; $barWidth=($groupWidth-20)/6
    for ($si=0;$si -lt 2;$si++) {
        $scenario=@('val_002','val_004')[$si]; $scenarioLabel=@('Burst','Overload')[$si]
        $groupX=$x0+90+$si*$groupWidth
        for ($pi=0;$pi -lt $policies.Count;$pi++) {
            $row=$rows | Where-Object { $_.id -eq $scenario -and $_.policy -eq $policies[$pi] } | Select-Object -First 1
            $value=[double]$row.metrics.($panel.Metric)*100
            $bx=$groupX+$pi*$barWidth+2; $by=$bottom-$value*($bottom-$top)/100
            $barBrush=[System.Drawing.SolidBrush]::new($colors[$pi])
            $g.FillRectangle($barBrush,$bx,$by,$barWidth-5,$bottom-$by); $barBrush.Dispose()
            if ($value -lt 40 -or $value -gt 90) { $g.DrawString(([Math]::Round($value)).ToString(),$font,$brush,$bx,$by-18) }
        }
        $g.DrawString($scenarioLabel,$font,$brush,$groupX+$groupWidth/2-25,$bottom+12)
    }
}
for ($i=0;$i -lt $labels.Count;$i++) {
    $x=45+$i*275; $legendBrush=[System.Drawing.SolidBrush]::new($colors[$i])
    $g.FillRectangle($legendBrush,$x,730,20,20); $legendBrush.Dispose()
    $g.DrawString($labels[$i],$font,$brush,$x+28,730)
}
$outDir=Join-Path $dataDir 'figures'; [void](New-Item -ItemType Directory -Path $outDir -Force)
$outPath=Join-Path $outDir 'validation_burst_overload_compliance.png'
$bitmap.Save($outPath,[System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bitmap.Dispose(); $titleFont.Dispose(); $headFont.Dispose(); $font.Dispose(); $brush.Dispose(); $muted.Dispose(); $gridPen.Dispose(); $axisPen.Dispose()
Write-Output $outPath

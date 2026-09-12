$ErrorActionPreference = 'Stop'

$inputPath = 'C:\Users\linlu\Downloads\model_architecture.pptx'
$outputPath = 'C:\Users\linlu\Downloads\model_architecture_EPIC_Fuse_revised_v6.pptx'

$app = New-Object -ComObject PowerPoint.Application
$pres = $app.Presentations.Open($inputPath, $false, $false, $true)
$slide = $pres.Slides.Item(1)
$pt = 72

function Add-Text {
    param($slide, [string]$text, [double]$x, [double]$y, [double]$w, [double]$h, [double]$size = 10, [bool]$bold = $false, [string]$font = 'Cambria', [int]$color = 0x243746, [int]$align = 2)
    $shape = $slide.Shapes.AddTextbox(1, $x * $pt, $y * $pt, $w * $pt, $h * $pt)
    $shape.TextFrame2.MarginLeft = 0
    $shape.TextFrame2.MarginRight = 0
    $shape.TextFrame2.MarginTop = 0
    $shape.TextFrame2.MarginBottom = 0
    $shape.TextFrame2.VerticalAnchor = 3
    $shape.TextFrame2.TextRange.Text = $text
    $shape.TextFrame2.TextRange.Font.Name = $font
    $shape.TextFrame2.TextRange.Font.Size = $size
    $shape.TextFrame2.TextRange.Font.Bold = [int]$bold
    $shape.TextFrame2.TextRange.Font.Fill.ForeColor.RGB = $color
    $shape.TextFrame2.TextRange.ParagraphFormat.Alignment = $align
    return $shape
}

function Add-Box {
    param($slide, [double]$x, [double]$y, [double]$w, [double]$h, [int]$fill = 0xFFFFFF, [int]$line = 0x6B7D8A, [double]$weight = 1.2, [bool]$rounded = $true, [bool]$dashed = $false)
    $type = if ($rounded) { 5 } else { 1 }
    $shape = $slide.Shapes.AddShape($type, $x * $pt, $y * $pt, $w * $pt, $h * $pt)
    $shape.Fill.ForeColor.RGB = $fill
    $shape.Line.ForeColor.RGB = $line
    $shape.Line.Weight = $weight
    $shape.Line.DashStyle = if ($dashed) { 4 } else { 1 }
    return $shape
}

function Add-Line {
    param($slide, [double]$x1, [double]$y1, [double]$x2, [double]$y2, [bool]$arrow = $false, [int]$color = 0x4C6270, [double]$weight = 1.25)
    $line = $slide.Shapes.AddLine($x1 * $pt, $y1 * $pt, $x2 * $pt, $y2 * $pt)
    $line.Line.ForeColor.RGB = $color
    $line.Line.Weight = $weight
    if ($arrow) { $line.Line.EndArrowheadStyle = 3 }
    return $line
}

function Add-OrthogonalArrow {
    param($slide, [double[][]]$points, [int]$color = 0x4C6270, [double]$weight = 1.25)
    for ($i = 0; $i -lt $points.Count - 1; $i++) {
        Add-Line $slide $points[$i][0] $points[$i][1] $points[$i + 1][0] $points[$i + 1][1] ($i -eq $points.Count - 2) $color $weight | Out-Null
    }
}

function Add-Tokens {
    param($slide, [double]$x, [double]$y, [int[]]$colors, [double]$cell = 0.12, [double]$gap = 0.01)
    for ($i = 0; $i -lt $colors.Count; $i++) {
        $cellShape = $slide.Shapes.AddShape(1, ($x + $i * ($cell + $gap)) * $pt, $y * $pt, $cell * $pt, 0.22 * $pt)
        $cellShape.Fill.ForeColor.RGB = $colors[$i]
        $cellShape.Line.ForeColor.RGB = 0x71818C
        $cellShape.Line.Weight = 0.45
    }
}

function Replace-ShapeText {
    param($shape)
    if ($shape.Type -eq 6) {
        for ($j = 1; $j -le $shape.GroupItems.Count; $j++) { Replace-ShapeText $shape.GroupItems.Item($j) }
        return
    }
    try {
        $value = $shape.TextFrame2.TextRange.Text
        if ($value -like '*Bi-SSM*') { $shape.TextFrame2.TextRange.Text = $value.Replace('Bi-SSM', 'Bi-gated') }
    } catch {}
}

$delete = @()
for ($i = 1; $i -le $slide.Shapes.Count; $i++) {
    $shape = $slide.Shapes.Item($i)
    if ($shape.Left / $pt -ge 8.25) { $delete += $i }
}
for ($i = $delete.Count - 1; $i -ge 0; $i--) { $slide.Shapes.Item($delete[$i]).Delete() }
for ($i = 1; $i -le $slide.Shapes.Count; $i++) { Replace-ShapeText $slide.Shapes.Item($i) }

Add-Text $slide 'e_{uv}=(u,v), qhat_{uv} in R^8' 5.74 3.90 2.22 0.15 6.0 $false 'Cambria Math' 0x243746 2 | Out-Null

Add-Box $slide 8.42 0.32 4.45 6.86 0xFFFFFF 0x6A7E8D 1.25 $true $true | Out-Null
Add-Text $slide 'Edge-centric interaction and controlled fusion' 8.67 0.50 3.95 0.30 10.5 $true 'Cambria' 0x243746 1 | Out-Null

Add-Box $slide 8.68 0.92 3.92 1.02 0xF7FAFC 0xB8C5CE 0.8 $false $false | Out-Null
Add-Text $slide '9-token pair context' 8.83 1.03 1.65 0.18 8.2 $true 'Cambria' 0x243746 1 | Out-Null
Add-Text $slide 'T_{uv}^{(0)} = [a_u, a_v, s_u, s_v, c_{uv}^a, c_{uv}^s, c_{uv}^{\Delta}, c_{uv}^{\mu}, c_{uv}^q]' 8.83 1.31 3.55 0.22 7.5 $false 'Cambria Math' 0x243746 1 | Out-Null
Add-Tokens $slide 8.86 1.63 @(0xB8D8EA,0xB8D8EA,0xE6D39B,0xE6D39B,0xB8D8EA,0xE6D39B,0xC7B7D9,0xC7B7D9,0xAEBBC5) 0.17 0.018

Add-Box $slide 8.68 2.16 1.83 1.13 0xE7F1E2 0xA2B59D 0.8 $true $false | Out-Null
Add-Text $slide '2x state-attention' 8.82 2.31 1.55 0.20 8.0 $true 'Cambria' 0x243746 1 | Out-Null
Add-Tokens $slide 8.88 2.65 @(0xB6D2B2,0xB6D2B2,0xB6D2B2,0xD6E4D2) 0.19 0.03
Add-Text $slide 'LN -> DWConv -> bi-gated scan + MHA' 8.82 2.88 1.55 0.15 5.4 $false 'Cambria' 0x243746 1 | Out-Null
Add-Text $slide 'LN -> FFN + residual' 8.82 3.06 1.55 0.15 5.4 $false 'Cambria' 0x243746 1 | Out-Null

Add-Box $slide 10.77 2.16 1.83 1.13 0xE7F1E2 0xA2B59D 0.8 $true $false | Out-Null
Add-Text $slide '5-token auxiliary path' 10.92 2.31 1.55 0.20 7.2 $true 'Cambria' 0x243746 1 | Out-Null
Add-Tokens $slide 10.94 2.65 @(0xE6D39B,0xE6D39B,0xC7B7D9,0xC7B7D9,0xAEBBC5) 0.19 0.03
Add-Text $slide 'U_{uv}=[r_u,r_v,|r_u-r_v|]' 10.92 2.88 1.55 0.14 5.2 $false 'Cambria Math' 0x243746 1 | Out-Null
Add-Text $slide '[r_u \odot r_v, \phi_q(\hat{q})]' 10.92 3.03 1.55 0.14 5.2 $false 'Cambria Math' 0x243746 1 | Out-Null
Add-Text $slide 'MHA -> c_{uv}^{attn} -> ell_{uv}^{attn}' 10.92 3.18 1.55 0.14 5.0 $false 'Cambria Math' 0x243746 1 | Out-Null

Add-Box $slide 8.68 3.56 3.92 0.50 0xF7FAFC 0xB8C5CE 0.8 $true $false | Out-Null
Add-Text $slide 'Pool -> c_{uv}^{pair}' 8.83 3.70 3.55 0.18 8.2 $false 'Cambria Math' 0x243746 2 | Out-Null

Add-Box $slide 8.68 4.18 1.32 0.90 0xF9D486 0xC8A74B 0.9 $true $false | Out-Null
Add-Text $slide 'Base fusion' 8.79 4.29 1.10 0.16 6.5 $true 'Cambria' 0x243746 2 | Out-Null
Add-Text $slide 'p^a -> ell^a' 8.79 4.50 1.10 0.13 5.5 $false 'Cambria Math' 0x243746 2 | Out-Null
Add-Text $slide 'p^s -> ell^s' 8.79 4.65 1.10 0.13 5.5 $false 'Cambria Math' 0x243746 2 | Out-Null
Add-Text $slide 'g^0 -> b -> ell^base' 8.79 4.80 1.10 0.13 5.1 $false 'Cambria Math' 0x243746 2 | Out-Null

Add-Box $slide 10.14 4.18 1.32 0.90 0xC9E4BF 0x8BAF7F 0.9 $true $false | Out-Null
Add-Text $slide '3 experts' 10.25 4.29 1.10 0.16 7.4 $true 'Cambria' 0x243746 2 | Out-Null
Add-Text $slide 'ell^attn + ell^pair' 10.25 4.50 1.10 0.13 5.0 $false 'Cambria Math' 0x243746 2 | Out-Null
Add-Text $slide '+ ell^res -> /3' 10.25 4.65 1.10 0.13 5.0 $false 'Cambria Math' 0x243746 2 | Out-Null
Add-Text $slide 'ell^expert' 10.25 4.80 1.10 0.13 5.3 $false 'Cambria Math' 0x243746 2 | Out-Null

Add-Box $slide 11.60 4.18 1.00 0.90 0xF4E2B6 0xC8A74B 0.9 $true $false | Out-Null
Add-Text $slide 'Gate' 11.71 4.29 0.78 0.16 8.0 $true 'Cambria' 0x243746 2 | Out-Null
Add-Text $slide 'alpha = sigma(' 11.68 4.51 0.84 0.13 5.0 $false 'Cambria Math' 0x243746 2 | Out-Null
Add-Text $slide 'phi_alpha)' 11.68 4.66 0.84 0.13 5.0 $false 'Cambria Math' 0x243746 2 | Out-Null
Add-Text $slide '(c^a,c^s,c^pair,b)' 11.65 4.81 0.90 0.13 4.4 $false 'Cambria Math' 0x243746 2 | Out-Null

Add-Box $slide 8.68 5.25 3.92 0.78 0xFFF8E9 0xC8A74B 0.95 $true $false | Out-Null
Add-Text $slide 'Controlled fusion' 8.84 5.37 1.50 0.18 8.0 $true 'Cambria' 0x243746 1 | Out-Null
Add-Text $slide 'ell_{uv} = (1-alpha_{uv}) ell_{uv}^{base} + alpha_{uv} ell_{uv}^{expert}' 8.84 5.63 3.55 0.21 7.2 $false 'Cambria Math' 0x243746 2 | Out-Null

Add-Box $slide 8.68 6.10 3.92 0.40 0xFFF8E9 0xC8A74B 0.8 $true $false | Out-Null
Add-Text $slide 'Training: L = 1/3 [BCE(ell^a,y) + BCE(ell^s,y) + BCE(ell,y)]' 8.83 6.23 3.55 0.14 6.5 $false 'Cambria Math' 0x243746 2 | Out-Null

Add-Box $slide 8.68 6.61 3.92 0.40 0xF7FAFC 0xB8C5CE 0.8 $true $false | Out-Null
Add-Text $slide 'Symmetry-aware inference: ell_sym = 1/2 [ell_uv + ell_vu] -> p_sym' 8.83 6.74 3.55 0.14 6.5 $false 'Cambria Math' 0x243746 2 | Out-Null

Add-OrthogonalArrow $slide @(@(8.25,3.75),@(8.38,3.75),@(8.38,1.45),@(8.68,1.45)) 0x243746 1.5
Add-OrthogonalArrow $slide @(@(10.64,1.94),@(10.64,2.04),@(9.60,2.04),@(9.60,2.16)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(10.64,2.04),@(11.69,2.04),@(11.69,2.16)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(9.60,3.29),@(9.60,3.56)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(11.69,3.29),@(12.72,3.29),@(12.72,4.10),@(10.58,4.10),@(10.58,4.28)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(8.25,3.96),@(8.36,3.96),@(8.36,4.63),@(8.68,4.63)) 0x243746 1.5
Add-OrthogonalArrow $slide @(@(10.00,4.63),@(10.14,4.63)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(11.46,4.63),@(11.60,4.63)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(10.64,4.06),@(10.64,4.18)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(12.72,4.12),@(10.80,4.12),@(10.80,4.18)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(12.10,5.08),@(12.10,5.25)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(10.80,5.08),@(10.80,5.25)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(9.34,5.08),@(9.34,5.25)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(10.64,6.03),@(10.64,6.10)) 0x4C6270 1.2
Add-OrthogonalArrow $slide @(@(10.64,6.50),@(10.64,6.61)) 0x4C6270 1.2

$pres.SaveAs($outputPath, 24)
$pres.Close()
$app.Quit()
Get-Item $outputPath | Select-Object FullName,Length,LastWriteTime

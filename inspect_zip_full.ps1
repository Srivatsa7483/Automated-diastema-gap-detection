Add-Type -AssemblyName System.IO.Compression.FileSystem
$zipPath = 'C:\Users\sanyu\Downloads\Benchmarking Dataset.zip'
$zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
$entries = $zip.Entries | Where-Object { $_.FullName -notlike '*/' }

$viewTypes = @{}
$extensions = @{}
$total = 0

foreach ($e in $entries) {
    $name = [System.IO.Path]::GetFileName($e.FullName)
    $ext = [System.IO.Path]::GetExtension($name).ToLower()
    if ($ext -ne '') { 
        $extensions[$ext] = ($extensions[$ext] + 1)
        $total++
    }
    if ($name -match 'frontalView') { $viewTypes['frontalView'] = ($viewTypes['frontalView'] + 1) }
    elseif ($name -match 'leftLateralView') { $viewTypes['leftLateralView'] = ($viewTypes['leftLateralView'] + 1) }
    elseif ($name -match 'rightLateralView') { $viewTypes['rightLateralView'] = ($viewTypes['rightLateralView'] + 1) }
    elseif ($name -match 'mandibularView') { $viewTypes['mandibularView'] = ($viewTypes['mandibularView'] + 1) }
    elseif ($name -match 'maxillaryView') { $viewTypes['maxillaryView'] = ($viewTypes['maxillaryView'] + 1) }
}

Write-Host "Total non-directory entries: $total"
Write-Host "File extensions:"
$extensions.GetEnumerator() | Sort-Object Name | ForEach-Object { Write-Host ("  " + $_.Key + ": " + $_.Value) }
Write-Host "View types (from filenames):"
$viewTypes.GetEnumerator() | Sort-Object Name | ForEach-Object { Write-Host ("  " + $_.Key + ": " + $_.Value) }
$zip.Dispose()

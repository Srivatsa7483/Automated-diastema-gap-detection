Add-Type -AssemblyName System.IO.Compression.FileSystem
$zipPath = 'C:\Users\sanyu\Downloads\Benchmarking Dataset.zip'
$zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)

# Count frontal images only
$frontalEntries = $zip.Entries | Where-Object { $_.FullName -like '*frontalView*.jpg' }
Write-Host ("Total frontalView JPGs: " + ($frontalEntries | Measure-Object).Count)

# Show first 5 frontal entries
$frontalEntries | Select-Object -First 5 | ForEach-Object { Write-Host ("  " + $_.FullName + " (" + $_.Length + " bytes)") }

# Show COCO JSON key
$jsonEntry = $zip.Entries | Where-Object { $_.FullName -like '*/test.json' } | Select-Object -First 1
if ($jsonEntry) {
    $stream = $jsonEntry.Open()
    $reader = New-Object System.IO.StreamReader($stream)
    $content = $reader.ReadToEnd()
    $reader.Dispose()
    $stream.Dispose()
    # Show first 500 chars of JSON
    Write-Host "COCO JSON (first 800 chars):"
    Write-Host $content.Substring(0, [Math]::Min(800, $content.Length))
}

$zip.Dispose()

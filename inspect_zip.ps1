Add-Type -AssemblyName System.IO.Compression.FileSystem
$zipPath = 'C:\Users\sanyu\Downloads\Benchmarking Dataset.zip'
$zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
$entries = $zip.Entries
Write-Host ("Total entries: " + $entries.Count)
$entries | Select-Object -First 40 | ForEach-Object { Write-Host $_.FullName }
$zip.Dispose()

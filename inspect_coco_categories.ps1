Add-Type -AssemblyName System.IO.Compression.FileSystem
$zipPath = 'C:\Users\sanyu\Downloads\Benchmarking Dataset.zip'
$zip = [System.IO.Compression.ZipFile]::OpenRead($zipPath)

$jsonEntry = $zip.Entries | Where-Object { $_.FullName -like '*/test.json' } | Select-Object -First 1
$stream = $jsonEntry.Open()
$reader = New-Object System.IO.StreamReader($stream)
$content = $reader.ReadToEnd()
$reader.Dispose(); $stream.Dispose()

# Parse JSON
$json = $content | ConvertFrom-Json

# Categories
Write-Host "=== CATEGORIES ==="
$json.categories | ForEach-Object { Write-Host ("  id=" + $_.id + " name=" + $_.name) }

# Images count
Write-Host ("=== TOTAL IMAGES IN COCO JSON: " + $json.images.Count + " ===")
Write-Host "First 3 images:"
$json.images | Select-Object -First 3 | ForEach-Object { Write-Host ("  id=" + $_.id + " file=" + $_.file_name + " w=" + $_.width + " h=" + $_.height) }

# Annotations count
Write-Host ("=== TOTAL ANNOTATIONS: " + $json.annotations.Count + " ===")
Write-Host "Category distribution:"
$catCounts = @{}
$json.annotations | ForEach-Object { $catCounts[$_.category_id] = $catCounts[$_.category_id] + 1 }
$catCounts.GetEnumerator() | ForEach-Object { Write-Host ("  category_id=" + $_.Key + ": " + $_.Value + " annotations") }

$zip.Dispose()

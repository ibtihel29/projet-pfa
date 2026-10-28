Get-ChildItem -Directory | ForEach-Object {
    $size = (Get-ChildItem $_.FullName -Recurse -File -ErrorAction SilentlyContinue |
        Measure-Object -Property Length -Sum).Sum
    [PSCustomObject]@{
        Dossier = $_.Name
        TailleGB = [math]::Round($size / 1GB, 2)
    }
} | Format-Table -AutoSize
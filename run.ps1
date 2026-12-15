Set-Location $PSScriptRoot
$env:TEMP=$env:TMP="$PWD\.cache"
$py='.\.cpu\Scripts\python.exe'
& $py -m unittest discover -s tests
if ($LASTEXITCODE) {throw 'Tests failed'}
& $py src/inventory.py
if ($LASTEXITCODE) {throw 'Inventory failed'}
& $py src/pilot.py
if ($LASTEXITCODE) {throw 'Pilot failed'}

& $py src/alignment.py
if ($LASTEXITCODE) {throw 'Alignment failed'}

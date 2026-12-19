# Synthesise test utterances with the Windows voices: make_speech.ps1 <lines.txt> <outdir>
# Each input line is "name|text to speak". Output is 16 kHz mono WAV.
param([string]$Lines, [string]$OutDir)
Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force $OutDir | Out-Null
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')
$i = 0
foreach ($line in Get-Content $Lines) {
    if (-not $line.Contains('|')) { continue }
    $name, $text = $line.Split('|', 2)
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $s.SelectVoice(@('Microsoft Zira Desktop', 'Microsoft David Desktop')[$i % 2]); $i++
    $s.SetOutputToWaveFile((Join-Path $OutDir "$name.wav"), $fmt)
    $s.Speak($text)
    $s.Dispose()
}

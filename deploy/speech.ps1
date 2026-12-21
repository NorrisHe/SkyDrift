param(
    [Parameter(Mandatory)][string]$Command,
    [Parameter(Mandatory)][string]$OutputPath
)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech

$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
    16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono
)
$synthesizer = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $stream = [System.IO.File]::Create($OutputPath)
    $synthesizer.SetOutputToAudioStream($stream, $format)
    $synthesizer.Speak($Command)
} finally {
    $synthesizer.Dispose()
    if ($stream) { $stream.Dispose() }
}
Get-Item -LiteralPath $OutputPath

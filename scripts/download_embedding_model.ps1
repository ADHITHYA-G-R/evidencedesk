<#
.SYNOPSIS
    Downloads a supported local ONNX embedding model for EvidenceDesk.

.DESCRIPTION
    Fetches the ONNX export, WordPiece vocabulary and pooling/tokenizer configs from a
    pinned Hugging Face commit and verifies the SHA-256 of model.onnx before use.
    Only models whose tokenizer (BERT WordPiece vocab.txt), pooling (mean or CLS) and
    architecture (no extra Dense layer) match EvidenceDesk's local ONNX provider are
    offered here.

.EXAMPLE
    .\scripts\download_embedding_model.ps1 -Model bge-small-en-v1.5
    .\scripts\download_embedding_model.ps1 -Model all-MiniLM-L6-v2 -Destination D:\models
#>
param(
    [ValidateSet("bge-small-en-v1.5", "all-MiniLM-L6-v2")]
    [string]$Model = "bge-small-en-v1.5",
    [string]$Destination = (Join-Path (Split-Path $PSScriptRoot -Parent) "models")
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$catalog = @{
    "bge-small-en-v1.5" = @{
        Repo   = "BAAI/bge-small-en-v1.5"
        Commit = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
        Sha256 = "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"
    }
    "all-MiniLM-L6-v2"  = @{
        Repo   = "sentence-transformers/all-MiniLM-L6-v2"
        Commit = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        Sha256 = "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
    }
}

$entry = $catalog[$Model]
$target = Join-Path $Destination $Model
New-Item -ItemType Directory -Force -Path (Join-Path $target "1_Pooling") | Out-Null

$files = [ordered]@{
    "onnx/model.onnx"           = "model.onnx"
    "vocab.txt"                 = "vocab.txt"
    "config.json"               = "config.json"
    "tokenizer_config.json"     = "tokenizer_config.json"
    "special_tokens_map.json"   = "special_tokens_map.json"
    "sentence_bert_config.json" = "sentence_bert_config.json"
    "1_Pooling/config.json"     = "1_Pooling/config.json"
}

foreach ($source in $files.Keys) {
    $out = Join-Path $target $files[$source]
    $url = "https://huggingface.co/$($entry.Repo)/resolve/$($entry.Commit)/$source"
    Write-Host "Downloading $source"
    Invoke-WebRequest -Uri $url -OutFile $out -UseBasicParsing
}

$actual = (Get-FileHash (Join-Path $target "model.onnx") -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $entry.Sha256) {
    Remove-Item (Join-Path $target "model.onnx") -Force
    throw "model.onnx checksum mismatch (expected $($entry.Sha256), got $actual). The file was removed."
}

Write-Host ""
Write-Host "Verified $Model at $target"
Write-Host "Add to the project .env:"
Write-Host "  EMBEDDING_PROVIDER=onnx_local"
Write-Host "  ONNX_EMBEDDING_MODEL_DIR=$target"
Write-Host "  EMBEDDING_MODEL=$Model"

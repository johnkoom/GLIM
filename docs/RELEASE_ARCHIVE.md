# GLIM large research archive

Search tags: #GLIM #Hangul #KoreanLM #KoreanLanguageModel #KoreanNLP #KoreanLetters #CharacterLevelLM #BitLevelLM #LanguageModelResearch #OpenResearch #ExperimentArchive

Browse [path-level tags for every file in this archive](SEARCH_TAG_INDEX.md).

The public Release `research-archive-2026-12-04-v2` contains an additional 6,407 research files. The archive source size is 21,294,676,328 bytes. The archive has 12 ordered tar stream parts. Download all parts and `SHA256SUMS.txt` from the [GitHub Release](https://github.com/johnkoom/GLIM/releases/tag/research-archive-2026-12-04-v2).

The file index is [RELEASE_ARCHIVE_CONTENTS.csv.gz](RELEASE_ARCHIVE_CONTENTS.csv.gz). It maps each archived path to its size and category. The [full workspace manifest](GLIM_PUBLICATION_FILE_MANIFEST.csv.gz) also lists runtime and excluded files.

## Verify and restore on Windows

Download the 12 `glim-research-archive-2026-12-04-NNN.tar.part` files and `SHA256SUMS.txt` into one folder. Then run this PowerShell script in that folder:

```powershell
$ErrorActionPreference = 'Stop'
foreach ($line in Get-Content .\SHA256SUMS.txt) {
    if ($line -match '^([0-9a-f]{64})  (.+)  (\d+)$') {
        $expected = $Matches[1]
        $name = $Matches[2]
        $expectedBytes = [int64]$Matches[3]
        $file = Get-Item -LiteralPath $name
        $actual = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($file.Length -ne $expectedBytes -or $actual -ne $expected) {
            throw "Checksum or size mismatch: $name"
        }
    }
}
$archive = [IO.File]::Create('.\glim-research-archive.tar')
try {
    Get-ChildItem .\glim-research-archive-2026-12-04-*.tar.part |
        Sort-Object Name |
        ForEach-Object {
            $part = [IO.File]::OpenRead($_.FullName)
            try { $part.CopyTo($archive) } finally { $part.Dispose() }
        }
} finally { $archive.Dispose() }
New-Item -ItemType Directory -Force .\glim-research-archive-restored | Out-Null
tar -xf .\glim-research-archive.tar -C .\glim-research-archive-restored
```

Keep the files in numeric order. The parts form one tar byte stream; extract only after the checksums pass and the parts have been joined. Allow at least 21.3 GB for the downloaded parts and another 21.3 GB for the joined tar during restoration.

## Archive parts

- [Part 001](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-001.tar.part)
- [Part 002](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-002.tar.part)
- [Part 003](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-003.tar.part)
- [Part 004](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-004.tar.part)
- [Part 005](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-005.tar.part)
- [Part 006](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-006.tar.part)
- [Part 007](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-007.tar.part)
- [Part 008](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-008.tar.part)
- [Part 009](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-009.tar.part)
- [Part 010](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-010.tar.part)
- [Part 011](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-011.tar.part)
- [Part 012](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/glim-research-archive-2026-12-04-012.tar.part)
- [SHA-256 checksums](https://github.com/johnkoom/GLIM/releases/download/research-archive-2026-12-04-v2/SHA256SUMS.txt)

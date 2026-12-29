# tsugiki

別の放送局で録画した ARIB MPEG-TS から ARIB 字幕 (STD-B24) を抽出し、音声で同期したうえで対象の ARIB MPEG-TS に多重化する CLI ツールです。

## 特徴

- **ARIB 字幕の非破壊移植** ([tsukumijima/ariblib](https://github.com/tsukumijima/ariblib) 使用)
  - 字幕 PES ペイロード（文字装飾・表示位置・ルビ・DRCS 等）を保持したまま PTS を再計算し、PMT の書き換え・多重化を行う
  - シーク時の即時表示向けに字幕管理データを定期挿入し、CM 境界でクリア画面 (`CS`) を補完
  - 188 バイト TS / 192 バイト M2TS、MPEG-2 / H.264 / HEVC に対応（KonomiTV 等の ARIB 字幕対応プレイヤーで再生可能）
- **CM 差分に対応した音声同期 & 音声なしソース向けフォールバック**
  - 通常 TS 同士: 帯域正規化スペクトログラムによる区間探索 + Viterbi セグメンテーション + GCC-PHAT 波形相関により、局間で CM 構成や長さが異なる録画でも本編パートごとに高精度同期
  - ソース側の音声が利用できない場合: ターゲット側の OGM `.chapter.txt` と Silero-VAD (ONNX) による発話区間相関へ自動フォールバックして同期
- **しょぼいカレンダーによる自動名寄せ**
  - `ServiceId` 対応表 (`channels.json`, [SlashNephy/kotatsu](https://github.com/SlashNephy/kotatsu) 由来 / Apache-2.0 License) と `cal.syoboi.jp` API を用いて作品 ID (`TID`) と話数 (`Count`) で同一エピソードを自動ペアリング
- **Nix Flake & NixOS モジュール**
  - `nix develop` / `nix build` に対応し、`nixosModules.default` で `systemd.paths` (`PathChanged=`) による自動実行を構成可能

## 使い方

### 字幕の移植 (`inject`)

```bash
# 別ファイルへ出力
tsugiki inject source.ts target.ts -o output.ts

# 音声同期の結果のみ確認
tsugiki inject source.ts target.ts --dry-run

# ソース音声が利用できない場合のチャプター + Silero-VAD 同期
# (音声が利用できないソースでは --sync-mode auto で自動選択されます)
tsugiki inject source.ts target.ts -o output.ts --sync-mode vad --chapter-file target.chapter.txt

# 対象ファイルを上書き (--backup で .bak を保存)
tsugiki inject source.ts target.ts --in-place --backup
```

### メタデータ確認・名寄せ確認 (`inspect` / `match`)

```bash
tsugiki inspect recording.ts --syoboi
tsugiki match /path/to/recordings
```

### ディレクトリスキャン (`scan`)

```bash
tsugiki scan --config /etc/tsugiki/config.toml
# または引数で指定
tsugiki scan --watch-dir /srv/recordings --output-dir /srv/recordings-subbed
```

## 開発環境

```bash
nix develop
uv sync
uv run pytest
```

## NixOS モジュール

`flake.nix` に `tsugiki` を追加し、`nixosModules.default` をインポートします。

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    tsugiki.url = "github:owner/tsugiki";
  };

  outputs = { nixpkgs, tsugiki, ... }: {
    nixosConfigurations.server = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        tsugiki.nixosModules.default
        {
          services.tsugiki = {
            enable = true;
            watchDirs = [ "/var/lib/recordings" ];
            outputMode = "output-dir"; # "output-dir" | "in-place" | "suffix"
            outputDir = "/var/lib/recordings-subbed";
          };
        }
      ];
    };
  };
}
```

有効化すると `tsugiki.path` (`PathChanged = watchDirs`) とワンショットの `tsugiki.service` が作成されます。手動で実行する場合は `systemctl start tsugiki.service` を使用してください。

## ライセンス

[MIT License](LICENSE)

### サードパーティデータ

- [`src/tsugiki/data/channels.json`](src/tsugiki/data/channels.json): [SlashNephy/kotatsu](https://github.com/SlashNephy/kotatsu) ([Apache License 2.0](src/tsugiki/data/LICENSE.kotatsu))
- `silero_vad.onnx` (Nix flake input `silero-vad-src`): [snakers4/silero-vad](https://github.com/snakers4/silero-vad) (MIT License)

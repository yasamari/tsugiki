{
  description = "tsugiki - ARIB caption extraction, audio sync, and TS injection";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    dtv-nix = {
      url = "github:yasamari/dtv-nix";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.flake-utils.follows = "flake-utils";
    };
    silero-vad-src = {
      url = "github:snakers4/silero-vad";
      flake = false;
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      dtv-nix,
      silero-vad-src,
    }:
    flake-utils.lib.eachDefaultSystem (
      system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        ariblib = dtv-nix.packages.${system}.ariblib;
        tsugiki = pkgs.callPackage ./nix/package.nix {
          inherit ariblib silero-vad-src;
        };
      in
      {
        packages = {
          inherit tsugiki;
          default = tsugiki;
        };

        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
            python3
            uv
            ffmpeg-headless
            ruff
            pyright
            git
          ];

          env = {
            UV_PYTHON = "${pkgs.python3}/bin/python3";
            UV_PYTHON_DOWNLOADS = "never";
            TSUGIKI_SILERO_VAD_MODEL = "${silero-vad-src}/src/silero_vad/data/silero_vad.onnx";
          }
          // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
            LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
              pkgs.stdenv.cc.cc.lib
              pkgs.zlib
            ];
          };

          shellHook = ''
            export PATH="$PWD/.venv/bin:$PATH"
          '';
        };

        checks = {
          package = tsugiki;
        }
        // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
          nixos-module-eval =
            let
              eval = pkgs.nixos {
                imports = [ self.nixosModules.default ];
                services.tsugiki = {
                  enable = true;
                  watchDirs = [ "/var/lib/recordings" ];
                  outputDir = "/var/lib/recordings-subbed";
                };
                system.stateVersion = "24.11";
                boot.loader.grub.enable = false;
                fileSystems."/" = {
                  device = "nodev";
                  fsType = "ext4";
                };
              };
            in
            pkgs.runCommand "check-nixos-module" { } ''
              echo ${pkgs.lib.escapeShellArg eval.config.systemd.services.tsugiki.serviceConfig.ExecStart} > $out
              echo ${pkgs.lib.escapeShellArg (builtins.toJSON eval.config.systemd.paths.tsugiki.pathConfig)} >> $out
            '';
        };
      }
    )
    // {
      nixosModules = rec {
        tsugiki = import ./nix/module.nix { inherit self; };
        default = tsugiki;
      };
    };
}

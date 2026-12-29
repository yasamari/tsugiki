{ self }:
{
  config,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.services.tsugiki;
  tomlFormat = pkgs.formats.toml { };

  configData = {
    watch_dirs = cfg.watchDirs;
    output_mode = cfg.outputMode;
    state_db = "${cfg.stateDir}/state.db";
    extensions = cfg.extensions;
    settle_seconds = cfg.settleSeconds;
    min_confidence = cfg.minConfidence;
    add_caption_mark = cfg.addCaptionMark;
    output_suffix = cfg.outputSuffix;
    in_place_backup = cfg.inPlaceBackup;
    syoboi_cache_ttl_hours = cfg.syoboiCacheTtlHours;
    syoboi_request_interval_seconds = cfg.syoboiRequestIntervalSeconds;
    preferred_source_channels = cfg.preferredSourceChannels;
    preferred_target_channels = cfg.preferredTargetChannels;
    exclude_channels = cfg.excludeChannels;
    service_ch_ids = cfg.serviceChIds;
    log_level = cfg.logLevel;
  }
  // lib.optionalAttrs (cfg.outputDir != null) {
    output_dir = cfg.outputDir;
  }
  // lib.optionalAttrs (cfg.maxAgeDays != null) {
    max_age_days = cfg.maxAgeDays;
  };

  configFile = tomlFormat.generate "tsugiki.toml" configData;

  rwPaths =
    lib.optionals (cfg.outputDir != null) [ cfg.outputDir ]
    ++ lib.optionals (cfg.outputMode != "output-dir") cfg.watchDirs;
in
{
  options.services.tsugiki = {
    enable = lib.mkEnableOption "tsugiki automatic ARIB caption transfer via systemd path activation";

    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.tsugiki;
      defaultText = lib.literalExpression "self.packages.\${pkgs.stdenv.hostPlatform.system}.tsugiki";
      description = "The tsugiki package to use.";
    };

    user = lib.mkOption {
      type = lib.types.str;
      default = "tsugiki";
      description = "User account under which tsugiki runs.";
    };

    group = lib.mkOption {
      type = lib.types.str;
      default = "tsugiki";
      description = "Group under which tsugiki runs.";
    };

    createUser = lib.mkOption {
      type = lib.types.bool;
      default = cfg.user == "tsugiki";
      defaultText = lib.literalExpression ''config.services.tsugiki.user == "tsugiki"'';
      description = "Whether to automatically create the tsugiki system user and group.";
    };

    watchDirs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      example = [ "/var/lib/recordings" ];
      description = "Local recording directories watched by `tsugiki.path` (`PathChanged=`).";
    };

    outputMode = lib.mkOption {
      type = lib.types.enum [
        "output-dir"
        "in-place"
        "suffix"
      ];
      default = "output-dir";
      description = ''
        How muxed TS files are written:
        - `output-dir`: write into `outputDir`, leaving original recordings untouched.
        - `in-place`: atomically replace the target recording file (optionally creating a `.bak` backup).
        - `suffix`: write next to the target recording with `outputSuffix` or `[字]` added.
      '';
    };

    outputDir = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/recordings-subbed";
      description = "Directory where muxed TS files are written when `outputMode` is `output-dir`.";
    };

    outputSuffix = lib.mkOption {
      type = lib.types.str;
      default = ".subbed";
      description = "Filename suffix inserted before the extension when `outputMode` is `suffix` and `addCaptionMark` is false.";
    };

    addCaptionMark = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Append `[字]` to output filenames (when not already present) in `output-dir` or `suffix` mode.";
    };

    inPlaceBackup = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Keep a `.bak` copy of the original target TS when `outputMode` is `in-place`.";
    };

    stateDir = lib.mkOption {
      type = lib.types.str;
      default = "/var/lib/tsugiki";
      description = "Directory for persistent SQLite state and Syoboi Calendar cache.";
    };

    extensions = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [
        ".ts"
        ".m2ts"
      ];
      description = "File extensions to process as MPEG-TS recordings.";
    };

    settleSeconds = lib.mkOption {
      type = lib.types.ints.unsigned;
      default = 5;
      description = "Seconds to wait and confirm newly modified files stopped growing before indexing.";
    };

    maxAgeDays = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = null;
      example = 7;
      description = "If set, ignore recording files older than this many days (by mtime) during scans.";
    };

    minConfidence = lib.mkOption {
      type = lib.types.float;
      default = 0.25;
      description = "Minimum audio cross-correlation confidence score required to accept a matched segment.";
    };

    syoboiCacheTtlHours = lib.mkOption {
      type = lib.types.ints.positive;
      default = 24;
      description = "Cache TTL in hours for Syoboi Calendar ProgLookup responses.";
    };

    syoboiRequestIntervalSeconds = lib.mkOption {
      type = lib.types.float;
      default = 5.0;
      description = "Minimum interval in seconds between consecutive Syoboi Calendar API requests.";
    };

    preferredSourceChannels = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      example = [
        "TOKYO MX"
        "TBS"
        "MBS"
        "AT-X"
      ];
      description = "Preferred broadcast channels (station name or numeric ServiceId, in priority order) when multiple captioned sources exist.";
    };

    preferredTargetChannels = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [
        "BS11"
        "BS朝日"
        "BS日テレ"
        "BSテレ東"
        "BS-TBS"
        "AT-X"
      ];
      description = "Preferred broadcast channels (station name or numeric ServiceId, in priority order) to receive injected captions.";
    };

    excludeChannels = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Channel names or numeric ServiceIds to ignore completely.";
    };

    serviceChIds = lib.mkOption {
      type = lib.types.attrsOf lib.types.ints.positive;
      default = { };
      example = {
        "211" = 128;
      };
      description = "Additional or override mapping from ARIB ServiceId (as string key) to Syoboi Calendar ChID, supplementing the bundled channels.json table.";
    };

    logLevel = lib.mkOption {
      type = lib.types.enum [
        "DEBUG"
        "INFO"
        "WARNING"
        "ERROR"
      ];
      default = "INFO";
      description = "Logging verbosity.";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Extra command-line arguments passed to `tsugiki scan`.";
    };

    cpuQuota = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "200%";
      description = "Optional systemd CPUQuota limit (e.g. \"200%\" for at most 2 CPU cores).";
    };

    memoryMax = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "2G";
      description = "Optional systemd MemoryMax limit (e.g. \"2G\").";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.watchDirs != [ ];
        message = "services.tsugiki.watchDirs must contain at least one directory when services.tsugiki.enable is true.";
      }
      {
        assertion = cfg.outputMode != "output-dir" || cfg.outputDir != null;
        message = "services.tsugiki.outputDir must be set when services.tsugiki.outputMode is \"output-dir\".";
      }
    ];

    users.users = lib.mkIf cfg.createUser {
      ${cfg.user} = {
        isSystemUser = true;
        group = cfg.group;
        home = cfg.stateDir;
        description = "tsugiki ARIB caption service user";
      };
    };

    users.groups = lib.mkIf cfg.createUser {
      ${cfg.group} = { };
    };

    environment.etc."tsugiki/config.toml".source = configFile;

    systemd.paths.tsugiki = {
      description = "Watch recording directories for completed ARIB TS files (tsugiki)";
      wantedBy = [ "multi-user.target" ];
      pathConfig = {
        PathChanged = cfg.watchDirs;
        # Disable fatal trigger-limit-hit so bursts from in-place writes or transcoders
        # never permanently stop directory monitoring; systemd coalesces triggers while
        # the oneshot tsugiki.service is active.
        TriggerLimitBurst = 0;
      };
    };

    systemd.services.tsugiki = {
      description = "tsugiki ARIB subtitle synchronization and injection";
      after = [
        "network-online.target"
        "local-fs.target"
      ];
      wants = [ "network-online.target" ];

      environment = {
        HOME = cfg.stateDir;
      };

      serviceConfig = {
        Type = "oneshot";
        User = cfg.user;
        Group = cfg.group;
        WorkingDirectory = cfg.stateDir;
        StateDirectory = lib.mkIf (cfg.stateDir == "/var/lib/tsugiki") "tsugiki";
        ExecStart = lib.escapeShellArgs (
          [
            "${cfg.package}/bin/tsugiki"
            "scan"
            "--config"
            "/etc/tsugiki/config.toml"
          ]
          ++ cfg.extraArgs
        );

        # Run gently in the background so live TV recording is never starved
        Nice = 10;
        IOSchedulingClass = "idle";
        CPUQuota = lib.mkIf (cfg.cpuQuota != null) cfg.cpuQuota;
        MemoryMax = lib.mkIf (cfg.memoryMax != null) cfg.memoryMax;

        # Systemd sandboxing
        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectSystem = "strict";
        ProtectHome = true;
        ReadOnlyPaths = lib.optionals (cfg.outputMode == "output-dir") cfg.watchDirs;
        ReadWritePaths = [ cfg.stateDir ] ++ rwPaths;
      };
    };
  };
}

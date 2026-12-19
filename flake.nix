{
  description = "wisp — CPU-first extensible coding agent harness";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      supportedSystems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;

      mkWisp =
        pkgs:
        let
          cargoToml = builtins.fromTOML (builtins.readFile ./Cargo.toml);
        in
        pkgs.rustPlatform.buildRustPackage {
          pname = "wisp";
          version = cargoToml.workspace.package.version;
          src = pkgs.lib.cleanSource self;

          cargoLock.lockFile = ./Cargo.lock;
          cargoBuildFlags = [
            "-p"
            "wisp-cli"
          ];

          nativeBuildInputs = [
            pkgs.makeWrapper
            pkgs.pkg-config
          ];

          nativeCheckInputs = [
            pkgs.git
          ];

          postInstall = ''
            wrapProgram "$out/bin/wisp" \
              --prefix PATH : "${
                pkgs.lib.makeBinPath (
                  [
                    pkgs.llama-cpp
                  ]
                  ++ pkgs.lib.optionals pkgs.stdenv.isLinux [ pkgs.util-linux ]
                )
              }"
          '';

          meta = {
            description = "CPU-first extensible Rust coding agent harness with LuaJIT hooks and universal IDE bridge";
            homepage = "https://github.com/ST3ALT4/wisp";
            license = with pkgs.lib.licenses; [
              mit
              asl20
            ];
            mainProgram = "wisp";
            platforms = supportedSystems;
          };
        };
    in
    {
      formatter = forAllSystems (system: nixpkgs.legacyPackages.${system}.nixfmt);

      packages = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          wispPkg = mkWisp pkgs;
        in
        {
          wisp = wispPkg;
          default = wispPkg;
        }
      );

      checks = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          wispPkg = self.packages.${system}.wisp;
        in
        {
          wisp-build-and-test = wispPkg;
          wisp-fmt =
            pkgs.runCommand "wisp-nixfmt-check"
              {
                nativeBuildInputs = [ pkgs.nixfmt ];
              }
              ''
                nixfmt --check ${./flake.nix}
                touch "$out"
              '';
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.rustc
              pkgs.cargo
              pkgs.clippy
              pkgs.rustfmt
              pkgs.rust-analyzer
              pkgs.pkg-config
              pkgs.llama-cpp
              pkgs.nixfmt
            ];

            env = {
              RUST_SRC_PATH = "${pkgs.rust.packages.stable.rustPlatform.rustLibSrc}";
            };
          };
        }
      );

      nixosModules = {
        wisp-llama =
          {
            config,
            lib,
            pkgs,
            ...
          }:
          let
            cfg = config.services.wisp-llama;
            wispPkg = self.packages.${pkgs.stdenv.hostPlatform.system}.wisp;
            args =
              [
                "-m"
                cfg.model
                "--host"
                cfg.host
                "--port"
                (toString cfg.port)
                "-t"
                (toString cfg.threads)
                "-c"
                (toString cfg.ctxSize)
                "-np"
                (toString cfg.parallel)
              ]
              ++ lib.optionals cfg.flashAttn [
                "-fa"
                "on"
              ]
              ++ lib.optionals (cfg.cacheTypeK != null) [
                "-ctk"
                cfg.cacheTypeK
              ]
              ++ lib.optionals (cfg.cacheTypeV != null) [
                "-ctv"
                cfg.cacheTypeV
              ]
              ++ cfg.extraArgs;
          in
          {
            options.services.wisp-llama = {
              enable = lib.mkEnableOption "managed llama-server inference service for wisp";

              installWisp = lib.mkOption {
                type = lib.types.bool;
                default = true;
                description = "Install the wisp CLI/daemon package system-wide.";
              };

              llamaPackage = lib.mkOption {
                type = lib.types.package;
                default = pkgs.llama-cpp;
                description = "Package providing llama-server.";
              };

              model = lib.mkOption {
                type = lib.types.str;
                example = "/var/lib/wisp-llama/models/model.gguf";
                description = "Path to the GGUF model file served by llama-server.";
              };

              host = lib.mkOption {
                type = lib.types.str;
                default = "127.0.0.1";
                description = "Bind address for llama-server (use 0.0.0.0 with openTailscaleFirewall or a Tailscale IP).";
              };

              port = lib.mkOption {
                type = lib.types.port;
                default = 8080;
                description = "TCP listen port for llama-server.";
              };

              threads = lib.mkOption {
                type = lib.types.ints.positive;
                default = 6;
                description = "Number of CPU compute threads (-t).";
              };

              ctxSize = lib.mkOption {
                type = lib.types.ints.positive;
                default = 16384;
                description = "Context window size (-c).";
              };

              parallel = lib.mkOption {
                type = lib.types.ints.positive;
                default = 1;
                description = "Parallel KV cache slots (-np).";
              };

              flashAttn = lib.mkOption {
                type = lib.types.bool;
                default = true;
                description = "Enable Flash Attention (-fa on).";
              };

              cacheTypeK = lib.mkOption {
                type = lib.types.nullOr lib.types.str;
                default = "q8_0";
                description = "KV cache K quantization (-ctk).";
              };

              cacheTypeV = lib.mkOption {
                type = lib.types.nullOr lib.types.str;
                default = "q8_0";
                description = "KV cache V quantization (-ctv).";
              };

              extraArgs = lib.mkOption {
                type = lib.types.listOf lib.types.str;
                default = [ "--jinja" ];
                description = "Additional flags passed to llama-server.";
              };

              openTailscaleFirewall = lib.mkOption {
                type = lib.types.bool;
                default = false;
                description = "Open port strictly on the Tailscale network interface.";
              };

              tailscaleInterface = lib.mkOption {
                type = lib.types.str;
                default = "tailscale0";
                description = "Tailscale network interface name.";
              };

              cpuAffinity = lib.mkOption {
                type = lib.types.nullOr lib.types.str;
                default = null;
                example = "0-4";
                description = "Optional systemd CPUAffinity list pinning inference cores.";
              };

              nice = lib.mkOption {
                type = lib.types.int;
                default = 0;
                description = "Systemd Nice priority for llama-server.";
              };

              memoryMax = lib.mkOption {
                type = lib.types.nullOr lib.types.str;
                default = "26G";
                description = "Systemd MemoryMax ceiling protecting swap-less hosts from OOM.";
              };

              user = lib.mkOption {
                type = lib.types.str;
                default = "wisp-llama";
                description = "System user running llama-server.";
              };

              group = lib.mkOption {
                type = lib.types.str;
                default = "wisp-llama";
                description = "System group running llama-server.";
              };
            };

            config = lib.mkIf cfg.enable {
              environment.systemPackages = lib.optionals cfg.installWisp [ wispPkg ];

              users.users.${cfg.user} = lib.mkIf (cfg.user == "wisp-llama") {
                isSystemUser = true;
                group = cfg.group;
                home = "/var/lib/wisp-llama";
              };
              users.groups.${cfg.group} = lib.mkIf (cfg.group == "wisp-llama") { };

              networking.firewall.interfaces.${cfg.tailscaleInterface}.allowedTCPPorts =
                lib.mkIf cfg.openTailscaleFirewall [ cfg.port ];

              systemd.services.wisp-llama = {
                description = "llama-server local/tailnet backend for wisp";
                wantedBy = [ "multi-user.target" ];
                after = [ "network-online.target" ] ++ lib.optional cfg.openTailscaleFirewall "tailscaled.service";
                wants = [ "network-online.target" ];

                serviceConfig = {
                  ExecStart = "${lib.getExe' cfg.llamaPackage "llama-server"} ${lib.escapeShellArgs args}";
                  User = cfg.user;
                  Group = cfg.group;
                  StateDirectory = "wisp-llama";
                  WorkingDirectory = "/var/lib/wisp-llama";
                  Nice = cfg.nice;
                  Restart = "on-failure";
                  RestartSec = "3s";
                  NoNewPrivileges = true;
                  PrivateTmp = true;
                  ProtectSystem = "strict";
                  ProtectHome = "read-only";
                  # Lets `--mlock` / `-lm mlock` lock the whole model (the default limit is a few MiB).
                  LimitMEMLOCK = "infinity";
                }
                // lib.optionalAttrs (cfg.cpuAffinity != null) {
                  CPUAffinity = cfg.cpuAffinity;
                }
                // lib.optionalAttrs (cfg.memoryMax != null) {
                  MemoryMax = cfg.memoryMax;
                };
              };
            };
          };

        default = self.nixosModules.wisp-llama;
      };
    };
}
